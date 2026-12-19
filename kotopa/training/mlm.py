from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator

MAIN_DESIGN_POINT_COUNT = 8
MAIN_DOWNSTREAM_TASK_COUNT = 5
_SAFE_COMPONENT = re.compile(r"^[A-Za-z0-9._-]+$")
_COMMON_MANIFEST_FIELDS = {
    "name",
    "seed",
    "session_id",
}
_STAGE_MANIFEST_FIELDS = {
    "mlm": {
        "train_file",
        "tokenizer_path",
        "output_dir",
    },
    "downstream": {
        "task",
        "task_kind",
        "model_path",
        "tokenizer_path",
        "output_dir",
        "metrics_path",
        "primary_metric",
    },
}


class _FixedScheduleHorizonMixin:
    def __init__(self, *args, scheduler_num_training_steps: int, **kwargs):
        self._scheduler_num_training_steps = int(scheduler_num_training_steps)
        super().__init__(*args, **kwargs)

    def create_scheduler(self, num_training_steps: int, optimizer=None):
        return super().create_scheduler(
            num_training_steps=self._scheduler_num_training_steps,
            optimizer=optimizer,
        )


class _StagedMlmTrainerMixin(_FixedScheduleHorizonMixin):
    def _inner_training_loop(self, batch_size=None, *args, **kwargs):
        if not self.args.auto_find_batch_size:
            batch_size = self.args.train_batch_size
        return super()._inner_training_loop(batch_size, *args, **kwargs)


def seeded_name(name: str, seed: int) -> str:
    return f"{name}-s{int(seed)}"


def new_session_id(name: str, seed: int, attempt: int = 1, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    return f"sess-v1-{seeded_name(name, seed)}-utc{timestamp}-r{int(attempt)}"


def drive_safe_path(root: str | Path, *components: str) -> Path:
    root_path = Path(root).expanduser()
    for component in components:
        if not component or not _SAFE_COMPONENT.fullmatch(component):
            raise ValueError(f"Path component is not Drive-safe ASCII: {component!r}")
    return root_path.joinpath(*components)


def validate_run_manifest(
    payload: dict[str, Any],
    *,
    expected_stage: str | None = None,
    source: str | Path = "<memory>",
    experiments_config: str | Path = "configs/experiments.yaml",
) -> dict[str, Any]:
    from kotopa.config import load_experiment_seeds

    mlm_seed, downstream_seeds = load_experiment_seeds(experiments_config)
    stage = payload.get("stage")
    if stage not in {"mlm", "downstream"}:
        raise ValueError(f"Unsupported manifest stage in {source}: {stage}")
    if expected_stage and stage != expected_stage:
        raise ValueError(f"Expected {expected_stage} manifest, found {stage}: {source}")

    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError(f"Manifest must contain a rows list: {source}")
    task_count = (
        len({str(row.get("task")) for row in rows if isinstance(row, dict)})
        if stage == "downstream" and rows
        else MAIN_DOWNSTREAM_TASK_COUNT
    )
    manifest_counts = {
        "mlm": MAIN_DESIGN_POINT_COUNT,
        "downstream": MAIN_DESIGN_POINT_COUNT * task_count * len(downstream_seeds),
    }
    expected_count = manifest_counts[stage]
    if len(rows) != expected_count:
        raise ValueError(
            f"{stage} manifest must contain {expected_count} rows, "
            f"found {len(rows)}: {source}"
        )

    required = _COMMON_MANIFEST_FIELDS | _STAGE_MANIFEST_FIELDS[stage]
    expected_seeds = {mlm_seed} if stage == "mlm" else set(downstream_seeds)
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"Manifest row {index} is not an object: {source}")
        missing = sorted(field for field in required if row.get(field) in {None, ""})
        if missing:
            raise ValueError(f"Manifest row {index} missing {missing}: {source}")
        if int(row["seed"]) not in expected_seeds:
            raise ValueError(f"Manifest row {index} has invalid seed: {source}")
    design_count = len({str(row["name"]) for row in rows})
    if design_count != MAIN_DESIGN_POINT_COUNT:
        raise ValueError(
            f"{stage} manifest must cover {MAIN_DESIGN_POINT_COUNT} design points, "
            f"found {design_count}: {source}"
        )
    for name in {str(row["name"]) for row in rows}:
        seeds = {
            int(row["seed"])
            for row in rows
            if str(row["name"]) == name
        }
        if seeds != expected_seeds:
            raise ValueError(
                f"Manifest design point {name} has seeds {sorted(seeds)}, "
                f"expected {sorted(expected_seeds)}: {source}"
            )

    if stage == "mlm":
        keys = [str(row["name"]) for row in rows]
    else:
        keys = [
            (str(row["name"]), str(row["task"]), int(row["seed"]))
            for row in rows
        ]
        expected_tasks = task_count
        for name in {str(row["name"]) for row in rows}:
            tasks = {
                str(row["task"])
                for row in rows
                if str(row["name"]) == name
            }
            if len(tasks) != expected_tasks:
                raise ValueError(
                    f"Downstream run {name} must cover {expected_tasks} tasks: {source}"
                )
    if len(keys) != len(set(keys)):
        raise ValueError(f"Manifest contains duplicate run keys: {source}")
    return payload


def load_run_manifest(
    path: str | Path,
    *,
    expected_stage: str | None = None,
    experiments_config: str | Path = "configs/experiments.yaml",
) -> dict[str, Any]:
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return validate_run_manifest(
        payload,
        expected_stage=expected_stage,
        source=manifest_path,
        experiments_config=experiments_config,
    )


def write_run_manifest(
    path: str | Path,
    payload: dict[str, Any],
    *,
    experiments_config: str | Path = "configs/experiments.yaml",
) -> None:
    manifest_path = Path(path)
    validate_run_manifest(
        payload,
        source=manifest_path,
        experiments_config=experiments_config,
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def manifest_row(payload: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [row for row in payload["rows"] if row.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one manifest row for {name}, found {len(matches)}")
    return matches[0]


def _looks_like_saved_dataset(path: Path) -> bool:
    return (path / "dataset_dict.json").exists() or (path / "dataset_info.json").exists()


def _mapped_dataset_cache_id(
    *,
    name: str | None,
    tokenizer_path: str | Path,
) -> str:
    if name:
        cache_id = name
    else:
        tokenizer = Path(tokenizer_path)
        cache_id = tokenizer.stem if tokenizer.is_file() else tokenizer.name
    if not cache_id or not _SAFE_COMPONENT.fullmatch(cache_id):
        raise ValueError(f"Mapped dataset cache id is not path-safe ASCII: {cache_id!r}")
    return cache_id


def _mapped_dataset_path(
    mapped_dataset_dir: str | Path | None,
    *,
    output_dir: str | Path,
    name: str | None,
    tokenizer_path: str | Path,
    cache_suffix: str | None = None,
) -> Path:
    if cache_suffix and not _SAFE_COMPONENT.fullmatch(cache_suffix):
        raise ValueError(f"Mapped dataset cache suffix is not path-safe ASCII: {cache_suffix!r}")
    if not mapped_dataset_dir:
        cache_name = f"mapped_dataset_{cache_suffix}" if cache_suffix else "mapped_dataset"
        return Path(output_dir).expanduser() / cache_name
    cache_id = _mapped_dataset_cache_id(name=name, tokenizer_path=tokenizer_path)
    if cache_suffix:
        cache_id = f"{cache_id}-{cache_suffix}"
    return Path(mapped_dataset_dir).expanduser() / cache_id


def _checkpoint_state_step(checkpoint: str | Path) -> int:
    """Read the authoritative global step saved by Trainer in a checkpoint."""
    checkpoint = Path(checkpoint).expanduser()
    state_path = checkpoint / "trainer_state.json"
    if not state_path.is_file():
        raise ValueError(f"Resume checkpoint is missing trainer_state.json: {checkpoint}")
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read checkpoint trainer state: {state_path}") from exc
    step = state.get("global_step")
    if not isinstance(step, int) or isinstance(step, bool) or step < 0:
        raise ValueError(f"Invalid global_step in checkpoint trainer state: {state_path}")
    return step


def _resolve_resume_checkpoint(
    output_dir: str | Path,
    requested_checkpoint: str | Path | None,
) -> tuple[Path | None, int | None]:
    """Prefer an explicit checkpoint; otherwise choose the latest complete one."""
    if requested_checkpoint is not None:
        checkpoint = Path(requested_checkpoint).expanduser()
        if not checkpoint.is_dir():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {checkpoint}")
        return checkpoint, _checkpoint_state_step(checkpoint)

    output_path = Path(output_dir).expanduser()
    if not output_path.is_dir():
        return None, None

    candidates: list[tuple[int, Path]] = []
    for checkpoint in output_path.glob("checkpoint-*"):
        if not checkpoint.is_dir():
            continue
        try:
            candidates.append((_checkpoint_state_step(checkpoint), checkpoint))
        except ValueError:
            # A partially written checkpoint must not block a valid earlier one.
            continue
    if not candidates:
        return None, None
    step, checkpoint = max(candidates, key=lambda item: (item[0], item[1].name))
    return checkpoint, step


def _pack_token_rows(
    rows: Iterable[dict[str, Any]],
    *,
    max_length: int,
    cls_token_id: int,
    sep_token_id: int,
    buffer: list[int] | None = None,
    flush: bool = True,
) -> Iterator[dict[str, list[int]]]:
    if max_length < 3:
        raise ValueError("max_length must leave room for [CLS], content, and [SEP]")
    content_length = max_length - 2
    if buffer is None:
        buffer = []

    def packed() -> dict[str, list[int]]:
        input_ids = [cls_token_id, *buffer, sep_token_id]
        return {
            "input_ids": input_ids,
            "attention_mask": [1] * len(input_ids),
            "token_type_ids": [0] * len(input_ids),
        }

    for row in rows:
        document = list(row["input_ids"])
        if not document:
            continue
        if buffer:
            if len(buffer) == content_length - 1:
                yield packed()
                buffer.clear()
            else:
                buffer.append(sep_token_id)

        offset = 0
        while offset < len(document):
            take = min(content_length - len(buffer), len(document) - offset)
            buffer.extend(document[offset : offset + take])
            offset += take
            if len(buffer) == content_length:
                yield packed()
                buffer.clear()

    if buffer and flush:
        yield packed()
        buffer.clear()


def _pack_tokenized_dataset(
    tokenized_documents,
    *,
    max_length: int,
    cls_token_id: int,
    sep_token_id: int,
    batch_size: int,
    desc: str,
):
    def pack_split(split, split_name):
        buffer: list[int] = []
        last_index = len(split) - 1

        def pack_batch(batch, indices):
            packed = list(
                _pack_token_rows(
                    ({"input_ids": input_ids} for input_ids in batch["input_ids"]),
                    max_length=max_length,
                    cls_token_id=cls_token_id,
                    sep_token_id=sep_token_id,
                    buffer=buffer,
                    flush=bool(indices) and indices[-1] == last_index,
                )
            )
            return {
                key: [row[key] for row in packed]
                for key in ("input_ids", "attention_mask", "token_type_ids")
            }

        return split.map(
            pack_batch,
            batched=True,
            batch_size=batch_size,
            with_indices=True,
            remove_columns=["input_ids"],
            load_from_cache_file=False,
            desc=f"{desc}:{split_name}",
        )

    return type(tokenized_documents)(
        {
            split_name: pack_split(split, split_name)
            for split_name, split in tokenized_documents.items()
        }
    )


def train_mlm_from_scratch(
    train_file: str | Path,
    valid_file: str | Path | None,
    tokenizer_path: str | Path,
    output_dir: str | Path,
    config_path: str | Path,
    experiments_config: str | Path = "configs/experiments.yaml",
    strategy_name: str | None = None,
    seed: int | None = None,
    resume_from_checkpoint: str | Path | None = None,
    name: str | None = None,
    session_id: str | None = None,
    manifest_path: str | Path | None = None,
    mapped_dataset_dir: str | Path | None = None,
    overwrite_mapped_dataset: bool | None = None,
) -> None:
    import shutil
    import yaml
    from datasets import load_dataset, load_from_disk
    from transformers import (
        BertConfig,
        BertForMaskedLM,
        DataCollatorForLanguageModeling,
        PreTrainedTokenizerFast,
        ProgressCallback,
        Trainer,
        TrainingArguments,
    )
    class StagedMlmTrainer(_StagedMlmTrainerMixin, Trainer):
        pass

    class TrainingOnlyProgressCallback(ProgressCallback):
        def on_prediction_step(self, args, state, control, **kwargs):
            return None

    from kotopa.config import load_experiment_seeds
    from kotopa.io import load_yaml
    from kotopa.reproducibility import (
        mecab_environment,
        model_parameter_counts,
        runtime_environment,
        set_global_seed,
        write_run_metadata,
    )
    from kotopa.tokenization.runtime import build_runtime_strategy, transform_texts

    if seed is None:
        seed, _ = load_experiment_seeds(experiments_config)
    set_global_seed(seed)
    with Path(config_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    train_cfg = cfg.pop("training")
    train_cfg.setdefault("seed", seed)
    train_cfg.setdefault("data_seed", seed)
    mlm_probability = cfg.pop("mlm_probability", 0.15)
    exp_cfg = load_yaml(experiments_config)
    morph_analyzer = exp_cfg.get("morph", {}).get("analyzer", "mecab")
    strategy = build_runtime_strategy(
        tokenizer_path=tokenizer_path,
        strategy_name=strategy_name,
        experiments_config=experiments_config,
    )

    train_cfg.pop("mapped_dataset_dir", None)
    configured_overwrite_mapped_dataset = train_cfg.pop("overwrite_mapped_dataset", None)
    if overwrite_mapped_dataset is None:
        overwrite_mapped_dataset = bool(configured_overwrite_mapped_dataset)

    tokenizer = PreTrainedTokenizerFast(
        tokenizer_file=str(Path(tokenizer_path) / "tokenizer.json" if Path(tokenizer_path).is_dir() else tokenizer_path),
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )
    cfg["vocab_size"] = tokenizer.vocab_size
    model_config = BertConfig(**cfg)
    model = BertForMaskedLM(model_config)
    parameter_counts = model_parameter_counts(model)

    base_max_len = int(train_cfg.pop("max_seq_length", 128))
    long_sequence_fraction = float(train_cfg.pop("long_sequence_final_fraction", 0) or 0)
    long_sequence_max_len = train_cfg.pop("long_sequence_max_seq_length", None)
    long_sequence_overrides = {}
    for key in list(train_cfg):
        if key.startswith("long_sequence_"):
            long_sequence_overrides[key.removeprefix("long_sequence_")] = train_cfg.pop(key)
    map_batch_size = int(train_cfg.pop("dataset_map_batch_size", 1000))
    map_num_proc = int(train_cfg.pop("dataset_map_num_proc", 1))

    map_kwargs = {
        "batched": True,
        "batch_size": map_batch_size,
        "remove_columns": ["text"],
    }
    if map_num_proc > 1:
        map_kwargs["num_proc"] = map_num_proc

    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm_probability=mlm_probability)
    output_dir = Path(output_dir)
    max_steps = int(train_cfg["max_steps"])
    staged_long_sequence = bool(long_sequence_max_len) and long_sequence_fraction > 0
    resume_from_checkpoint, resume_step = _resolve_resume_checkpoint(
        output_dir,
        resume_from_checkpoint,
    )
    if resume_step is not None and resume_step > max_steps:
        raise ValueError(
            f"Resume checkpoint step {resume_step} exceeds configured max_steps {max_steps}"
        )
    if resume_step == max_steps:
        print(
            f"MLM training is already complete at global step {max_steps}: "
            f"{resume_from_checkpoint}"
        )
        return
    if staged_long_sequence:
        long_sequence_start_step = int(max_steps * (1 - long_sequence_fraction))
        if not 0 < long_sequence_start_step < max_steps:
            raise ValueError("long_sequence_final_fraction must put the boundary inside max_steps")
        first_stage_cfg = {**train_cfg, "max_steps": long_sequence_start_step}
        second_stage_cfg = {**train_cfg, **long_sequence_overrides, "max_steps": max_steps}
        stages = [
            ("short", base_max_len, first_stage_cfg, f"packed-seq{base_max_len}"),
            (
                "long",
                int(long_sequence_max_len),
                second_stage_cfg,
                f"packed-seq{int(long_sequence_max_len)}",
            ),
        ]
    else:
        long_sequence_start_step = max_steps
        stages = [("single", base_max_len, train_cfg, f"packed-seq{base_max_len}")]

    mapped_dataset_paths = {}
    mapped_dataset_cache_hits = {}

    def load_tokenized(max_len: int, cache_suffix: str | None):
        def tokenize_documents(batch):
            texts = transform_texts(batch["text"], strategy)
            encoded = tokenizer(
                texts,
                add_special_tokens=False,
                return_attention_mask=False,
                return_token_type_ids=False,
            )
            return {"input_ids": encoded["input_ids"]}

        mapped_dataset_path = _mapped_dataset_path(
            mapped_dataset_dir,
            output_dir=output_dir,
            name=name,
            tokenizer_path=tokenizer_path,
            cache_suffix=cache_suffix,
        )
        mapped_dataset_paths[str(max_len)] = str(mapped_dataset_path)
        if mapped_dataset_path.exists() and not overwrite_mapped_dataset:
            mapped_dataset_cache_hits[str(max_len)] = True
            return load_from_disk(str(mapped_dataset_path))
        if mapped_dataset_path.exists():
            if not _looks_like_saved_dataset(mapped_dataset_path):
                raise ValueError(
                    "Refusing to overwrite mapped dataset cache because it does not "
                    f"look like a Hugging Face dataset: {mapped_dataset_path}"
                )
            shutil.rmtree(mapped_dataset_path)
        data_files = {"train": str(train_file)}
        if valid_file:
            data_files["validation"] = str(valid_file)
        ds = load_dataset("text", data_files=data_files)
        tokenized_documents = ds.map(tokenize_documents, **map_kwargs)
        tokenized = _pack_tokenized_dataset(
            tokenized_documents,
            max_length=max_len,
            cls_token_id=tokenizer.cls_token_id,
            sep_token_id=tokenizer.sep_token_id,
            batch_size=map_batch_size,
            desc=f"pack:seq{max_len}",
        )
        mapped_dataset_path.parent.mkdir(parents=True, exist_ok=True)
        tokenized.save_to_disk(str(mapped_dataset_path))
        mapped_dataset_cache_hits[str(max_len)] = False
        return tokenized

    last_args = None
    for stage_name, max_len, stage_train_cfg, cache_suffix in stages:
        if staged_long_sequence and stage_name == "short" and resume_step is not None:
            if resume_step >= long_sequence_start_step:
                continue
            stage_resume = resume_from_checkpoint
        elif staged_long_sequence and stage_name == "long":
            if resume_step is not None and resume_step >= long_sequence_start_step:
                stage_resume = resume_from_checkpoint
            else:
                stage_resume = output_dir / f"checkpoint-{long_sequence_start_step}"
        else:
            stage_resume = resume_from_checkpoint

        stage_resume_step = (
            _checkpoint_state_step(stage_resume) if stage_resume is not None else None
        )
        is_stage_transition = (
            staged_long_sequence
            and stage_name == "long"
            and stage_resume_step == long_sequence_start_step
        )

        tokenized = load_tokenized(max_len, cache_suffix)
        stage_training_args = {
            **stage_train_cfg,
            # A new 512-token dataset is a new shuffled input stream. Only an
            # interruption within the same stage should reproduce data skipping.
            "ignore_data_skip": is_stage_transition,
        }
        args = TrainingArguments(
            output_dir=str(output_dir),
            eval_strategy="steps" if "validation" in tokenized else "no",
            save_strategy="steps",
            report_to="none",
            **stage_training_args,
        )
        trainer = StagedMlmTrainer(
            model=model,
            args=args,
            train_dataset=tokenized["train"],
            eval_dataset=tokenized.get("validation"),
            data_collator=collator,
            processing_class=tokenizer,
            scheduler_num_training_steps=max_steps,
        )
        if not args.disable_tqdm:
            trainer.remove_callback(ProgressCallback)
            trainer.add_callback(TrainingOnlyProgressCallback)
        trainer.train(
            resume_from_checkpoint=str(stage_resume) if stage_resume else None
        )
        last_args = args

    if last_args is None:
        raise RuntimeError("No MLM training stage ran")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    write_run_metadata(
        output_dir,
        task="mlm_pretraining",
        seed=seed,
        name=name,
        session_id=session_id,
        manifest_path=str(manifest_path) if manifest_path else None,
        resume_from_checkpoint=(
            str(resume_from_checkpoint) if resume_from_checkpoint else None
        ),
        train_file=str(train_file),
        valid_file=str(valid_file) if valid_file else None,
        tokenizer_path=str(tokenizer_path),
        strategy_name=strategy.name if strategy else None,
        mapped_dataset_dir=mapped_dataset_paths,
        mapped_dataset_loaded_from_cache=mapped_dataset_cache_hits,
        overwrite_mapped_dataset=bool(overwrite_mapped_dataset),
        morph_analyzer=morph_analyzer,
        model_config=model_config.to_dict(),
        training_args=last_args.to_dict(),
        long_sequence_final_fraction=long_sequence_fraction,
        long_sequence_start_step=(
            long_sequence_start_step if staged_long_sequence else None
        ),
        long_sequence_max_seq_length=(
            int(long_sequence_max_len) if staged_long_sequence else None
        ),
        dataset_preprocessing="full_document_batched_sequential_packing",
        mlm_probability=mlm_probability,
        parameter_counts=parameter_counts,
        mecab_environment=mecab_environment() if morph_analyzer in {"mecab", "mecab-ko"} else None,
        environment=runtime_environment(),
    )
