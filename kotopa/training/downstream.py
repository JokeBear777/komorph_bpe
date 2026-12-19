from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from kotopa.tokenization.strategies import WORD_START_MARKER

import numpy as np

HF_EVALUATE_BACKEND = "huggingface/evaluate"


def _load_dataset(
    dataset_name: str,
    dataset_config: str | None = None,
    dataset_revision: str | None = None,
    data_files: dict[str, str | list[str]] | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
):
    from datasets import load_dataset

    return load_dataset(
        dataset_name,
        dataset_config,
        revision=dataset_revision,
        data_files=data_files,
        **(dataset_kwargs or {}),
    )


def _load_tokenizer(tokenizer_path: str | Path):
    from transformers import PreTrainedTokenizerFast

    path = Path(tokenizer_path)
    tokenizer_file = path / "tokenizer.json" if path.is_dir() else path
    return PreTrainedTokenizerFast(
        tokenizer_file=str(tokenizer_file),
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
    )


@lru_cache(maxsize=None)
def _load_hf_metric(metric_name: str):
    import evaluate

    return evaluate.load(metric_name)


def _metric_scalar(result: dict[str, Any], *preferred_keys: str) -> float:
    for key in preferred_keys:
        if key in result:
            return float(np.asarray(result[key]).reshape(-1)[0])
    if len(result) == 1:
        return float(np.asarray(next(iter(result.values()))).reshape(-1)[0])
    raise KeyError(f"Metric result does not contain any of {preferred_keys}: {sorted(result)}")


def _compute_classification_metrics(
    predictions: np.ndarray,
    references: np.ndarray,
    metric_name: str,
):
    predictions = np.asarray(predictions)
    references = np.asarray(references)
    if metric_name == "accuracy":
        result = _load_hf_metric("accuracy").compute(
            predictions=predictions,
            references=references,
        )
        return {"accuracy": _metric_scalar(result, "accuracy")}
    if metric_name in {"macro_f1", "f1_macro"}:
        result = _load_hf_metric("f1").compute(
            predictions=predictions,
            references=references,
            average="macro",
        )
        return {"macro_f1": _metric_scalar(result, "f1")}
    if metric_name in {"micro_f1", "f1_micro"}:
        result = _load_hf_metric("f1").compute(
            predictions=predictions,
            references=references,
            average="micro",
        )
        return {"micro_f1": _metric_scalar(result, "f1")}
    metric = _load_hf_metric(metric_name)
    return metric.compute(predictions=predictions, references=references)


def _nested_values(batch: dict[str, Any], column: str, key: str) -> list[Any]:
    values = batch[column]
    if isinstance(values, dict):
        return values[key]
    return [value[key] if isinstance(value, dict) else value for value in values]


def compute_sts_metrics(
    predictions: np.ndarray,
    references: np.ndarray,
    binary_threshold: float = 3.0,
) -> dict[str, float]:
    predictions = np.asarray(predictions, dtype=float).reshape(-1)
    references = np.asarray(references, dtype=float).reshape(-1)
    pred_binary = (predictions >= binary_threshold).astype(int)
    ref_binary = (references >= binary_threshold).astype(int)
    pearson = _load_hf_metric("pearsonr").compute(predictions=predictions, references=references)
    spearman = _load_hf_metric("spearmanr").compute(predictions=predictions, references=references)
    mse = _load_hf_metric("mse").compute(predictions=predictions, references=references)
    mae = _load_hf_metric("mae").compute(predictions=predictions, references=references)
    binary_f1 = _load_hf_metric("f1").compute(
        predictions=pred_binary,
        references=ref_binary,
        average="binary",
    )
    binary_accuracy = _load_hf_metric("accuracy").compute(
        predictions=pred_binary,
        references=ref_binary,
    )
    return {
        "pearsonr": _metric_scalar(pearson, "pearsonr"),
        "spearmanr": _metric_scalar(spearman, "spearmanr"),
        "mse": _metric_scalar(mse, "mse"),
        "mae": _metric_scalar(mae, "mae"),
        "binary_f1": _metric_scalar(binary_f1, "f1"),
        "binary_accuracy": _metric_scalar(binary_accuracy, "accuracy"),
    }


def compute_ner_metrics(
    predictions: list[list[str]],
    references: list[list[str]],
    metric: Any | None = None,
) -> dict[str, Any]:
    result = (metric or _load_hf_metric("seqeval")).compute(
        predictions=predictions,
        references=references,
    )
    return {"overall_f1": float(result["overall_f1"])}


def run_text_classification(
    dataset_name: str,
    model_path: str | Path,
    tokenizer_path: str | Path,
    text_col: str,
    label_col: str,
    output_dir: str | Path,
    dataset_config: str | None = None,
    dataset_revision: str | None = None,
    data_files: dict[str, str | list[str]] | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    text_pair_col: str | None = None,
    max_length: int = 128,
    metric_name: str = "accuracy",
    split_train: str = "train",
    split_eval: str = "test",
    split_validation: str | None = None,
    validation_split_ratio: float | None = None,
    validation_split_seed: int = 42,
    num_train_epochs: float = 3.0,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.0,
    weight_decay: float = 0.0,
    lr_scheduler_type: str = "linear",
    max_grad_norm: float = 1.0,
    bf16: bool = False,
    experiments_config: str | Path = "configs/experiments.yaml",
    strategy_name: str | None = None,
    seed: int = 42,
    resume_from_checkpoint: str | Path | None = None,
) -> dict:
    from kotopa.tokenization.runtime import build_runtime_strategy, transform_texts
    from kotopa.io import load_yaml
    from kotopa.reproducibility import (
        mecab_environment,
        model_parameter_counts,
        runtime_environment,
        set_global_seed,
        write_run_metadata,
    )
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    set_global_seed(seed)
    ds = _load_dataset(
        dataset_name,
        dataset_config,
        dataset_revision,
        data_files,
        dataset_kwargs,
    )
    validation_split = split_validation or split_eval
    if validation_split_ratio is not None:
        if validation_split in ds:
            raise ValueError(f"Validation split already exists: {validation_split}")
        split = ds[split_train].train_test_split(
            test_size=validation_split_ratio,
            seed=validation_split_seed,
        )
        ds[split_train] = split["train"]
        ds[validation_split] = split["test"]
    tokenizer = _load_tokenizer(tokenizer_path)
    exp_cfg = load_yaml(experiments_config)
    morph_analyzer = exp_cfg.get("morph", {}).get("analyzer", "mecab")
    strategy = build_runtime_strategy(
        tokenizer_path=tokenizer_path,
        strategy_name=strategy_name,
        experiments_config=experiments_config,
    )
    labels = sorted(set(ds[split_train][label_col]))
    num_labels = len(labels)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=num_labels)
    parameter_counts = model_parameter_counts(model)

    def tokenize(batch):
        texts = transform_texts(batch[text_col], strategy)
        if text_pair_col:
            text_pairs = transform_texts(batch[text_pair_col], strategy)
            return tokenizer(
                texts,
                text_pairs,
                truncation=True,
                max_length=max_length,
                return_token_type_ids=False,
            )
        return tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        )

    tokenized = ds.map(tokenize, batched=True)
    tokenized = tokenized.rename_column(label_col, "labels") if label_col != "labels" else tokenized
    def compute_metrics(eval_pred):
        logits, labels_ = eval_pred
        preds = np.argmax(logits, axis=-1)
        return _compute_classification_metrics(preds, labels_, metric_name)

    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
        logging_strategy="epoch",
        bf16=bf16,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        max_grad_norm=max_grad_norm,
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized[split_train],
        eval_dataset=tokenized[validation_split],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train(
        resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None
    )
    metrics = trainer.evaluate(tokenized[split_eval])
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with (Path(output_dir) / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    write_run_metadata(
        output_dir,
        task="text_classification",
        seed=seed,
        resume_from_checkpoint=(
            str(resume_from_checkpoint) if resume_from_checkpoint else None
        ),
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        dataset_revision=dataset_revision,
        data_files=data_files,
        dataset_kwargs=dataset_kwargs,
        split_train=split_train,
        split_validation=validation_split,
        validation_split_ratio=validation_split_ratio,
        validation_split_seed=validation_split_seed,
        split_eval=split_eval,
        text_col=text_col,
        text_pair_col=text_pair_col,
        label_col=label_col,
        model_path=str(model_path),
        tokenizer_path=str(tokenizer_path),
        strategy_name=strategy.name if strategy else None,
        morph_analyzer=morph_analyzer,
        labels=labels,
        num_labels=num_labels,
        max_length=max_length,
        metric_name=metric_name,
        metric_backend=HF_EVALUATE_BACKEND,
        training_args=args.to_dict(),
        parameter_counts=parameter_counts,
        mecab_environment=mecab_environment() if morph_analyzer in {"mecab", "mecab-ko"} else None,
        environment=runtime_environment(),
    )
    return metrics

def run_sts_regression(
    dataset_name: str,
    model_path: str | Path,
    tokenizer_path: str | Path,
    sentence1_col: str,
    sentence2_col: str,
    output_dir: str | Path,
    dataset_config: str | None = None,
    dataset_revision: str | None = None,
    data_files: dict[str, str | list[str]] | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    label_col: str = "labels",
    label_key: str = "real-label",
    max_length: int = 128,
    split_train: str = "train",
    split_eval: str = "validation",
    split_validation: str | None = None,
    validation_split_ratio: float | None = None,
    validation_split_seed: int = 42,
    num_train_epochs: float = 3.0,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    warmup_ratio: float = 0.0,
    weight_decay: float = 0.0,
    lr_scheduler_type: str = "linear",
    max_grad_norm: float = 1.0,
    bf16: bool = False,
    binary_threshold: float = 3.0,
    metric_name: str = "pearsonr",
    experiments_config: str | Path = "configs/experiments.yaml",
    strategy_name: str | None = None,
    seed: int = 42,
    resume_from_checkpoint: str | Path | None = None,
) -> dict[str, float]:
    from kotopa.tokenization.runtime import build_runtime_strategy, transform_texts
    from kotopa.io import load_yaml
    from kotopa.reproducibility import (
        mecab_environment,
        model_parameter_counts,
        runtime_environment,
        set_global_seed,
        write_run_metadata,
    )
    from transformers import (
        AutoModelForSequenceClassification,
        DataCollatorWithPadding,
        Trainer,
        TrainingArguments,
    )

    set_global_seed(seed)
    ds = _load_dataset(
        dataset_name,
        dataset_config,
        dataset_revision,
        data_files,
        dataset_kwargs,
    )
    validation_split = split_validation or split_eval
    if validation_split_ratio is not None:
        if validation_split in ds:
            raise ValueError(f"Validation split already exists: {validation_split}")
        split = ds[split_train].train_test_split(
            test_size=validation_split_ratio,
            seed=validation_split_seed,
        )
        ds[split_train] = split["train"]
        ds[validation_split] = split["test"]
    tokenizer = _load_tokenizer(tokenizer_path)
    exp_cfg = load_yaml(experiments_config)
    morph_analyzer = exp_cfg.get("morph", {}).get("analyzer", "mecab")
    strategy = build_runtime_strategy(
        tokenizer_path=tokenizer_path,
        strategy_name=strategy_name,
        experiments_config=experiments_config,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        num_labels=1,
        problem_type="regression",
    )
    parameter_counts = model_parameter_counts(model)

    remove_columns = ds[split_train].column_names

    def tokenize(batch):
        texts1 = transform_texts(batch[sentence1_col], strategy)
        texts2 = transform_texts(batch[sentence2_col], strategy)
        encoded = tokenizer(
            texts1,
            texts2,
            truncation=True,
            max_length=max_length,
            return_token_type_ids=False,
        )
        encoded["labels"] = [float(label) for label in _nested_values(batch, label_col, label_key)]
        return encoded

    tokenized = ds.map(tokenize, batched=True, remove_columns=remove_columns)
    def compute_metrics(eval_pred):
        predictions, labels = eval_pred
        return compute_sts_metrics(predictions, labels, binary_threshold=binary_threshold)

    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
        logging_strategy="epoch",
        bf16=bf16,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        max_grad_norm=max_grad_norm,
        load_best_model_at_end=True,
        metric_for_best_model=metric_name,
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized[split_train],
        eval_dataset=tokenized[validation_split],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train(
        resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None
    )
    metrics = trainer.evaluate(tokenized[split_eval])
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with (Path(output_dir) / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    write_run_metadata(
        output_dir,
        task="sts_regression",
        seed=seed,
        resume_from_checkpoint=(
            str(resume_from_checkpoint) if resume_from_checkpoint else None
        ),
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        dataset_revision=dataset_revision,
        data_files=data_files,
        dataset_kwargs=dataset_kwargs,
        split_train=split_train,
        split_validation=validation_split,
        validation_split_ratio=validation_split_ratio,
        validation_split_seed=validation_split_seed,
        split_eval=split_eval,
        sentence1_col=sentence1_col,
        sentence2_col=sentence2_col,
        label_col=label_col,
        label_key=label_key,
        model_path=str(model_path),
        tokenizer_path=str(tokenizer_path),
        strategy_name=strategy.name if strategy else None,
        morph_analyzer=morph_analyzer,
        max_length=max_length,
        metric_name=metric_name,
        metric_backend=HF_EVALUATE_BACKEND,
        binary_threshold=binary_threshold,
        training_args=args.to_dict(),
        parameter_counts=parameter_counts,
        mecab_environment=mecab_environment() if morph_analyzer in {"mecab", "mecab-ko"} else None,
        environment=runtime_environment(),
    )
    return metrics


def _normalize_ner_label(label: str) -> str:
    """Convert NAVER's PER-B convention to seqeval's B-PER convention."""
    entity, separator, position = label.rpartition("-")
    if separator and position in {"B", "I", "E", "S"}:
        return f"{position}-{entity}"
    return label


def _parse_token_labels(
    tokens: str | list[str],
    labels: str | list[str] | list[int],
) -> tuple[list[str], list[str] | list[int]]:
    words = tokens.split() if isinstance(tokens, str) else list(tokens)
    parsed_labels = labels.split() if isinstance(labels, str) else list(labels)
    if len(words) != len(parsed_labels):
        raise ValueError("NER tokens and labels must have the same length")
    if parsed_labels and isinstance(parsed_labels[0], str):
        parsed_labels = [_normalize_ner_label(label) for label in parsed_labels]
    return words, parsed_labels


def align_word_labels(
    words: list[str],
    transformed: str,
    labels: list[int],
    offsets: list[tuple[int, int]],
) -> list[int]:
    """Label only the first subtoken of each NAVER-NER word."""
    if len(words) != len(labels):
        raise ValueError("NER tokens and labels must have the same length")

    original = " ".join(words)
    word_start_labels: dict[int, int] = {}
    source_offset = 0
    for word, label in zip(words, labels):
        word_start_labels[source_offset] = label
        source_offset += len(word) + 1

    projected: list[int | None] = []
    source_index = 0
    for char in transformed:
        if char.isspace() or char == WORD_START_MARKER:
            projected.append(None)
            continue
        while source_index < len(original) and original[source_index].isspace():
            source_index += 1
        if source_index >= len(original) or original[source_index] != char:
            raise ValueError("Runtime tokenization changed NAVER-NER characters")
        projected.append(word_start_labels.get(source_index))
        source_index += 1

    while source_index < len(original) and original[source_index].isspace():
        source_index += 1
    if source_index != len(original):
        raise ValueError("Runtime tokenization dropped NAVER-NER characters")

    aligned = []
    for start, end in offsets:
        span_labels = {
            projected[index]
            for index in range(start, end)
            if projected[index] is not None
        }
        if len(span_labels) > 1:
            raise ValueError("A tokenizer token spans multiple NAVER-NER words")
        aligned.append(int(next(iter(span_labels))) if span_labels else -100)
    return aligned


_NER_TRUNCATION_COLUMNS = {
    "original_words": "__ner_original_words",
    "retained_words": "__ner_retained_words",
    "entity_words": "__ner_entity_words",
    "retained_entity_words": "__ner_retained_entity_words",
}


def compute_ner_truncation_statistics(
    original_words: list[int],
    retained_words: list[int],
    entity_words: list[int],
    retained_entity_words: list[int],
) -> dict[str, int | float]:
    """Summarize word-level supervision lost to sequence truncation."""
    column_lengths = {
        len(original_words),
        len(retained_words),
        len(entity_words),
        len(retained_entity_words),
    }
    if len(column_lengths) != 1:
        raise ValueError("NER truncation count columns must have the same length")
    if any(retained > original for original, retained in zip(original_words, retained_words)):
        raise ValueError("Retained NER words cannot exceed original words")
    if any(retained > original for original, retained in zip(entity_words, retained_entity_words)):
        raise ValueError("Retained NER entities cannot exceed original entities")

    truncated_examples = sum(
        retained < original for original, retained in zip(original_words, retained_words)
    )
    total_original_words = sum(original_words)
    total_retained_words = sum(retained_words)
    total_entity_words = sum(entity_words)
    total_retained_entity_words = sum(retained_entity_words)
    dropped_words = total_original_words - total_retained_words
    dropped_entity_words = total_entity_words - total_retained_entity_words
    examples = len(original_words)
    return {
        "examples": examples,
        "truncated_examples": truncated_examples,
        "truncated_example_ratio": truncated_examples / examples if examples else 0.0,
        "original_words": total_original_words,
        "retained_words": total_retained_words,
        "dropped_words": dropped_words,
        "dropped_word_ratio": (
            dropped_words / total_original_words if total_original_words else 0.0
        ),
        "entity_words": total_entity_words,
        "retained_entity_words": total_retained_entity_words,
        "dropped_entity_words": dropped_entity_words,
        "dropped_entity_word_ratio": (
            dropped_entity_words / total_entity_words if total_entity_words else 0.0
        ),
    }


def run_token_classification(
    dataset_name: str,
    model_path: str | Path,
    tokenizer_path: str | Path,
    tokens_col: str,
    label_col: str,
    output_dir: str | Path,
    dataset_config: str | None = None,
    dataset_revision: str | None = None,
    data_files: dict[str, str | list[str]] | None = None,
    dataset_kwargs: dict[str, Any] | None = None,
    max_length: int = 256,
    split_train: str = "train",
    split_eval: str = "test",
    split_validation: str | None = None,
    validation_split_ratio: float | None = None,
    validation_split_seed: int = 42,
    num_train_epochs: float = 5.0,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    warmup_ratio: float = 0.1,
    weight_decay: float = 0.01,
    lr_scheduler_type: str = "linear",
    max_grad_norm: float = 1.0,
    bf16: bool = False,
    experiments_config: str | Path = "configs/experiments.yaml",
    strategy_name: str | None = None,
    seed: int = 42,
    resume_from_checkpoint: str | Path | None = None,
) -> dict[str, float]:
    from kotopa.io import load_yaml
    from kotopa.reproducibility import (
        mecab_environment,
        model_parameter_counts,
        runtime_environment,
        set_global_seed,
        write_run_metadata,
    )
    from kotopa.tokenization.runtime import build_runtime_strategy, transform_texts
    from transformers import (
        AutoModelForTokenClassification,
        DataCollatorForTokenClassification,
        Trainer,
        TrainingArguments,
    )

    set_global_seed(seed)
    ds = _load_dataset(
        dataset_name,
        dataset_config,
        dataset_revision,
        data_files,
        dataset_kwargs,
    )
    validation_split = split_validation or split_eval
    if validation_split_ratio is not None:
        if validation_split in ds:
            raise ValueError(f"Validation split already exists: {validation_split}")
        split = ds[split_train].train_test_split(
            test_size=validation_split_ratio,
            seed=validation_split_seed,
        )
        ds[split_train] = split["train"]
        ds[validation_split] = split["test"]

    def parse_rows(batch):
        parsed = [
            _parse_token_labels(tokens, labels)
            for tokens, labels in zip(batch[tokens_col], batch[label_col])
        ]
        return {
            tokens_col: [tokens for tokens, _ in parsed],
            label_col: [labels for _, labels in parsed],
        }

    ds = ds.map(parse_rows, batched=True)
    tokenizer = _load_tokenizer(tokenizer_path)
    exp_cfg = load_yaml(experiments_config)
    morph_analyzer = exp_cfg.get("morph", {}).get("analyzer", "mecab")
    strategy = build_runtime_strategy(
        tokenizer_path=tokenizer_path,
        strategy_name=strategy_name,
        experiments_config=experiments_config,
    )
    label_feature = ds[split_train].features[label_col]
    if hasattr(label_feature, "feature") and hasattr(label_feature.feature, "names"):
        label_names = list(label_feature.feature.names)
    else:
        label_names = sorted(
            {label for row in ds[split_train][label_col] for label in row}
        )
    id2label = dict(enumerate(label_names))
    label2id = {label: index for index, label in id2label.items()}
    if "O" not in label2id:
        raise ValueError("NER label set must contain the outside label 'O'")
    outside_label_id = label2id["O"]
    model = AutoModelForTokenClassification.from_pretrained(
        model_path,
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
    )
    parameter_counts = model_parameter_counts(model)

    def tokenize(batch):
        originals = [" ".join(tokens) for tokens in batch[tokens_col]]
        transformed = transform_texts(originals, strategy)
        encoded = tokenizer(
            transformed,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
            return_token_type_ids=False,
        )
        offsets = encoded.pop("offset_mapping")
        original_label_ids = [
            [label2id[label] if isinstance(label, str) else int(label) for label in labels]
            for labels in batch[label_col]
        ]
        aligned_labels = [
            align_word_labels(
                words,
                changed,
                labels,
                item_offsets,
            )
            for words, changed, labels, item_offsets in zip(
                batch[tokens_col], transformed, original_label_ids, offsets
            )
        ]
        encoded["labels"] = aligned_labels
        encoded[_NER_TRUNCATION_COLUMNS["original_words"]] = [
            len(labels) for labels in original_label_ids
        ]
        encoded[_NER_TRUNCATION_COLUMNS["retained_words"]] = [
            sum(label != -100 for label in labels) for labels in aligned_labels
        ]
        encoded[_NER_TRUNCATION_COLUMNS["entity_words"]] = [
            sum(label != outside_label_id for label in labels) for labels in original_label_ids
        ]
        encoded[_NER_TRUNCATION_COLUMNS["retained_entity_words"]] = [
            sum(label not in {-100, outside_label_id} for label in labels)
            for labels in aligned_labels
        ]
        return encoded

    tokenized = ds.map(
        tokenize,
        batched=True,
        remove_columns=ds[split_train].column_names,
    )
    truncation_statistics = {}
    for split_name, split_dataset in tokenized.items():
        original_words = split_dataset[_NER_TRUNCATION_COLUMNS["original_words"]]
        retained_words = split_dataset[_NER_TRUNCATION_COLUMNS["retained_words"]]
        entity_words = split_dataset[_NER_TRUNCATION_COLUMNS["entity_words"]]
        retained_entity_words = split_dataset[_NER_TRUNCATION_COLUMNS["retained_entity_words"]]
        truncation_statistics[split_name] = compute_ner_truncation_statistics(
            original_words,
            retained_words,
            entity_words,
            retained_entity_words,
        )
    tokenized = tokenized.remove_columns(list(_NER_TRUNCATION_COLUMNS.values()))
    metric = _load_hf_metric("seqeval")

    def compute_metrics(eval_pred):
        logits, references = eval_pred
        predictions = np.argmax(logits, axis=-1)
        true_predictions = [
            [label_names[pred] for pred, ref in zip(pred_row, ref_row) if ref != -100]
            for pred_row, ref_row in zip(predictions, references)
        ]
        true_references = [
            [label_names[ref] for ref in ref_row if ref != -100]
            for ref_row in references
        ]
        return compute_ner_metrics(
            true_predictions,
            true_references,
            metric=metric,
        )

    args = TrainingArguments(
        output_dir=str(output_dir),
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        disable_tqdm=True,
        logging_strategy="epoch",
        bf16=bf16,
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        num_train_epochs=num_train_epochs,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        lr_scheduler_type=lr_scheduler_type,
        max_grad_norm=max_grad_norm,
        load_best_model_at_end=True,
        metric_for_best_model="overall_f1",
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tokenized[split_train],
        eval_dataset=tokenized[validation_split],
        processing_class=tokenizer,
        data_collator=DataCollatorForTokenClassification(tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train(
        resume_from_checkpoint=str(resume_from_checkpoint) if resume_from_checkpoint else None
    )
    metrics = trainer.evaluate(tokenized[split_eval])
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    (Path(output_dir) / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_run_metadata(
        output_dir,
        task="token_classification",
        seed=seed,
        dataset_name=dataset_name,
        dataset_config=dataset_config,
        dataset_revision=dataset_revision,
        data_files=data_files,
        dataset_kwargs=dataset_kwargs,
        split_train=split_train,
        split_validation=validation_split,
        validation_split_ratio=validation_split_ratio,
        validation_split_seed=validation_split_seed,
        split_eval=split_eval,
        tokens_col=tokens_col,
        label_col=label_col,
        model_path=str(model_path),
        tokenizer_path=str(tokenizer_path),
        strategy_name=strategy.name if strategy else None,
        morph_analyzer=morph_analyzer,
        labels=label_names,
        max_length=max_length,
        metric_name="seqeval",
        metric_backend=HF_EVALUATE_BACKEND,
        truncation_statistics=truncation_statistics,
        training_args=args.to_dict(),
        parameter_counts=parameter_counts,
        mecab_environment=mecab_environment() if morph_analyzer in {"mecab", "mecab-ko"} else None,
        environment=runtime_environment(),
    )
    return metrics
