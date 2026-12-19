from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Iterable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kotopa.config import make_experiment_grid  # noqa: E402
from kotopa.io import load_yaml  # noqa: E402
from kotopa.tokenization.runtime import build_runtime_strategy, transform_texts  # noqa: E402
from kotopa.training.mlm import _pack_token_rows, _pack_tokenized_dataset  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build packed 128/512 MLM datasets without starting training."
    )
    parser.add_argument("--train-file", default="data/processed/corpus.min_sanitized.txt")
    parser.add_argument("--valid-file", default="data/processed/valid.min_sanitized.txt")
    parser.add_argument("--tokenizer-dir", default="artifacts/tokenizers")
    parser.add_argument("--out-dir", default="artifacts/mapped_datasets")
    parser.add_argument("--config", default="configs/model_bert_medium.yaml")
    parser.add_argument("--experiments-config", default="configs/experiments.yaml")
    parser.add_argument("--names", nargs="*")
    parser.add_argument("--lengths", nargs="+", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-proc", type=int)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def pack_token_rows(
    rows: Iterable[list[int]],
    *,
    max_length: int,
    cls_token_id: int,
    sep_token_id: int,
    buffer: list[int] | None = None,
    flush: bool = True,
) -> Iterator[dict[str, list[int]]]:
    yield from _pack_token_rows(
        ({"input_ids": input_ids} for input_ids in rows),
        max_length=max_length,
        cls_token_id=cls_token_id,
        sep_token_id=sep_token_id,
        buffer=buffer,
        flush=flush,
    )


def tokenize_documents(
    source,
    *,
    tokenizer,
    strategy,
    batch_size: int,
    num_proc: int,
    desc: str,
):
    def tokenize_batch(batch):
        texts = transform_texts(batch["text"], strategy)
        encoded = tokenizer(
            texts,
            add_special_tokens=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        return {"input_ids": encoded["input_ids"]}

    map_kwargs = {"num_proc": num_proc} if num_proc > 1 else {}
    return source.map(
        tokenize_batch,
        batched=True,
        batch_size=batch_size,
        remove_columns=["text"],
        load_from_cache_file=False,
        desc=desc,
        **map_kwargs,
    )


def pack_documents(
    tokenized_documents,
    *,
    max_length: int,
    cls_token_id: int,
    sep_token_id: int,
    batch_size: int,
    desc: str,
):
    return _pack_tokenized_dataset(
        tokenized_documents,
        max_length=max_length,
        cls_token_id=cls_token_id,
        sep_token_id=sep_token_id,
        batch_size=batch_size,
        desc=desc,
    )


def saved_dataset_is_complete(path: str | Path) -> bool:
    path = Path(path)
    dataset_dict_path = path / "dataset_dict.json"
    if dataset_dict_path.exists():
        try:
            splits = json.loads(dataset_dict_path.read_text(encoding="utf-8"))["splits"]
        except (KeyError, TypeError, ValueError):
            return False
        if not isinstance(splits, list):
            return False
        return bool(splits) and all(
            (path / split / "state.json").exists()
            and (path / split / "dataset_info.json").exists()
            for split in splits
        )
    return (path / "state.json").exists() and (path / "dataset_info.json").exists()


def main():
    args = parse_args()

    from datasets import load_dataset
    from transformers import PreTrainedTokenizerFast

    model_cfg = load_yaml(args.config)
    train_cfg = model_cfg["training"]
    lengths = args.lengths or [
        int(train_cfg["max_seq_length"]),
        int(train_cfg["long_sequence_max_seq_length"]),
    ]
    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else int(train_cfg.get("dataset_map_batch_size", 128))
    )
    num_proc = (
        args.num_proc
        if args.num_proc is not None
        else int(train_cfg.get("dataset_map_num_proc", 1))
    )
    if batch_size < 1 or num_proc < 1:
        raise ValueError("batch-size and num-proc must be positive")

    grid = make_experiment_grid(args.experiments_config)
    if args.names:
        grid = grid[grid["name"].isin(args.names)]
        missing = sorted(set(args.names) - set(grid["name"]))
        if missing:
            raise ValueError(f"Unknown names: {missing}")

    data_files = {"train": args.train_file}
    if args.valid_file:
        data_files["validation"] = args.valid_file
    source = load_dataset("text", data_files=data_files)
    output_root = Path(args.out_dir)

    for row in grid.to_dict("records"):
        name = str(row["name"])
        pending_outputs = []
        for max_length in dict.fromkeys(lengths):
            output_path = output_root / f"{name}-packed-seq{max_length}"
            if output_path.exists() and not args.overwrite:
                if not saved_dataset_is_complete(output_path):
                    raise ValueError(
                        f"Incomplete mapped dataset; rerun with --overwrite: {output_path}"
                    )
                print(f"[skip] {output_path}")
                continue
            pending_outputs.append((max_length, output_path))

        if not pending_outputs:
            continue

        tokenizer_path = Path(args.tokenizer_dir) / name
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_file=str(tokenizer_path / "tokenizer.json"),
            unk_token="[UNK]",
            pad_token="[PAD]",
            cls_token="[CLS]",
            sep_token="[SEP]",
            mask_token="[MASK]",
        )
        strategy = build_runtime_strategy(
            tokenizer_path=tokenizer_path,
            experiments_config=args.experiments_config,
        )

        print(f"[tokenize] {name} -> shared token ID stream")
        tokenized_documents = tokenize_documents(
            source,
            tokenizer=tokenizer,
            strategy=strategy,
            batch_size=batch_size,
            num_proc=num_proc,
            desc=f"{name}:tokenize",
        )

        for max_length, output_path in pending_outputs:
            partial_path = output_path.with_name(f"{output_path.name}.partial")
            if partial_path.exists():
                shutil.rmtree(partial_path)
            print(f"[map] {name} seq={max_length} -> {output_path}")
            mapped = pack_documents(
                tokenized_documents,
                max_length=max_length,
                cls_token_id=tokenizer.cls_token_id,
                sep_token_id=tokenizer.sep_token_id,
                batch_size=batch_size,
                desc=f"{name}:seq{max_length}",
            )
            partial_path.parent.mkdir(parents=True, exist_ok=True)
            mapped.save_to_disk(partial_path)
            if output_path.exists():
                shutil.rmtree(output_path)
            partial_path.replace(output_path)
            print(f"[done] {output_path}")


if __name__ == "__main__":
    main()
