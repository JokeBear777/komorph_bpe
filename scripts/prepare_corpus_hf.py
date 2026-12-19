from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kotopa.io import load_yaml
from kotopa.sanitation import sanitize_text


DEFAULT_TOKEN_COUNT_BUCKETS = [64, 128, 256, 512, 1024]


def parse_args():
    p = argparse.ArgumentParser(description="Prepare tokenizer/MLM corpus from a Hugging Face dataset.")
    p.add_argument("--config", default="configs/pretraining_data.yaml")
    p.add_argument("--dataset", default=None)
    p.add_argument("--dataset-config", default=None)
    p.add_argument("--revision", default=None)
    p.add_argument("--split", default=None)
    p.add_argument("--text-col", default=None)
    p.add_argument("--train-out", default=None)
    p.add_argument("--valid-out", default=None)
    p.add_argument("--report-out", default=None)
    p.add_argument("--valid-ratio", type=float, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--streaming", action="store_true")
    p.add_argument("--no-shuffle", action="store_true")
    p.add_argument("--shuffle-buffer-size", type=int, default=None)
    p.add_argument("--max-records", type=int, default=None)
    p.add_argument("--no-deduplicate", action="store_true")
    p.add_argument("--no-tokenizer-subsets", action="store_true")
    p.add_argument("--tokenizer-subset-ratios", default=None)
    p.add_argument("--tokenizer-subset-out-dir", default=None)
    p.add_argument("--source-col", default=None)
    p.add_argument("--token-count-col", default=None)
    return p.parse_args()


def _option(args, cfg: dict[str, Any], name: str, default: Any = None) -> Any:
    cli_value = getattr(args, name.replace("-", "_"), None)
    return cli_value if cli_value is not None else cfg.get(name, default)


def _clean_text(value: Any) -> str:
    return sanitize_text(value).text


def _dedup_key(text: str) -> bytes:
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def _parse_float_list(value: Any, default: list[float]) -> list[float]:
    if value is None:
        return default
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",") if part.strip()]
        return [float(part) for part in values]
    return [float(part) for part in value]


def _parse_int_list(value: Any, default: list[int]) -> list[int]:
    if value is None:
        return default
    if isinstance(value, str):
        values = [part.strip() for part in value.split(",") if part.strip()]
        return [int(part) for part in values]
    return [int(part) for part in value]


def _ratio_label(ratio: float) -> str:
    pct = ratio * 100
    if pct.is_integer():
        return f"{int(pct)}pct"
    return f"{pct:g}".replace(".", "p") + "pct"


def _token_count_bucket(value: Any, buckets: list[int]) -> str:
    try:
        token_count = int(value)
    except (TypeError, ValueError):
        return "missing"
    for upper in buckets:
        if token_count <= upper:
            return f"le_{upper}"
    return f"gt_{buckets[-1]}" if buckets else "all"


def _stable_unit_interval(*parts: Any) -> float:
    text = "\u241f".join(str(part) for part in parts)
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big") / 2**64


def _sample_in_stratum(
    text: str,
    source: str,
    token_bucket: str,
    ratio: float,
    seed: int,
) -> bool:
    return _stable_unit_interval(seed, source, token_bucket, text) < ratio


def _char_bucket(ch: str) -> str:
    codepoint = ord(ch)
    if 0xAC00 <= codepoint <= 0xD7A3 or 0x1100 <= codepoint <= 0x11FF or 0x3130 <= codepoint <= 0x318F:
        return "hangul"
    if ch.isdigit():
        return "digit"
    if "A" <= ch <= "Z" or "a" <= ch <= "z":
        return "latin"
    import unicodedata

    category = unicodedata.category(ch)
    if category.startswith("P"):
        return "punct"
    if category.startswith("S"):
        return "symbol"
    return "other"


def _length_bucket(length: int) -> str:
    for upper in [64, 128, 256, 512, 1024, 2048, 4096]:
        if length <= upper:
            return f"le_{upper}"
    return "gt_4096"


def _update_profile(
    profile: dict[str, Any],
    text: str,
    source: str,
    token_bucket: str,
    token_count: Any,
) -> None:
    profile["records"] += 1
    profile["chars"] += len(text)
    profile["source_counts"][source] += 1
    profile["token_count_bucket_counts"][token_bucket] += 1
    profile["stratum_counts"][f"{source}::{token_bucket}"] += 1
    profile["length_bucket_counts"][_length_bucket(len(text))] += 1
    for ch in text:
        profile["char_category_counts"][_char_bucket(ch)] += 1
    try:
        profile["token_count_sum"] += int(token_count)
    except (TypeError, ValueError):
        profile["missing_token_count"] += 1


def _new_profile() -> dict[str, Any]:
    return {
        "records": 0,
        "chars": 0,
        "token_count_sum": 0,
        "missing_token_count": 0,
        "source_counts": Counter(),
        "token_count_bucket_counts": Counter(),
        "stratum_counts": Counter(),
        "length_bucket_counts": Counter(),
        "char_category_counts": Counter(),
    }


def _finalize_profile(profile: dict[str, Any]) -> dict[str, Any]:
    records = int(profile["records"])
    chars = int(profile["chars"])
    return {
        "records": records,
        "chars": chars,
        "avg_chars_per_record": chars / records if records else 0.0,
        "token_count_sum": int(profile["token_count_sum"]),
        "avg_token_count": profile["token_count_sum"] / records if records else 0.0,
        "missing_token_count": int(profile["missing_token_count"]),
        "source_counts": dict(sorted(profile["source_counts"].items())),
        "token_count_bucket_counts": dict(sorted(profile["token_count_bucket_counts"].items())),
        "stratum_counts": dict(sorted(profile["stratum_counts"].items())),
        "length_bucket_counts": dict(sorted(profile["length_bucket_counts"].items())),
        "char_category_counts": dict(sorted(profile["char_category_counts"].items())),
    }


def _write_profiles(path: Path, profiles: dict[str, dict[str, Any]], metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "profiles": {name: _finalize_profile(profile) for name, profile in profiles.items()},
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _sanitation_report(
    *,
    input_count: int,
    accepted_count: int,
    train_count: int,
    valid_count: int,
    removed_records: Counter[str],
    removed_characters: Counter[str],
    min_chars: int,
    deduplicate: bool,
) -> dict[str, Any]:
    return {
        "input_records": input_count,
        "accepted_records": accepted_count,
        "train_records": train_count,
        "valid_records": valid_count,
        "removed_records": dict(sorted(removed_records.items())),
        "removed_characters": dict(sorted(removed_characters.items())),
        "min_chars": min_chars,
        "deduplicate": deduplicate,
        "whitespace_rule": (
            "Collapse each run of Unicode whitespace to one ASCII space "
            "and strip leading/trailing whitespace."
        ),
        "unicode_normalization": None,
    }


def _iter_texts(
    dataset,
    text_col: str,
    min_chars: int,
    deduplicate: bool,
):
    seen: set[bytes] = set()
    for row in dataset:
        text = _clean_text(row.get(text_col))
        if len(text) < min_chars:
            continue
        if deduplicate:
            key = _dedup_key(text)
            if key in seen:
                continue
            seen.add(key)
        yield text


def _dataset_len(dataset) -> int | None:
    try:
        return len(dataset)
    except TypeError:
        return None


def main() -> None:
    args = parse_args()
    cfg = load_yaml(args.config)

    dataset_name = _option(args, cfg, "dataset")
    dataset_config = _option(args, cfg, "dataset_config")
    dataset_revision = _option(args, cfg, "revision")
    split = _option(args, cfg, "split", "train")
    text_col = _option(args, cfg, "text_col", "text")
    train_out = Path(
        _option(args, cfg, "train_out", "data/processed/corpus.min_sanitized.txt")
    )
    valid_out = Path(
        _option(args, cfg, "valid_out", "data/processed/valid.min_sanitized.txt")
    )
    report_out = Path(
        _option(
            args,
            cfg,
            "report_out",
            "data/processed/corpus_min_sanitation_report.json",
        )
    )
    valid_ratio = float(_option(args, cfg, "valid_ratio", 0.01))
    if valid_ratio < 0 or valid_ratio > 1:
        raise ValueError(f"valid_ratio must be in [0, 1], got {valid_ratio}")
    seed = int(_option(args, cfg, "seed", 42))
    streaming = bool(args.streaming or cfg.get("streaming", False))
    shuffle = bool(cfg.get("shuffle", True)) and not args.no_shuffle
    shuffle_buffer_size = int(_option(args, cfg, "shuffle_buffer_size", 10000))
    max_records = _option(args, cfg, "max_records")
    max_records = int(max_records) if max_records is not None else None
    min_chars = 1
    deduplicate = bool(cfg.get("deduplicate", False)) and not args.no_deduplicate
    subset_cfg = dict(cfg.get("tokenizer_subsets", {}))
    tokenizer_subsets_enabled = bool(subset_cfg.get("enabled", False)) and not args.no_tokenizer_subsets
    tokenizer_subset_out_dir = Path(
        args.tokenizer_subset_out_dir
        or subset_cfg.get("out_dir", "data/processed/tokenizer_subsets")
    )
    tokenizer_subset_ratios = _parse_float_list(
        args.tokenizer_subset_ratios,
        _parse_float_list(subset_cfg.get("ratios"), [0.05, 0.10, 0.20]),
    )
    for ratio in tokenizer_subset_ratios:
        if ratio <= 0 or ratio > 1:
            raise ValueError(f"tokenizer subset ratios must be in (0, 1], got {ratio}")
    source_col = args.source_col or subset_cfg.get("source_col", "source")
    token_count_col = args.token_count_col or subset_cfg.get("token_count_col", "token_count")
    token_count_buckets = _parse_int_list(
        subset_cfg.get("token_count_buckets"),
        DEFAULT_TOKEN_COUNT_BUCKETS,
    )

    if not dataset_name:
        raise ValueError("dataset must be provided in config or via --dataset")

    from datasets import load_dataset

    print(f"loading HF dataset: dataset={dataset_name}, split={split}, streaming={streaming}", flush=True)
    ds = load_dataset(
        dataset_name,
        dataset_config,
        split=split,
        streaming=streaming,
        revision=dataset_revision,
    )
    if shuffle:
        print(f"shuffling dataset: seed={seed}, streaming={streaming}", flush=True)
        ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer_size) if streaming else ds.shuffle(seed=seed)

    rng = random.Random(seed)
    train_out.parent.mkdir(parents=True, exist_ok=True)
    valid_out.parent.mkdir(parents=True, exist_ok=True)
    if tokenizer_subsets_enabled:
        tokenizer_subset_out_dir.mkdir(parents=True, exist_ok=True)

    train_count = 0
    valid_count = 0
    accepted_count = 0
    input_count = 0
    removed_records: Counter[str] = Counter()
    removed_characters: Counter[str] = Counter()
    seen_texts: set[bytes] = set()
    subset_files = {}
    subset_profiles = {}
    full_train_profile = _new_profile()
    for ratio in tokenizer_subset_ratios if tokenizer_subsets_enabled else []:
        label = _ratio_label(ratio)
        subset_files[ratio] = (
            tokenizer_subset_out_dir / f"tokenizer_train_{label}.min_sanitized.txt"
        ).open("w", encoding="utf-8")
        subset_profiles[label] = _new_profile()

    try:
        with train_out.open("w", encoding="utf-8") as train_f, valid_out.open("w", encoding="utf-8") as valid_f:
            iterator = tqdm(
                ds,
                total=_dataset_len(ds),
                desc="prepare-corpus",
                unit="rows",
                dynamic_ncols=True,
            )
            for row in iterator:
                input_count += 1
                sanitation = sanitize_text(row.get(text_col))
                removed_characters.update(sanitation.removed_characters)
                if not sanitation.accepted:
                    removed_records[sanitation.rejection_reason or "unknown"] += 1
                    continue
                text = sanitation.text
                if deduplicate:
                    key = _dedup_key(text)
                    if key in seen_texts:
                        removed_records["duplicate"] += 1
                        continue
                    seen_texts.add(key)

                if max_records is not None and accepted_count >= max_records:
                    break

                accepted_count += 1
                if rng.random() < valid_ratio:
                    valid_f.write(text + "\n")
                    valid_count += 1
                else:
                    train_f.write(text + "\n")
                    train_count += 1
                    if tokenizer_subsets_enabled:
                        source = str(row.get(source_col) or "missing")
                        token_count = row.get(token_count_col)
                        token_bucket = _token_count_bucket(token_count, token_count_buckets)
                        _update_profile(full_train_profile, text, source, token_bucket, token_count)
                        for ratio, subset_f in subset_files.items():
                            if _sample_in_stratum(text, source, token_bucket, ratio=ratio, seed=seed):
                                subset_f.write(text + "\n")
                                _update_profile(
                                    subset_profiles[_ratio_label(ratio)],
                                    text,
                                    source,
                                    token_bucket,
                                    token_count,
                                )

                iterator.set_postfix(
                    train=train_count,
                    valid=valid_count,
                    removed=sum(removed_records.values()),
                )
    finally:
        for subset_f in subset_files.values():
            subset_f.close()

    if tokenizer_subsets_enabled:
        profile_path = tokenizer_subset_out_dir / "tokenizer_subset_profiles.json"
        profiles = {"train_full": full_train_profile, **subset_profiles}
        _write_profiles(
            profile_path,
            profiles=profiles,
            metadata={
                "dataset": dataset_name,
                "dataset_config": dataset_config,
                "dataset_revision": dataset_revision,
                "split": split,
                "text_col": text_col,
                "source_col": source_col,
                "token_count_col": token_count_col,
                "token_count_buckets": token_count_buckets,
                "ratios": tokenizer_subset_ratios,
                "seed": seed,
                "sampling": "deterministic_source_x_token_count_bucket_hash",
                "note": (
                    "Tokenizer subsets are sampled from train records only, "
                    "after minimal input sanitation and optional exact deduplication."
                ),
            },
        )

    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(
        json.dumps(
            _sanitation_report(
                input_count=input_count,
                accepted_count=accepted_count,
                train_count=train_count,
                valid_count=valid_count,
                removed_records=removed_records,
                removed_characters=removed_characters,
                min_chars=min_chars,
                deduplicate=deduplicate,
            ),
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print(
        "saved HF corpus: "
        f"dataset={dataset_name}, split={split}, train={train_count}, valid={valid_count}, "
        f"removed={sum(removed_records.values())}, deduplicate={deduplicate}, "
        f"train_out={train_out}, valid_out={valid_out}, report_out={report_out}"
    )
    if tokenizer_subsets_enabled:
        print(f"saved tokenizer subset profiles: {tokenizer_subset_out_dir / 'tokenizer_subset_profiles.json'}")


if __name__ == "__main__":
    main()
