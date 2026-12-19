from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from kotopa.sanitation import settings_from_config
from kotopa.tokenization.strategies import build_strategy
from kotopa.io import ensure_dir, load_yaml, save_json


def _cache_meta_path(prepared_path: Path) -> Path:
    return prepared_path.with_suffix(".meta.json")


def _boundary_stats_path(prepared_path: Path) -> Path:
    return prepared_path.with_suffix(".boundary_stats.json")


def _tokenizer_artifact_meta_path(tokenizer_dir: Path) -> Path:
    return tokenizer_dir / "artifact_meta.json"


def _load_boundary_stats(prepared_path: Path) -> dict:
    path = _boundary_stats_path(prepared_path)
    return json.loads(path.read_text(encoding="utf-8"))


def _expected_tokenizer_artifact_meta(
    *,
    row: dict,
    strategy,
    source_corpus_path: Path,
    experiments_config: str | Path,
    special_tokens: list[str],
) -> dict:
    return {
        "schema_version": "tokenizer-artifact-v1",
        "name": str(row["name"]),
        "algorithm": strategy.name,
        "vocab_size": int(row["vocab_size"]),
        "special_tokens": list(special_tokens),
        "source_corpus_path": str(source_corpus_path),
        "experiments_config": str(experiments_config),
        "strategy_metadata": strategy.strategy_metadata(),
    }


def _tokenizer_artifact_meta_matches(tokenizer_dir: Path, expected: dict) -> bool:
    meta_path = _tokenizer_artifact_meta_path(tokenizer_dir)
    tokenizer_json = tokenizer_dir / "tokenizer.json"
    if not tokenizer_json.exists() or not meta_path.exists():
        return False
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    for key, value in expected.items():
        if metadata.get(key) != value:
            return False
    return True


def _write_tokenizer_artifact_meta(tokenizer_dir: Path, expected: dict) -> None:
    save_json(_tokenizer_artifact_meta_path(tokenizer_dir), expected)


def _write_prepared_corpus_meta(
    prepared_path: Path,
    strategy,
    source_corpus_path: Path,
    experiments_config: str | Path,
    prepare_status: str,
    cache_signature: dict | None = None,
) -> None:
    metadata = {
        "strategy": strategy.name,
        "prepare_status": prepare_status,
        "prepared_corpus_path": str(prepared_path),
        "boundary_stats_path": str(_boundary_stats_path(prepared_path)),
        "boundary_stats": _load_boundary_stats(prepared_path),
        "source_corpus_path": str(source_corpus_path),
        "experiments_config": str(experiments_config),
        "strategy_metadata": strategy.strategy_metadata(),
    }
    if cache_signature is not None:
        metadata["cache_signature"] = cache_signature
    save_json(
        _cache_meta_path(prepared_path),
        metadata,
    )


def _prepared_corpus_meta_matches(
    prepared_path: Path,
    strategy,
    source_corpus_path: Path,
    experiments_config: str | Path,
    cache_signature: dict | None = None,
) -> bool:
    meta_path = _cache_meta_path(prepared_path)
    stats_path = _boundary_stats_path(prepared_path)
    if not meta_path.exists() or not stats_path.exists():
        return False
    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        metadata.get("strategy") == strategy.name
        and metadata.get("source_corpus_path") == str(source_corpus_path)
        and metadata.get("experiments_config") == str(experiments_config)
        and metadata.get("strategy_metadata") == strategy.strategy_metadata()
        and (
            cache_signature is None
            or metadata.get("cache_signature") == cache_signature
        )
    )


def train_from_grid(
    grid: pd.DataFrame,
    corpus_path: str | Path,
    out_dir: str | Path,
    experiments_config: str | Path = "configs/experiments.yaml",
    overwrite: bool = False,
    cache_dir: str | Path = "artifacts/pretokenized_corpora",
) -> list[dict[str, str]]:
    cfg = load_yaml(experiments_config)
    special_tokens = cfg.get("special_tokens", ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    morph_analyzer = cfg.get("morph", {}).get("analyzer", "mecab")
    tokenization_settings = settings_from_config(cfg)
    tokenizer_training = cfg.get("tokenizer_training", {})
    configured_num_proc = tokenizer_training.get("pretokenize_num_proc", 1)
    pretokenize_num_proc = (
        min(os.cpu_count() or 1, 4)
        if str(configured_num_proc).lower() == "auto"
        else int(configured_num_proc)
    )
    pretokenize_chunk_lines = int(
        tokenizer_training.get("pretokenize_chunk_lines", 256)
    )
    pretokenize_progress_seconds = float(
        tokenizer_training.get("pretokenize_progress_seconds", 30.0)
    )
    out_dir = ensure_dir(out_dir)
    cache_dir = ensure_dir(cache_dir)
    corpus_path = Path(corpus_path)

    logs = []
    prepared_by_algorithm = {}
    for row in tqdm(grid.to_dict("records"), desc="train-tokenizers"):
        name = row["name"]
        save_dir = out_dir / name
        algorithm = name.split("-", 1)[0]
        strategy = build_strategy(
            algorithm,
            morph_analyzer=morph_analyzer,
            settings=tokenization_settings,
            config=cfg,
        )
        expected_artifact_meta = _expected_tokenizer_artifact_meta(
            row=row,
            strategy=strategy,
            source_corpus_path=corpus_path,
            experiments_config=experiments_config,
            special_tokens=special_tokens,
        )
        artifact_status = "new"
        if (save_dir / "tokenizer.json").exists() and not overwrite:
            if _tokenizer_artifact_meta_matches(save_dir, expected_artifact_meta):
                logs.append({"name": name, "status": "skipped", "path": str(save_dir)})
                continue
            artifact_status = "rebuilt_stale_artifact"
        if algorithm in prepared_by_algorithm:
            prepared_path, prepare_status, prepare_seconds = prepared_by_algorithm[algorithm]
            row_prepare_status = "reused"
            row_prepare_seconds = 0.0
        else:
            prepare_start = time.perf_counter()
            prepared_path, prepare_status = strategy.prepare_training_corpus(
                corpus_path,
                cache_dir=cache_dir,
                overwrite=overwrite,
                num_proc=pretokenize_num_proc,
                chunk_lines=pretokenize_chunk_lines,
                progress_interval_seconds=pretokenize_progress_seconds,
            )
            if (
                prepare_status == "cached"
                and not _prepared_corpus_meta_matches(
                    prepared_path,
                    strategy=strategy,
                    source_corpus_path=corpus_path,
                    experiments_config=experiments_config,
                )
            ):
                prepared_path, _ = strategy.prepare_training_corpus(
                    corpus_path,
                    cache_dir=cache_dir,
                    overwrite=True,
                    num_proc=pretokenize_num_proc,
                    chunk_lines=pretokenize_chunk_lines,
                    progress_interval_seconds=pretokenize_progress_seconds,
                )
                prepare_status = "rebuilt_stale_cache"
            prepare_seconds = time.perf_counter() - prepare_start
            if (
                prepare_status in {"built", "rebuilt_stale_cache"}
                or not _cache_meta_path(prepared_path).exists()
            ):
                _write_prepared_corpus_meta(
                    prepared_path=prepared_path,
                    strategy=strategy,
                    source_corpus_path=corpus_path,
                    experiments_config=experiments_config,
                    prepare_status=prepare_status,
                )
            prepared_by_algorithm[algorithm] = (prepared_path, prepare_status, prepare_seconds)
            row_prepare_status = prepare_status
            row_prepare_seconds = prepare_seconds

        train_start = time.perf_counter()
        boundary_stats = _load_boundary_stats(prepared_path)
        strategy.train_prepared(
            prepared_path,
            save_dir,
            vocab_size=int(row["vocab_size"]),
            special_tokens=special_tokens,
            extra_meta={
                "prepared_corpus_path": str(prepared_path),
                "prepared_corpus_status": row_prepare_status,
                "boundary_stats_path": (
                    str(_boundary_stats_path(prepared_path))
                    if boundary_stats is not None
                    else ""
                ),
                "boundary_stats": boundary_stats or {},
                "source_corpus_path": str(corpus_path),
            },
        )
        _write_tokenizer_artifact_meta(save_dir, expected_artifact_meta)
        train_seconds = time.perf_counter() - train_start
        logs.append(
            {
                "name": name,
                "status": "trained",
                "path": str(save_dir),
                "prepared_corpus_path": str(prepared_path),
                "artifact_status": artifact_status,
                "prepare_status": row_prepare_status,
                "prepare_seconds": f"{row_prepare_seconds:.6f}",
                "train_seconds": f"{train_seconds:.6f}",
            }
        )
    return logs
