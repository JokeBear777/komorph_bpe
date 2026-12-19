from __future__ import annotations

import math
from collections import Counter
from itertools import islice
from pathlib import Path
from typing import Any

import pandas as pd
from tokenizers import Tokenizer
from tqdm.auto import tqdm

from kotopa.io import load_yaml
from kotopa.tokenization.runtime import build_runtime_strategy
from kotopa.tokenization.strategies import TokenizerStrategy


SPECIAL_TOKENS = {"[CLS]", "[SEP]", "[PAD]", "[MASK]"}
DEFAULT_EFFICIENCY_BATCH_SIZE = 8192


def load_tokenizer(path: str | Path) -> Tokenizer:
    path = Path(path)
    return Tokenizer.from_file(str(path / "tokenizer.json" if path.is_dir() else path))


def _encoded_content_token_batches(
    tokenizer: Tokenizer,
    transformed_texts: list[str],
) -> list[list[str]]:
    return [
        [token for token in encoding.tokens if token not in SPECIAL_TOKENS]
        for encoding in tokenizer.encode_batch(transformed_texts)
    ]


def _token_entropy(counts: Counter[str]) -> float:
    total = sum(counts.values())
    if not total:
        return 0.0
    return -sum((count / total) * math.log2(count / total) for count in counts.values())


def _efficiency_batch_size(experiments_config: str | Path) -> int:
    cfg = load_yaml(experiments_config)
    intrinsic_cfg = cfg.get("intrinsic", {})
    return int(intrinsic_cfg.get("efficiency_batch_size", DEFAULT_EFFICIENCY_BATCH_SIZE))


def compute_token_efficiency(
    tokenizer: Tokenizer,
    corpus_path: str | Path,
    sample_size: int | None = None,
    strategy: TokenizerStrategy | None = None,
    efficiency_batch_size: int = DEFAULT_EFFICIENCY_BATCH_SIZE,
) -> dict[str, float]:
    """Compute intrinsic tokenizer metrics on raw held-out text.

    Fertility is the number of encoded content tokens per whitespace-delimited
    eojeol in the original text.  The denominator is counted before a runtime
    morphology strategy inserts any additional split points.
    """
    if efficiency_batch_size < 1:
        raise ValueError("efficiency_batch_size must be >= 1")

    total_eojeols = 0
    total_tokens = 0
    unk_count = 0
    evaluated_lines = 0
    token_counts: Counter[str] = Counter()
    line_buffer: list[str] = []

    def flush_buffers() -> None:
        nonlocal total_tokens
        nonlocal unk_count

        if line_buffer:
            for tokens in _encoded_content_token_batches(tokenizer, line_buffer):
                total_tokens += len(tokens)
                unk_count += tokens.count("[UNK]")
                token_counts.update(tokens)
            line_buffer.clear()

    with Path(corpus_path).open("r", encoding="utf-8") as source:
        lines = islice(source, sample_size) if sample_size is not None else source
        for line in lines:
            text = line.strip()
            if not text:
                continue
            evaluated_lines += 1
            eojeols = text.split()
            if strategy:
                transformed = strategy.transform(text)
                transformed_text = transformed.transformed_text
            else:
                transformed_text = text
            total_eojeols += len(eojeols)
            line_buffer.append(transformed_text)
            if len(line_buffer) >= efficiency_batch_size:
                flush_buffers()

        flush_buffers()

    return {
        "total_eojeols": float(total_eojeols),
        "total_tokens": float(total_tokens),
        "evaluated_lines": float(evaluated_lines),
        "fertility": total_tokens / total_eojeols if total_eojeols else 0.0,
        "unk_count": float(unk_count),
        "unk_token_rate": unk_count / total_tokens if total_tokens else 0.0,
        "token_entropy": float(_token_entropy(token_counts)),
        "unique_tokens_seen": float(len(token_counts)),
    }


def evaluate_tokenizer(
    tokenizer_path: str | Path,
    corpus_path: str | Path,
    sample_size: int | None = None,
    efficiency_batch_size: int = DEFAULT_EFFICIENCY_BATCH_SIZE,
    strategy_name: str | None = None,
    experiments_config: str | Path = "configs/experiments.yaml",
) -> dict[str, Any]:
    tokenizer = load_tokenizer(tokenizer_path)
    strategy = build_runtime_strategy(
        tokenizer_path=tokenizer_path,
        strategy_name=strategy_name,
        experiments_config=experiments_config,
    )
    return compute_token_efficiency(
        tokenizer,
        corpus_path,
        sample_size,
        strategy,
        efficiency_batch_size=efficiency_batch_size,
    )


def run_intrinsic_grid(
    grid: pd.DataFrame,
    tokenizer_dir: str | Path,
    corpus_path: str | Path,
    out_path: str | Path,
    sample_size: int | None = None,
    experiments_config: str | Path = "configs/experiments.yaml",
    efficiency_batch_size: int | None = None,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if efficiency_batch_size is None:
        efficiency_batch_size = _efficiency_batch_size(experiments_config)
    tokenizer_dir = Path(tokenizer_dir)
    for row in tqdm(
        grid.to_dict("records"),
        desc="intrinsic-grid",
        unit="tokenizers",
        dynamic_ncols=True,
        position=0,
    ):
        tokenizer_path = tokenizer_dir / row["name"]
        if not (tokenizer_path / "tokenizer.json").exists():
            tqdm.write(f"missing tokenizer: {row['name']}")
            continue
        identity = {"name": row["name"]}
        if "vocab_size" in row:
            identity["vocab_size"] = row["vocab_size"]
        rows.append(
            {
                **identity,
                "corpus_path": str(corpus_path),
                "sample_size": sample_size,
                **evaluate_tokenizer(
                    tokenizer_path,
                    corpus_path,
                    sample_size=sample_size,
                    efficiency_batch_size=efficiency_batch_size,
                    strategy_name=row["name"].split("-", 1)[0],
                    experiments_config=experiments_config,
                ),
            }
        )
    result = pd.DataFrame(rows)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)
    return result
