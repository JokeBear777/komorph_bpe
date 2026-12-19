from __future__ import annotations

from pathlib import Path

from kotopa.sanitation import sanitize_text, settings_from_config
from kotopa.tokenization.strategies import TokenizerStrategy, build_strategy
from kotopa.io import load_yaml


def strategy_name_from_tokenizer_path(tokenizer_path: str | Path) -> str | None:
    path = Path(tokenizer_path)
    if path.is_file():
        path = path.parent
    strategy_file = path / "strategy.txt"
    if strategy_file.exists():
        return strategy_file.read_text(encoding="utf-8").strip()
    return None


def build_runtime_strategy(
    tokenizer_path: str | Path | None = None,
    strategy_name: str | None = None,
    experiments_config: str | Path = "configs/experiments.yaml",
    morph_analyzer: str | None = None,
) -> TokenizerStrategy | None:
    name = strategy_name or (
        strategy_name_from_tokenizer_path(tokenizer_path) if tokenizer_path else None
    )
    if not name:
        return None
    cfg = load_yaml(experiments_config)
    return build_strategy(
        name,
        morph_analyzer=morph_analyzer or cfg.get("morph", {}).get("analyzer", "mecab"),
        settings=settings_from_config(cfg),
        config=cfg,
    )


def transform_text(text: str, strategy: TokenizerStrategy | None) -> str:
    text = sanitize_text(text).text
    if strategy is None:
        return text
    return strategy.transform_line(text)


def transform_texts(texts: list[str], strategy: TokenizerStrategy | None) -> list[str]:
    return [transform_text(text, strategy) for text in texts]
