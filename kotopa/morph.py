from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class MorphToken:
    surface: str
    pos: str | None = None
    start: int | None = None
    end: int | None = None


class MorphAnalyzer(Protocol):
    def analyze(self, text: str) -> list[MorphToken]: ...


class MecabAnalyzer:
    """MeCab-ko adapter for paper-style morphology-aware tokenizer experiments."""

    def __init__(self) -> None:
        tagger = None
        errors: list[Exception] = []
        try:
            from mecab import MeCab

            tagger = MeCab()
        except ImportError as exc:
            errors.append(exc)
        if tagger is None:
            try:
                from konlpy.tag import Mecab

                tagger = Mecab()
            except ImportError as exc:
                errors.append(exc)
        if tagger is None:
            raise ImportError(
                "Install a real MeCab-ko binding before running morphology-aware "
                "experiments: `pip install python-mecab-ko` or install KoNLPy "
                "with a working MeCab-ko dictionary."
            ) from (errors[-1] if errors else None)
        self.tagger = tagger

    def analyze(self, text: str) -> list[MorphToken]:
        morphs = self.tagger.pos(text)
        return [MorphToken(surface=surface, pos=pos) for surface, pos in morphs]


def build_analyzer(name: str = "mecab") -> MorphAnalyzer:
    name = name.lower()
    if name in {"mecab", "mecab-ko"}:
        return MecabAnalyzer()
    raise ValueError(f"Unknown morph analyzer: {name}. The main experiment uses mecab only.")


def explicit_surface_span(morph: MorphToken) -> tuple[int, int] | None:
    if morph.start is None and morph.end is None:
        return None
    if morph.start is None or morph.end is None:
        raise ValueError("MorphToken surface spans require both start and end")
    return morph.start, morph.end
