from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import json
import os
from pathlib import Path
from typing import Any, ClassVar, Iterable, Iterator, Literal

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.normalizers import (
    Lowercase,
    NFC,
    NFD,
    NFKC,
    NFKD,
    Sequence as NormalizerSequence,
    StripAccents,
)
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from tokenizers.trainers import BpeTrainer
from tqdm import tqdm

from kotopa.morph import MorphAnalyzer, MorphToken, build_analyzer, explicit_surface_span
from kotopa.sanitation import TokenizationSettings, normalize_text
from kotopa.io import ensure_dir


WORD_START_MARKER = "▁"


class BoundaryCategory(str, Enum):
    J = "J"
    E = "E"
    JE = "JE"
    X = "X"
    OTHER = "OTHER"


class BoundaryFailure(str, Enum):
    EMPTY_ANALYSIS = "EMPTY_ANALYSIS"
    SURFACE_MISMATCH = "SURFACE_MISMATCH"
    AMBIGUOUS_OFFSET = "AMBIGUOUS_OFFSET"
    INVALID_OFFSET = "INVALID_OFFSET"
    COMPOUND_NO_SURFACE_SPAN = "COMPOUND_NO_SURFACE_SPAN"


AFFIX_POS_TAGS = frozenset({"XPN", "XSN", "XSV", "XSA", "XSM"})


class BoundaryPolicyError(ValueError):
    def __init__(self, failure: BoundaryFailure, eojeol: str):
        self.failure = failure
        self.eojeol = eojeol
        super().__init__(f"{failure.value}: {eojeol!r}")


@dataclass(frozen=True)
class CategorizedBoundary:
    offset: int
    category: BoundaryCategory
    left_pos: str | None
    right_pos: str | None


@dataclass(frozen=True)
class BoundaryApplication:
    original_eojeol: str
    normalized_eojeol: str
    segments: tuple[str, ...]
    boundary_positions: tuple[int, ...]
    segment_spans: tuple[tuple[int, int], ...]
    categorized_candidate_boundaries: tuple[CategorizedBoundary, ...]
    protected_offsets: tuple[int, ...]
    failure: BoundaryFailure | None


@dataclass(frozen=True)
class TransformResult:
    transformed_text: str
    applications: tuple[BoundaryApplication, ...]
    aggregate_counts: dict[str, int]
    failures: tuple[BoundaryApplication, ...]


def _pos_parts(pos: str | None) -> frozenset[str]:
    if not pos:
        return frozenset()
    return frozenset(part.strip().upper() for part in pos.replace(",", "+").split("+") if part)


def _pos_groups(pos: str | None) -> frozenset[BoundaryCategory]:
    groups: set[BoundaryCategory] = set()
    for part in _pos_parts(pos):
        if part.startswith("J"):
            groups.add(BoundaryCategory.J)
        elif part.startswith("E"):
            groups.add(BoundaryCategory.E)
        elif part in AFFIX_POS_TAGS:
            groups.add(BoundaryCategory.X)
    return frozenset(groups)


@dataclass(frozen=True)
class BoundaryPolicy:
    policy_id: str
    protected_categories: frozenset[BoundaryCategory]
    failure_action: Literal["keep_whole", "raise"] = "keep_whole"

    precedence: ClassVar[tuple[BoundaryCategory, ...]] = (
        BoundaryCategory.JE,
        BoundaryCategory.X,
        BoundaryCategory.OTHER,
    )

    def __post_init__(self) -> None:
        if self.failure_action not in {"keep_whole", "raise"}:
            raise ValueError(f"Unsupported failure_action: {self.failure_action}")

    @classmethod
    def from_config(
        cls,
        config: dict[str, Any] | str,
        policy_name: str | None = None,
        *,
        strict: bool = False,
    ) -> "BoundaryPolicy":
        if isinstance(config, str):
            return _canonical_policy(config.lower(), "raise" if strict else None)
        if "policy_id" in config and "protected_categories" in config:
            action = "raise" if strict else str(config.get("failure_action", "keep_whole"))
            categories = frozenset(
                BoundaryCategory(str(value)) for value in config["protected_categories"]
            )
            return _cached_policy(str(config["policy_id"]), categories, action)
        policies = config.get("boundary_policies", config)
        if policy_name is None:
            policy_name = str(config.get("policy_name") or config.get("policy") or "")
        if not policy_name:
            raise ValueError("policy_name is required when loading BoundaryPolicy from config")
        policy_cfg = policies[policy_name]
        action = "raise" if strict else str(policy_cfg.get("failure_action", "keep_whole"))
        categories = frozenset(
            BoundaryCategory(str(value)) for value in policy_cfg["protected_categories"]
        )
        return _cached_policy(str(policy_cfg["policy_id"]), categories, action)

    def classify(self, left_pos: str | None, right_pos: str | None) -> BoundaryCategory:
        groups = _pos_groups(left_pos) | _pos_groups(right_pos)
        if BoundaryCategory.J in groups and BoundaryCategory.E in groups:
            return BoundaryCategory.JE
        if BoundaryCategory.J in groups:
            return BoundaryCategory.J
        if BoundaryCategory.E in groups:
            return BoundaryCategory.E
        if BoundaryCategory.X in groups:
            return BoundaryCategory.X
        return BoundaryCategory.OTHER

    def _is_protected(self, category: BoundaryCategory) -> bool:
        if category is BoundaryCategory.JE:
            return bool(
                {BoundaryCategory.J, BoundaryCategory.E, BoundaryCategory.JE}
                & self.protected_categories
            )
        if category in {BoundaryCategory.J, BoundaryCategory.E}:
            return (
                category in self.protected_categories
                or BoundaryCategory.JE in self.protected_categories
            )
        return category in self.protected_categories

    def _failure(
        self,
        eojeol: str,
        failure: BoundaryFailure,
        candidates: tuple[CategorizedBoundary, ...] = (),
    ) -> BoundaryApplication:
        if self.failure_action == "raise":
            raise BoundaryPolicyError(failure, eojeol)
        length = len(eojeol)
        return BoundaryApplication(
            original_eojeol=eojeol,
            normalized_eojeol=eojeol,
            segments=(eojeol,) if eojeol else (),
            boundary_positions=(),
            segment_spans=((0, length),) if eojeol else (),
            categorized_candidate_boundaries=candidates,
            protected_offsets=(),
            failure=failure,
        )

    def segment_eojeol(
        self,
        normalized_eojeol: str,
        morphs: list[MorphToken] | tuple[MorphToken, ...],
    ) -> BoundaryApplication:
        if not morphs:
            return self._failure(normalized_eojeol, BoundaryFailure.EMPTY_ANALYSIS)
        if (
            BoundaryCategory.OTHER in self.protected_categories
            and len(morphs) == 1
            and bool(morphs[0].pos and "+" in morphs[0].pos)
            and explicit_surface_span(morphs[0]) is None
        ):
            return self._failure(normalized_eojeol, BoundaryFailure.COMPOUND_NO_SURFACE_SPAN)

        spans: list[tuple[int, int]] = []
        cursor = 0
        for morph in morphs:
            surface = morph.surface
            if not isinstance(surface, str) or not surface:
                return self._failure(normalized_eojeol, BoundaryFailure.INVALID_OFFSET)
            try:
                explicit = explicit_surface_span(morph)
            except ValueError:
                return self._failure(normalized_eojeol, BoundaryFailure.INVALID_OFFSET)
            if explicit is not None:
                start, end = explicit
                if start != cursor or end <= start or end > len(normalized_eojeol):
                    return self._failure(normalized_eojeol, BoundaryFailure.INVALID_OFFSET)
                if normalized_eojeol[start:end] != surface:
                    return self._failure(normalized_eojeol, BoundaryFailure.SURFACE_MISMATCH)
            else:
                if normalized_eojeol.startswith(surface, cursor):
                    start, end = cursor, cursor + len(surface)
                else:
                    occurrences = [
                        index
                        for index in range(cursor, len(normalized_eojeol))
                        if normalized_eojeol.startswith(surface, index)
                    ]
                    failure = (
                        BoundaryFailure.AMBIGUOUS_OFFSET
                        if len(occurrences) > 1
                        else BoundaryFailure.SURFACE_MISMATCH
                    )
                    return self._failure(normalized_eojeol, failure)
            spans.append((start, end))
            cursor = end
        if cursor != len(normalized_eojeol):
            return self._failure(normalized_eojeol, BoundaryFailure.SURFACE_MISMATCH)

        candidates: list[CategorizedBoundary] = []
        protected_offsets: list[int] = []
        for index in range(1, len(morphs)):
            offset = spans[index][0]
            category = self.classify(morphs[index - 1].pos, morphs[index].pos)
            candidates.append(
                CategorizedBoundary(
                    offset=offset,
                    category=category,
                    left_pos=morphs[index - 1].pos,
                    right_pos=morphs[index].pos,
                )
            )
            if self._is_protected(category):
                protected_offsets.append(offset)

        boundary_positions = tuple(sorted(set(protected_offsets)))
        endpoints = (0, *boundary_positions, len(normalized_eojeol))
        segment_spans = tuple(zip(endpoints, endpoints[1:]))
        segments = tuple(normalized_eojeol[start:end] for start, end in segment_spans)
        return BoundaryApplication(
            original_eojeol=normalized_eojeol,
            normalized_eojeol=normalized_eojeol,
            segments=segments,
            boundary_positions=boundary_positions,
            segment_spans=segment_spans,
            categorized_candidate_boundaries=tuple(candidates),
            protected_offsets=boundary_positions,
            failure=None,
        )

    def transform_text(self, normalized_text: str, analyzer: MorphAnalyzer) -> TransformResult:
        applications = tuple(
            self.segment_eojeol(eojeol, analyzer.analyze(eojeol))
            for eojeol in normalized_text.split()
        )
        counts = Counter(
            boundary.category.value
            for application in applications
            for boundary in application.categorized_candidate_boundaries
        )
        counts["protected"] = sum(len(item.protected_offsets) for item in applications)
        counts["failures"] = sum(item.failure is not None for item in applications)
        failures = tuple(item for item in applications if item.failure is not None)
        return TransformResult(
            transformed_text=" ".join(
                (WORD_START_MARKER + segment if index == 0 else segment)
                for application in applications
                for index, segment in enumerate(application.segments)
            ),
            applications=applications,
            aggregate_counts=dict(counts),
            failures=failures,
        )

    def as_metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            "policy_id": self.policy_id,
            "protected_categories": sorted(
                category.value for category in self.protected_categories
            ),
            "failure_action": self.failure_action,
            "precedence": [category.value for category in self.precedence],
            "emits_markers": False,
            "word_start_marker": WORD_START_MARKER,
        }
        if (
            BoundaryCategory.X in self.protected_categories
            and BoundaryCategory.OTHER not in self.protected_categories
        ):
            metadata["affix_pos_tags"] = sorted(AFFIX_POS_TAGS)
        return metadata


@lru_cache(maxsize=None)
def _cached_policy(
    policy_id: str,
    protected_categories: frozenset[BoundaryCategory],
    failure_action: str,
) -> BoundaryPolicy:
    return BoundaryPolicy(
        policy_id=policy_id,
        protected_categories=protected_categories,
        failure_action=failure_action,  # type: ignore[arg-type]
    )


@lru_cache(maxsize=None)
def _canonical_policy(name: str, action_override: str | None = None) -> BoundaryPolicy:
    definitions = {
        "b0": ("B0", frozenset()),
        "b1": ("B1", frozenset({BoundaryCategory.JE})),
        "b2": (
            "B2",
            frozenset({BoundaryCategory.JE, BoundaryCategory.X}),
        ),
        "b3": (
            "B3",
            frozenset(
                {
                    BoundaryCategory.JE,
                    BoundaryCategory.X,
                    BoundaryCategory.OTHER,
                }
            ),
        ),
    }
    try:
        policy_id, categories = definitions[name]
    except KeyError as exc:
        available = sorted(definitions)
        raise KeyError(f"Unknown boundary policy: {name}. Available: {available}") from exc
    return _cached_policy(policy_id, categories, action_override or "keep_whole")


def _normalizer(settings: TokenizationSettings) -> NormalizerSequence | None:
    unicode_normalizers = {"nfc": NFC, "nfd": NFD, "nfkc": NFKC, "nfkd": NFKD}
    parts = []
    name = (settings.unicode_normalizer or "").lower()
    if name:
        if name not in unicode_normalizers:
            raise ValueError(f"Unsupported unicode_normalizer: {settings.unicode_normalizer}")
        parts.append(unicode_normalizers[name]())
    if settings.lowercase:
        parts.append(Lowercase())
    if settings.strip_accents:
        parts.append(StripAccents())
    return NormalizerSequence(parts) if parts else None


def _base_tokenizer(settings: TokenizationSettings) -> Tokenizer:
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.normalizer = _normalizer(settings)
    tokenizer.pre_tokenizer = WhitespaceSplit()
    return tokenizer


def _trainer(vocab_size: int, special_tokens: list[str]) -> BpeTrainer:
    return BpeTrainer(vocab_size=vocab_size, special_tokens=special_tokens, show_progress=False)


def _finalize_bert_template(tokenizer: Tokenizer) -> None:
    cls_id = tokenizer.token_to_id("[CLS]")
    sep_id = tokenizer.token_to_id("[SEP]")
    if cls_id is not None and sep_id is not None:
        tokenizer.post_processor = TemplateProcessing(
            single="[CLS] $A [SEP]",
            pair="[CLS] $A [SEP] $B [SEP]",
            special_tokens=[("[CLS]", cls_id), ("[SEP]", sep_id)],
        )


def _write_strategy_meta(output_dir: Path, strategy_name: str, metadata: dict[str, object]) -> None:
    (output_dir / "strategy.txt").write_text(strategy_name, encoding="utf-8")
    lines = [f"{key}: {value}" for key, value in sorted(metadata.items())]
    (output_dir / "strategy_meta.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


class TokenizerStrategy:
    reference = "Canonical non-emitting boundary policy"

    def __init__(
        self,
        policy: BoundaryPolicy,
        policy_name: str,
        morph_analyzer: str = "mecab",
        settings: TokenizationSettings | None = None,
    ) -> None:
        self.policy = policy
        self.name = policy_name
        self.morph_analyzer_name = morph_analyzer
        self.settings = settings or TokenizationSettings()
        self._analyzer: MorphAnalyzer | None = None

    @property
    def analyzer(self) -> MorphAnalyzer:
        if self._analyzer is None:
            self._analyzer = build_analyzer(self.morph_analyzer_name)
        return self._analyzer

    def transform(self, text: str) -> TransformResult:
        normalized = normalize_text(text, self.settings)
        if not self.policy.protected_categories:
            applications = tuple(
                BoundaryApplication(
                    original_eojeol=eojeol,
                    normalized_eojeol=eojeol,
                    segments=(eojeol,),
                    boundary_positions=(),
                    segment_spans=((0, len(eojeol)),),
                    categorized_candidate_boundaries=(),
                    protected_offsets=(),
                    failure=None,
                )
                for eojeol in normalized.split()
            )
            return TransformResult(
                transformed_text=" ".join(
                    WORD_START_MARKER + item.normalized_eojeol for item in applications
                ),
                applications=applications,
                aggregate_counts={"protected": 0, "failures": 0},
                failures=(),
            )
        return self.policy.transform_text(normalized, self.analyzer)

    def transform_line(self, text: str) -> str:
        normalized = normalize_text(text, self.settings)
        if not self.policy.protected_categories:
            return " ".join(
                WORD_START_MARKER + eojeol for eojeol in normalized.split()
            )
        analyzer = self.analyzer
        applications = (
            self.policy.segment_eojeol(eojeol, analyzer.analyze(eojeol))
            for eojeol in normalized.split()
        )
        return " ".join(
            WORD_START_MARKER + segment if index == 0 else segment
            for application in applications
            for index, segment in enumerate(application.segments)
        )

    def strategy_metadata(self) -> dict[str, object]:
        return {
            "backend": "hf_tokenizers_bpe",
            "morph_analyzer": self.morph_analyzer_name,
            "reference": self.reference,
            **self.settings.as_metadata(),
            **self.policy.as_metadata(),
        }

    def prepare_training_corpus(
        self,
        corpus_path: str | Path,
        cache_dir: str | Path,
        overwrite: bool = False,
        num_proc: int = 1,
        chunk_lines: int = 256,
        progress_interval_seconds: float = 30.0,
        collect_stats: bool = True,
    ) -> tuple[Path, str]:
        corpus_path = Path(corpus_path)
        cache_dir = ensure_dir(cache_dir)
        prepared_path = cache_dir / f"{self.name}.txt"
        stats_path = prepared_path.with_suffix(".boundary_stats.json")
        if prepared_path.exists() and stats_path.exists() and not overwrite:
            return prepared_path, "cached"
        if num_proc < 1:
            raise ValueError("num_proc must be at least 1")
        if chunk_lines < 1:
            raise ValueError("chunk_lines must be at least 1")

        aggregate_counts: Counter[str] = Counter({"protected": 0, "failures": 0})
        failure_counts: Counter[str] = Counter()
        line_count = 0
        eojeol_count = 0
        partial_path = prepared_path.with_suffix(".partial")
        progress = tqdm(
            total=corpus_path.stat().st_size,
            desc=f"pretokenize:{self.name}",
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            mininterval=max(progress_interval_seconds, 0.1),
            dynamic_ncols=True,
        )
        try:
            with corpus_path.open(
                "r", encoding="utf-8", newline=""
            ) as source, partial_path.open("w", encoding="utf-8") as output:
                chunks = _iter_line_chunks(source, chunk_lines)
                results = (
                    (_transform_b0_chunk(chunk, self.settings) for chunk in chunks)
                    if not self.policy.protected_categories
                    else (
                        (
                            _transform_strategy_chunk(self, chunk)
                            if collect_stats
                            else _transform_line_chunk(self, chunk)
                        )
                        for chunk in chunks
                    )
                    if num_proc == 1
                    else _ordered_parallel_transform(
                        chunks,
                        strategy_name=self.name,
                        morph_analyzer_name=self.morph_analyzer_name,
                        settings=self.settings,
                        policy=self.policy,
                        num_proc=num_proc,
                        collect_stats=collect_stats,
                    )
                )
                for (
                    transformed_text,
                    input_bytes,
                    chunk_line_count,
                    chunk_eojeol_count,
                    chunk_aggregate_counts,
                    chunk_failure_counts,
                ) in results:
                    output.write(transformed_text)
                    progress.update(input_bytes)
                    line_count += chunk_line_count
                    eojeol_count += chunk_eojeol_count
                    aggregate_counts.update(chunk_aggregate_counts)
                    failure_counts.update(chunk_failure_counts)
            os.replace(partial_path, prepared_path)
        finally:
            progress.close()
        stats_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "strategy": self.name,
                    "policy_id": self.policy.policy_id,
                    "collect_stats": collect_stats,
                    "line_count": line_count,
                    "eojeol_count": eojeol_count,
                    "aggregate_counts": dict(sorted(aggregate_counts.items())),
                    "failure_counts": dict(sorted(failure_counts.items())),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return prepared_path, "built"

    def train_prepared(
        self,
        prepared_corpus_path: str | Path,
        output_dir: str | Path,
        vocab_size: int,
        special_tokens: list[str],
        extra_meta: dict[str, object] | None = None,
    ) -> Path:
        output_dir = ensure_dir(output_dir)
        tokenizer = _base_tokenizer(self.settings)
        tokenizer.train([str(prepared_corpus_path)], trainer=_trainer(vocab_size, special_tokens))
        _finalize_bert_template(tokenizer)
        tokenizer.save(str(output_dir / "tokenizer.json"))
        metadata = self.strategy_metadata()
        if extra_meta:
            metadata.update(extra_meta)
        _write_strategy_meta(output_dir, self.name, metadata)
        return output_dir


_PRETOKENIZE_WORKER_STRATEGY: TokenizerStrategy | None = None
_ChunkResult = tuple[str, int, int, int, dict[str, int], dict[str, int]]


def _iter_line_chunks(source: Iterable[str], chunk_lines: int) -> Iterator[list[str]]:
    chunk: list[str] = []
    for line in source:
        chunk.append(line)
        if len(chunk) == chunk_lines:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def _transform_b0_chunk(
    lines: list[str],
    settings: TokenizationSettings,
) -> _ChunkResult:
    output: list[str] = []
    input_bytes = 0
    line_count = 0
    eojeol_count = 0

    for raw_line in lines:
        input_bytes += len(raw_line.encode("utf-8"))
        line = raw_line.strip()
        if not line:
            continue
        normalized = normalize_text(line, settings)
        eojeols = normalized.split()
        output.append(
            " ".join(WORD_START_MARKER + eojeol for eojeol in eojeols) + "\n"
        )
        line_count += 1
        eojeol_count += len(eojeols)

    return (
        "".join(output),
        input_bytes,
        line_count,
        eojeol_count,
        {"protected": 0, "failures": 0},
        {},
    )


def _transform_strategy_chunk(
    strategy: TokenizerStrategy,
    lines: list[str],
) -> _ChunkResult:
    output: list[str] = []
    aggregate_counts: Counter[str] = Counter()
    failure_counts: Counter[str] = Counter()
    input_bytes = 0
    line_count = 0
    eojeol_count = 0

    for raw_line in lines:
        input_bytes += len(raw_line.encode("utf-8"))
        line = raw_line.strip()
        if not line:
            continue
        result = strategy.transform(line)
        output.append(result.transformed_text + "\n")
        line_count += 1
        eojeol_count += len(result.applications)
        aggregate_counts.update(result.aggregate_counts)
        failure_counts.update(
            application.failure.value
            for application in result.failures
            if application.failure is not None
        )

    return (
        "".join(output),
        input_bytes,
        line_count,
        eojeol_count,
        dict(aggregate_counts),
        dict(failure_counts),
    )


def _transform_line_chunk(
    strategy: TokenizerStrategy,
    lines: list[str],
) -> _ChunkResult:
    output: list[str] = []
    input_bytes = 0
    line_count = 0
    eojeol_count = 0

    for raw_line in lines:
        input_bytes += len(raw_line.encode("utf-8"))
        line = raw_line.strip()
        if not line:
            continue
        output.append(strategy.transform_line(line) + "\n")
        line_count += 1
        eojeol_count += len(line.split())

    return (
        "".join(output),
        input_bytes,
        line_count,
        eojeol_count,
        {},
        {},
    )


def _init_pretokenize_worker(
    strategy_name: str,
    morph_analyzer_name: str,
    settings: TokenizationSettings,
    policy: BoundaryPolicy,
) -> None:
    global _PRETOKENIZE_WORKER_STRATEGY
    _PRETOKENIZE_WORKER_STRATEGY = TokenizerStrategy(
        policy=policy,
        policy_name=strategy_name,
        morph_analyzer=morph_analyzer_name,
        settings=settings,
    )


def _transform_worker_chunk(lines: list[str], collect_stats: bool) -> _ChunkResult:
    if _PRETOKENIZE_WORKER_STRATEGY is None:
        raise RuntimeError("Pretokenize worker was not initialized")
    transform_chunk = (
        _transform_strategy_chunk if collect_stats else _transform_line_chunk
    )
    return transform_chunk(_PRETOKENIZE_WORKER_STRATEGY, lines)


def _ordered_parallel_transform(
    chunks: Iterable[list[str]],
    *,
    strategy_name: str,
    morph_analyzer_name: str,
    settings: TokenizationSettings,
    policy: BoundaryPolicy,
    num_proc: int,
    collect_stats: bool,
) -> Iterator[_ChunkResult]:
    executor = ProcessPoolExecutor(
        max_workers=num_proc,
        initializer=_init_pretokenize_worker,
        initargs=(strategy_name, morph_analyzer_name, settings, policy),
    )
    pending = deque()
    try:
        for chunk in chunks:
            pending.append(
                executor.submit(_transform_worker_chunk, chunk, collect_stats)
            )
            if len(pending) >= num_proc * 2:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
    finally:
        executor.shutdown(wait=True, cancel_futures=True)


REGISTRY = frozenset({"b0", "b1", "b2", "b3"})


def build_strategy(
    name: str,
    morph_analyzer: str = "mecab",
    settings: TokenizationSettings | None = None,
    config: dict[str, Any] | None = None,
    *,
    strict: bool = False,
) -> TokenizerStrategy:
    normalized_name = name.lower()
    if normalized_name not in REGISTRY:
        raise KeyError(f"Unknown tokenizer strategy: {name}. Available: {sorted(REGISTRY)}")
    policy = (
        BoundaryPolicy.from_config(config, normalized_name, strict=strict)
        if config is not None
        else BoundaryPolicy.from_config(normalized_name, strict=strict)
    )
    return TokenizerStrategy(
        policy=policy,
        policy_name=normalized_name,
        morph_analyzer=morph_analyzer,
        settings=settings,
    )
