"""Measure the two vocabulary hypotheses and strict tokenizer OOV.

The output is intentionally small and directly tied to the paper analysis:

* exact MeCab POS counts/types on each source corpus;
* the 64K-minus-32K (and, when vocabularies are not nested, 32K-minus-64K)
  vocabulary sets, with source-corpus occurrence counts and observed POS tags;
* strict tokenizer OOV, i.e. occurrences of [UNK].

No NNP, OTHER, whole-morpheme, or other derived proxy is emitted.  MeCab POS
strings are retained exactly (for example NNG, NNP, JKO and EC), so the
stage-level JE/X/OTHER grouping can be made later without discarding
information.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from tokenizers import Tokenizer


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kotopa.io import load_yaml  # noqa: E402
from kotopa.morph import MorphToken, explicit_surface_span, build_analyzer  # noqa: E402
from kotopa.sanitation import normalize_text, settings_from_config  # noqa: E402
from kotopa.tokenization.strategies import WORD_START_MARKER, build_strategy  # noqa: E402


POLICIES = ("b1", "b2", "b3")
VOCABS = ("32k", "64k")
SPECIAL_TOKENS = frozenset({"[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"})


@dataclass(frozen=True)
class SourceRecord:
    texts: tuple[str, ...]


@dataclass(frozen=True)
class PreparedText:
    transformed: str
    char_morph_ids: tuple[tuple[int, ...], ...]
    morph_pos: tuple[str, ...]
    morph_count: int
    word_count: int
    alignment_failures: int


@dataclass
class TokenStat:
    token_id: int
    token: str
    occurrences: int = 0
    pos_morph_occurrences: Counter[str] = field(default_factory=Counter)


@dataclass
class SettingStats:
    policy: str
    vocab: str
    token_stats: dict[int, TokenStat]
    token_id_by_string: dict[str, int]
    special_ids: set[int]
    unk_token_id: int | None
    examples: int = 0
    text_units: int = 0
    word_count: int = 0
    emitted_tokens: int = 0
    unk_tokens: int = 0
    unk_words: int = 0
    unk_text_units: int = 0
    unmapped_tokens: int = 0
    aligned_tokens: int = 0
    alignment_failures: int = 0

    @classmethod
    def from_tokenizer(
        cls,
        policy: str,
        vocab: str,
        tokenizer: Tokenizer,
        special_ids: set[int] | None = None,
    ) -> "SettingStats":
        raw_vocab = tokenizer.get_vocab()
        resolved_special_ids = set(special_ids or ())
        if not resolved_special_ids:
            resolved_special_ids = {
                token_id
                for token, token_id in raw_vocab.items()
                if token in SPECIAL_TOKENS
            }
        token_stats = {
            token_id: TokenStat(token_id=token_id, token=token)
            for token, token_id in raw_vocab.items()
            if token_id not in resolved_special_ids
        }
        return cls(
            policy=policy,
            vocab=vocab,
            token_stats=token_stats,
            token_id_by_string=dict(raw_vocab),
            special_ids=resolved_special_ids,
            unk_token_id=raw_vocab.get("[UNK]"),
        )

    def observe(self, tokenizer: Tokenizer, prepared: PreparedText) -> None:
        self.text_units += 1
        self.word_count += prepared.word_count
        self.alignment_failures += prepared.alignment_failures
        word_spans = tuple(
            match.span() for match in re.finditer(r"\S+", prepared.transformed)
        )
        unknown_word_ids: set[int] = set()
        unknown_in_text = False

        encoding = tokenizer.encode(prepared.transformed, add_special_tokens=False)
        for token_id, token, offset in zip(
            encoding.ids,
            encoding.tokens,
            encoding.offsets,
        ):
            is_unknown = (
                token == "[UNK]"
                or (self.unk_token_id is not None and token_id == self.unk_token_id)
            )
            if is_unknown:
                self.unk_tokens += 1
                self.emitted_tokens += 1
                unknown_in_text = True
                unknown_word_ids.update(_word_ids_for_offset(offset, word_spans))
                continue
            if token_id in self.special_ids or token in SPECIAL_TOKENS:
                continue

            stat = self.token_stats.get(token_id)
            if stat is None:
                self.unmapped_tokens += 1
                continue
            stat.occurrences += 1
            self.emitted_tokens += 1
            start, end = offset
            start = max(0, min(start, len(prepared.char_morph_ids)))
            end = max(start, min(end, len(prepared.char_morph_ids)))
            morph_ids = {
                morph_id
                for position in range(start, end)
                for morph_id in prepared.char_morph_ids[position]
                if 0 <= morph_id < len(prepared.morph_pos)
            }
            if not morph_ids:
                self.unmapped_tokens += 1
                continue

            self.aligned_tokens += 1
            for morph_id in morph_ids:
                stat.pos_morph_occurrences[prepared.morph_pos[morph_id]] += 1

        self.unk_words += len(unknown_word_ids)
        self.unk_text_units += int(unknown_in_text)


@dataclass
class MorphFrequencyStats:
    """Exact MeCab POS frequency and type counts for one source scope."""

    pos_occurrences: Counter[str] = field(default_factory=Counter)
    pos_types: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))

    def observe(self, morphs: Sequence[MorphToken]) -> None:
        for morph in morphs:
            pos = mecab_pos(morph.pos)
            surface = str(morph.surface)
            self.pos_occurrences[pos] += 1
            self.pos_types[pos].add(surface)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure exact MeCab POS frequencies, vocabulary deltas, and [UNK] OOV.",
    )
    parser.add_argument(
        "--tokenizer-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts" / "tokenizers",
    )
    parser.add_argument(
        "--reference-corpus",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "valid.min_sanitized.txt",
    )
    parser.add_argument(
        "--downstream-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "downstream.yaml",
    )
    parser.add_argument(
        "--experiments-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiments.yaml",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=Path(os.environ.get("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))),
    )
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results")
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--max-reference-lines", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--progress-every", type=int, default=1000)
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--skip-downstream", action="store_true")
    # Kept as a compatibility no-op: token delta rows are always written.
    parser.add_argument("--write-token-details", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def tokenizer_path(root: Path, policy: str, vocab: str) -> Path:
    candidates = (
        root / f"{policy}-{vocab}" / "tokenizer.json",
        root / policy / f"{policy}-{vocab}" / "tokenizer.json",
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(
        f"Tokenizer not found for {policy}-{vocab}; checked: "
        + ", ".join(str(path) for path in candidates)
    )


def tokenizer_special_ids(path: Path, tokenizer: Tokenizer) -> set[int]:
    special_tokens = set(SPECIAL_TOKENS)
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        payload = {}
    for item in payload.get("added_tokens", []):
        if item.get("special"):
            special_tokens.add(str(item.get("content", "")))
    raw_vocab = tokenizer.get_vocab()
    return {token_id for token, token_id in raw_vocab.items() if token in special_tokens}


def mecab_pos(pos: str | None) -> str:
    value = str(pos or "").strip().upper()
    return value or "UNKNOWN"


def align_morph_spans(
    word: str,
    morphs: Sequence[MorphToken],
) -> tuple[tuple[int, int], ...] | None:
    spans: list[tuple[int, int]] = []
    cursor = 0
    for morph in morphs:
        surface = morph.surface
        if not isinstance(surface, str) or not surface:
            return None
        try:
            explicit = explicit_surface_span(morph)
        except ValueError:
            return None
        if explicit is not None:
            start, end = explicit
            if start != cursor or end <= start or end > len(word):
                return None
        else:
            if not word.startswith(surface, cursor):
                return None
            start, end = cursor, cursor + len(surface)
        if word[start:end] != surface:
            return None
        spans.append((start, end))
        cursor = end
    return tuple(spans) if cursor == len(word) else None


def prepare_text(
    text: str,
    strategy: Any,
    analyze_word,
) -> PreparedText:
    normalized = normalize_text(text, strategy.settings)
    if not normalized:
        return PreparedText("", (), (), 0, 0, 0)

    words = normalized.split()
    char_morph_ids: list[tuple[int, ...]] = []
    morph_pos: list[str] = []
    output_parts: list[str] = []
    alignment_failures = 0
    morph_offset = 0

    for word in words:
        analyzed_morphs = tuple(analyze_word(word))
        application = strategy.policy.segment_eojeol(word, analyzed_morphs)
        spans = align_morph_spans(word, analyzed_morphs)
        if spans is None:
            alignment_failures += 1
            spans = ()
            morphs: tuple[MorphToken, ...] = ()
        else:
            morphs = analyzed_morphs

        for morph in morphs:
            morph_pos.append(mecab_pos(morph.pos))

        local_morph_ids_by_char: list[tuple[int, ...]] = []
        for position in range(len(word)):
            local_morph_ids_by_char.append(
                tuple(
                    morph_offset + index
                    for index, (start, end) in enumerate(spans)
                    if start <= position < end
                )
            )

        for segment_index, (segment, (segment_start, _segment_end)) in enumerate(
            zip(application.segments, application.segment_spans)
        ):
            if output_parts:
                output_parts.append(" ")
                char_morph_ids.append(())
            if segment_index == 0:
                output_parts.append(WORD_START_MARKER)
                char_morph_ids.append(())
            for local_index, _character in enumerate(segment):
                output_parts.append(segment[local_index])
                original_position = segment_start + local_index
                if 0 <= original_position < len(local_morph_ids_by_char):
                    char_morph_ids.append(local_morph_ids_by_char[original_position])
                else:
                    char_morph_ids.append(())
        morph_offset += len(morphs)

    return PreparedText(
        transformed="".join(output_parts),
        char_morph_ids=tuple(char_morph_ids),
        morph_pos=tuple(morph_pos),
        morph_count=len(morph_pos),
        word_count=len(words),
        alignment_failures=alignment_failures,
    )


def _word_ids_for_offset(
    offset: tuple[int, int],
    word_spans: Sequence[tuple[int, int]],
) -> set[int]:
    if not word_spans:
        return set()
    start, end = offset
    overlap = {
        index
        for index, (word_start, word_end) in enumerate(word_spans)
        if end > word_start and start < word_end
    }
    if overlap:
        return overlap
    nearest = min(
        range(len(word_spans)),
        key=lambda index: abs(word_spans[index][0] - start),
    )
    return {nearest}


def task_texts(task: dict[str, Any], row: dict[str, Any]) -> tuple[str, ...]:
    kind = task["kind"]
    if kind == "classification":
        values = [str(row.get(task["text_col"]) or "")]
        pair_column = task.get("text_pair_col")
        if pair_column:
            values.append(str(row.get(pair_column) or ""))
        return tuple(values)
    if kind == "sts_regression":
        return (
            str(row.get(task["sentence1_col"]) or ""),
            str(row.get(task["sentence2_col"]) or ""),
        )
    if kind == "token_classification":
        token_values = row.get(task["tokens_col"], "")
        words = token_values if isinstance(token_values, list) else str(token_values).split()
        return (" ".join(map(str, words)),)
    raise ValueError(f"Unsupported downstream task kind: {kind}")


def iter_reference_records(
    path: Path,
    max_lines: int | None = None,
) -> Iterator[SourceRecord]:
    with path.open("r", encoding="utf-8") as source:
        for index, line in enumerate(source):
            if max_lines is not None and index >= max_lines:
                break
            text = line.rstrip("\r\n")
            if text.strip():
                yield SourceRecord((text,))


def iter_downstream_records(
    task: dict[str, Any],
    dataset,
    max_examples: int | None = None,
) -> Iterator[SourceRecord]:
    for index, row in enumerate(dataset):
        if max_examples is not None and index >= max_examples:
            break
        yield SourceRecord(task_texts(task, row))


def load_tokenizers(
    root: Path,
) -> tuple[dict[tuple[str, str], Tokenizer], dict[tuple[str, str], SettingStats]]:
    tokenizers: dict[tuple[str, str], Tokenizer] = {}
    stats: dict[tuple[str, str], SettingStats] = {}
    for policy in POLICIES:
        for vocab in VOCABS:
            path = tokenizer_path(root, policy, vocab)
            tokenizer = Tokenizer.from_file(str(path))
            tokenizers[(policy, vocab)] = tokenizer
            stats[(policy, vocab)] = SettingStats.from_tokenizer(
                policy,
                vocab,
                tokenizer,
                tokenizer_special_ids(path, tokenizer),
            )
    return tokenizers, stats


def process_records(
    records: Iterable[SourceRecord],
    strategies: dict[str, Any],
    tokenizers: dict[tuple[str, str], Tokenizer],
    stats: dict[tuple[str, str], SettingStats],
    *,
    morph_frequency: MorphFrequencyStats | None = None,
    progress_label: str,
    progress_every: int,
) -> tuple[dict[tuple[str, str], SettingStats], int]:
    analyze_cache: dict[str, tuple[MorphToken, ...]] = {}

    print(f"[{progress_label}] start", flush=True)

    def analyze_word(word: str) -> tuple[MorphToken, ...]:
        cached = analyze_cache.get(word)
        if cached is not None:
            return cached
        value = tuple(strategies["b1"].analyzer.analyze(word))
        if len(analyze_cache) < 200_000:
            analyze_cache[word] = value
        return value

    examples = 0
    for examples, record in enumerate(records, start=1):
        for text in record.texts:
            if morph_frequency is not None:
                normalized = normalize_text(text, strategies["b1"].settings)
                for word in normalized.split():
                    morph_frequency.observe(analyze_word(word))
            for policy in POLICIES:
                prepared = prepare_text(text, strategies[policy], analyze_word)
                for vocab in VOCABS:
                    stats[(policy, vocab)].observe(
                        tokenizers[(policy, vocab)],
                        prepared,
                    )
        if progress_every > 0 and examples % progress_every == 0:
            print(f"[{progress_label}] examples={examples}", flush=True)
    for setting in stats.values():
        setting.examples = examples
    print(f"[{progress_label}] done examples={examples}", flush=True)
    return stats, examples


def _ratio(numerator: int | float, denominator: int | float) -> float:
    return float(numerator) / float(denominator) if denominator else 0.0


def _non_special_tokens(setting: SettingStats) -> dict[str, int]:
    return {
        token: token_id
        for token, token_id in setting.token_id_by_string.items()
        if token_id not in setting.special_ids and token not in SPECIAL_TOKENS
    }


def morph_pos_rows(
    frequency: MorphFrequencyStats,
    *,
    scope: str,
    task: str,
    eval_split: str,
) -> Iterator[dict[str, object]]:
    for pos in sorted(frequency.pos_occurrences):
        occurrence_count = frequency.pos_occurrences[pos]
        type_count = len(frequency.pos_types[pos])
        yield {
            "scope": scope,
            "task": task,
            "eval_split": eval_split,
            "pos": pos,
            "morph_type_count": type_count,
            "morph_occurrence_count": occurrence_count,
            "occurrence_per_type": _ratio(occurrence_count, type_count),
        }


def _delta_token_ids(
    stats32: SettingStats,
    stats64: SettingStats,
) -> tuple[dict[str, int], dict[str, int], set[str]]:
    tokens32 = _non_special_tokens(stats32)
    tokens64 = _non_special_tokens(stats64)
    added = {token: tokens64[token] for token in sorted(set(tokens64) - set(tokens32))}
    removed = {token: tokens32[token] for token in sorted(set(tokens32) - set(tokens64))}
    shared = set(tokens32) & set(tokens64)
    return added, removed, shared


def vocab_delta_summary_row(
    stats32: SettingStats,
    stats64: SettingStats,
    *,
    scope: str,
    task: str,
    eval_split: str,
    direction: str,
) -> dict[str, object]:
    added, removed, shared = _delta_token_ids(stats32, stats64)
    if direction == "added_64k":
        delta = added
        source = stats64
        source_vocab = "64k"
    else:
        delta = removed
        source = stats32
        source_vocab = "32k"
    delta_ids = list(delta.values())
    source_occurrences = sum(
        source.token_stats[token_id].occurrences
        for token_id in delta_ids
        if token_id in source.token_stats
    )
    vocab32_types = len(_non_special_tokens(stats32))
    return {
        "scope": scope,
        "task": task,
        "eval_split": eval_split,
        "policy": stats64.policy,
        "direction": direction,
        "vocab32_type_count": vocab32_types,
        "vocab64_type_count": len(_non_special_tokens(stats64)),
        "shared_type_count": len(shared),
        "delta_type_count": len(delta),
        "vocab32_retention_rate": _ratio(len(shared), vocab32_types),
        "source_vocab": source_vocab,
        "source_occurrence_count": source_occurrences,
        "source_token_rate": _ratio(source_occurrences, source.emitted_tokens),
    }


def vocab_delta_token_rows(
    stats32: SettingStats,
    stats64: SettingStats,
    *,
    scope: str,
    task: str,
    eval_split: str,
) -> Iterator[dict[str, object]]:
    added, removed, _shared = _delta_token_ids(stats32, stats64)
    for direction, delta, source in (
        ("added_64k", added, stats64),
        ("removed_64k", removed, stats32),
    ):
        for token, token_id in delta.items():
            stat = source.token_stats[token_id]
            pos_counts = stat.pos_morph_occurrences
            rows = sorted(pos_counts.items()) if pos_counts else [("", 0)]
            for pos, morph_occurrences in rows:
                yield {
                    "scope": scope,
                    "task": task,
                    "eval_split": eval_split,
                    "policy": stats64.policy,
                    "direction": direction,
                    "token": token,
                    "token_id_32k": stats32.token_id_by_string.get(token, ""),
                    "token_id_64k": stats64.token_id_by_string.get(token, ""),
                    "source_vocab": source.vocab,
                    "source_occurrence_count": stat.occurrences,
                    "mecab_pos": pos,
                    "mecab_morph_occurrence_count": morph_occurrences,
                }


def oov_row(
    setting: SettingStats,
    *,
    scope: str,
    task: str,
    eval_split: str,
) -> dict[str, object]:
    return {
        "scope": scope,
        "task": task,
        "eval_split": eval_split,
        "policy": setting.policy,
        "vocab": setting.vocab,
        "text_units": setting.text_units,
        "eojeol_count": setting.word_count,
        "emitted_token_count": setting.emitted_tokens,
        "unk_token_count": setting.unk_tokens,
        "unk_token_rate": _ratio(setting.unk_tokens, setting.emitted_tokens),
        "unk_eojeol_count": setting.unk_words,
        "unk_eojeol_rate": _ratio(setting.unk_words, setting.word_count),
    }


def write_rows(path: Path, rows: Sequence[dict[str, object]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


MORPH_POS_FIELDS = [
    "scope",
    "task",
    "eval_split",
    "pos",
    "morph_type_count",
    "morph_occurrence_count",
    "occurrence_per_type",
]

DELTA_SUMMARY_FIELDS = [
    "scope",
    "task",
    "eval_split",
    "policy",
    "direction",
    "vocab32_type_count",
    "vocab64_type_count",
    "shared_type_count",
    "delta_type_count",
    "vocab32_retention_rate",
    "source_vocab",
    "source_occurrence_count",
    "source_token_rate",
]

DELTA_TOKEN_FIELDS = [
    "scope",
    "task",
    "eval_split",
    "policy",
    "direction",
    "token",
    "token_id_32k",
    "token_id_64k",
    "source_vocab",
    "source_occurrence_count",
    "mecab_pos",
    "mecab_morph_occurrence_count",
]

OOV_FIELDS = [
    "scope",
    "task",
    "eval_split",
    "policy",
    "vocab",
    "text_units",
    "eojeol_count",
    "emitted_token_count",
    "unk_token_count",
    "unk_token_rate",
    "unk_eojeol_count",
    "unk_eojeol_rate",
]


def self_test() -> None:
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    morphs = (MorphToken("서울", "NNP"), MorphToken("에서", "JKB"))
    assert mecab_pos("nng") == "NNG"
    assert align_morph_spans("서울에서", morphs) == ((0, 2), (2, 4))
    assert align_morph_spans("서울", (MorphToken("서", "NNG"),)) is None

    tokenizer = Tokenizer(
        WordLevel(vocab={"[UNK]": 0, "▁서울": 1}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = WhitespaceSplit()
    setting = SettingStats.from_tokenizer("b1", "32k", tokenizer, {0})
    text = "▁서울 ▁없는"
    prepared = PreparedText(
        transformed=text,
        char_morph_ids=tuple(() for _ in text),
        morph_pos=(),
        morph_count=0,
        word_count=2,
        alignment_failures=0,
    )
    setting.observe(tokenizer, prepared)
    assert setting.unk_tokens == 1
    assert setting.unk_words == 1
    assert _ratio(setting.unk_tokens, setting.emitted_tokens) > 0
    print("self-test passed")


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    if args.max_reference_lines is not None and args.max_reference_lines < 1:
        raise ValueError("--max-reference-lines must be positive")
    if args.max_examples is not None and args.max_examples < 1:
        raise ValueError("--max-examples must be positive")
    if args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    if not args.skip_validation and not args.reference_corpus.is_file():
        raise FileNotFoundError(args.reference_corpus)

    experiments = load_yaml(args.experiments_config)
    downstream = load_yaml(args.downstream_config)
    settings = settings_from_config(experiments)
    analyzer_name = experiments.get("morph", {}).get("analyzer", "mecab")
    strategies = {
        policy: build_strategy(
            policy,
            morph_analyzer=analyzer_name,
            settings=settings,
            config=experiments,
        )
        for policy in POLICIES
    }
    _ = build_analyzer(analyzer_name)
    tokenizers, base_stats = load_tokenizers(args.tokenizer_root)

    output_dir = args.output_dir
    pos_rows: list[dict[str, object]] = []
    delta_summary_rows: list[dict[str, object]] = []
    delta_token_rows: list[dict[str, object]] = []
    oov_rows: list[dict[str, object]] = []

    def save_checkpoint(label: str) -> None:
        write_rows(output_dir / "mecab_pos_frequency.csv", pos_rows, MORPH_POS_FIELDS)
        write_rows(
            output_dir / "vocab_delta_summary.csv",
            delta_summary_rows,
            DELTA_SUMMARY_FIELDS,
        )
        write_rows(
            output_dir / "vocab_delta_tokens.csv",
            delta_token_rows,
            DELTA_TOKEN_FIELDS,
        )
        write_rows(output_dir / "oov_summary.csv", oov_rows, OOV_FIELDS)
        print(
            f"[checkpoint/{label}] saved "
            f"pos={len(pos_rows)} delta_summary={len(delta_summary_rows)} "
            f"delta_tokens={len(delta_token_rows)} oov={len(oov_rows)}",
            flush=True,
        )

    def consume_scope(
        records: Iterable[SourceRecord],
        *,
        scope: str,
        task: str = "",
        eval_split: str = "",
    ) -> None:
        scope_stats = {
            key: SettingStats.from_tokenizer(
                setting.policy,
                setting.vocab,
                tokenizers[key],
                setting.special_ids,
            )
            for key, setting in base_stats.items()
        }
        frequency = MorphFrequencyStats()
        process_records(
            records,
            strategies,
            tokenizers,
            scope_stats,
            morph_frequency=frequency,
            progress_label=f"{scope}/{task or 'reference'}",
            progress_every=args.progress_every,
        )

        pos_rows.extend(
            morph_pos_rows(
                frequency,
                scope=scope,
                task=task,
                eval_split=eval_split,
            )
        )
        for key in ((policy, vocab) for policy in POLICIES for vocab in VOCABS):
            oov_rows.append(
                oov_row(
                    scope_stats[key],
                    scope=scope,
                    task=task,
                    eval_split=eval_split,
                )
            )
        for policy in POLICIES:
            stats32 = scope_stats[(policy, "32k")]
            stats64 = scope_stats[(policy, "64k")]
            for direction in ("added_64k", "removed_64k"):
                delta_summary_rows.append(
                    vocab_delta_summary_row(
                        stats32,
                        stats64,
                        scope=scope,
                        task=task,
                        eval_split=eval_split,
                        direction=direction,
                    )
                )
            delta_token_rows.extend(
                vocab_delta_token_rows(
                    stats32,
                    stats64,
                    scope=scope,
                    task=task,
                    eval_split=eval_split,
                )
            )
        save_checkpoint(f"{scope}/{task or 'reference'}")

    if not args.skip_validation:
        consume_scope(
            iter_reference_records(args.reference_corpus, args.max_reference_lines),
            scope="corpus_validation",
        )

    if not args.skip_downstream:
        os.environ["HF_HOME"] = str(args.hf_cache)
        from kotopa.training.downstream import _load_dataset

        selected = set(args.tasks) if args.tasks else None
        tasks = [
            task
            for task in downstream.get("tasks", [])
            if selected is None or task["name"] in selected
        ]
        if selected is not None:
            known = {task["name"] for task in tasks}
            missing = selected - known
            if missing:
                raise ValueError(f"Unknown downstream tasks: {sorted(missing)}")
        if not tasks:
            raise ValueError("No downstream tasks selected")
        for task in tasks:
            split = task.get("split_eval", "test")
            dataset = _load_dataset(
                task["dataset"],
                task.get("dataset_config"),
                task.get("revision"),
                task.get("data_files"),
                task.get("dataset_kwargs"),
            )
            if split not in dataset:
                raise ValueError(f"Evaluation split not found for {task['name']}: {split}")
            print(f"[vocab-analysis/{task['name']}/{split}]", flush=True)
            consume_scope(
                iter_downstream_records(task, dataset[split], args.max_examples),
                scope="downstream_eval",
                task=task["name"],
                eval_split=split,
            )

    save_checkpoint("final")
    print(f"Wrote {len(pos_rows)} POS rows to {output_dir / 'mecab_pos_frequency.csv'}")
    print(
        f"Wrote {len(delta_summary_rows)} vocabulary summary rows to "
        f"{output_dir / 'vocab_delta_summary.csv'}"
    )
    print(
        f"Wrote {len(delta_token_rows)} vocabulary token rows to "
        f"{output_dir / 'vocab_delta_tokens.csv'}"
    )
    print(f"Wrote {len(oov_rows)} OOV rows to {output_dir / 'oov_summary.csv'}")


if __name__ == "__main__":
    main()
