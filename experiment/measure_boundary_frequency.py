"""Measure stepwise MeCab boundary frequency and sentence coverage.

The tokenizer policies add boundaries in three marginal steps:

* ``B1 - B0``: JE (particles and endings)
* ``B2 - B1``: X (affixes)
* ``B3 - B2``: OTHER (the remaining morpheme boundaries)

This script measures the boundaries that the existing KOTOPA boundary policy
actually accepts.  Counts are reported both as raw additions and normalized by
100 eojeols; sentence coverage reports the percentage of non-empty text units
containing at least one boundary from that step.

The output is one compact CSV.  A downstream task example contributes one text
unit for each text field (two for paired tasks), matching the existing
MeCab-based morphology analyses.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import Counter
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kotopa.io import load_yaml  # noqa: E402
from kotopa.morph import MorphAnalyzer  # noqa: E402
from kotopa.sanitation import TokenizationSettings, normalize_text, settings_from_config  # noqa: E402
from kotopa.tokenization.strategies import BoundaryPolicy  # noqa: E402


CATEGORIES = ("JE", "X", "OTHER")
TRANSITIONS = {
    "JE": ("b0", "b1"),
    "X": ("b1", "b2"),
    "OTHER": ("b2", "b3"),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure marginal MeCab boundary counts and sentence coverage."
    )
    parser.add_argument(
        "--reference-corpus",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "valid.min_sanitized.txt",
        help="One sentence per line validation/reference corpus.",
    )
    parser.add_argument(
        "--experiments-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "experiments.yaml",
    )
    parser.add_argument(
        "--downstream-config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "downstream.yaml",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "results" / "morph_boundary_frequency.csv",
        help="Output CSV path.",
    )
    parser.add_argument(
        "--hf-cache",
        type=Path,
        default=Path(os.environ.get("HF_HOME", str(PROJECT_ROOT / ".hf_cache"))),
    )
    parser.add_argument("--tasks", nargs="+", default=None)
    parser.add_argument("--max-reference-lines", type=int, default=None)
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=1000,
        help="Print progress after this many text units; 0 disables progress lines.",
    )
    parser.add_argument(
        "--reference-only",
        action="store_true",
        help="Do not download or measure downstream datasets.",
    )
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def incremental_category(category: object) -> str:
    """Map policy boundary categories to the three marginal additions."""

    value = getattr(category, "value", category)
    value = str(value).upper()
    if value in {"J", "E", "JE"}:
        return "JE"
    if value == "X":
        return "X"
    return "OTHER"


def task_texts(task: dict[str, Any], row: dict[str, Any]) -> tuple[str, ...]:
    """Return the sentence-like text units used by the downstream evaluator."""

    kind = task["kind"]
    if kind == "classification":
        columns = [task["text_col"]]
        if task.get("text_pair_col"):
            columns.append(task["text_pair_col"])
        return tuple(str(row.get(column) or "") for column in columns)
    if kind == "sts_regression":
        return (
            str(row.get(task["sentence1_col"]) or ""),
            str(row.get(task["sentence2_col"]) or ""),
        )
    if kind == "token_classification":
        values = row.get(task["tokens_col"], "")
        if isinstance(values, str):
            return (values,)
        return (" ".join(map(str, values)),)
    raise ValueError(f"Unsupported downstream task kind: {kind}")


@dataclass
class BoundaryFrequencyMeasurement:
    """Counts for one corpus scope.

    ``text_units`` is the number of non-empty sentence-like inputs.  For a
    paired task, each side is a separate text unit, just as it is passed to
    MeCab by the tokenizer analysis.
    """

    text_units: int = 0
    eojeols: int = 0
    boundary_counts: Counter[str] = field(default_factory=Counter)
    covered_text_units: Counter[str] = field(default_factory=Counter)
    analysis_failures: int = 0

    def observe(
        self,
        text: str,
        analyzer: MorphAnalyzer,
        policy: BoundaryPolicy,
        settings: TokenizationSettings,
    ) -> bool:
        normalized = normalize_text(text, settings)
        if not normalized:
            return False

        self.text_units += 1
        categories_in_text: set[str] = set()
        for eojeol in normalized.split():
            self.eojeols += 1
            morphs = analyzer.analyze(eojeol)
            application = policy.segment_eojeol(eojeol, morphs)
            if application.failure is not None:
                self.analysis_failures += 1
                continue
            for boundary in application.categorized_candidate_boundaries:
                category = incremental_category(boundary.category)
                self.boundary_counts[category] += 1
                categories_in_text.add(category)

        for category in categories_in_text:
            self.covered_text_units[category] += 1
        return True

    def rows(
        self,
        *,
        scope: str,
        source: str,
        task: str = "",
        eval_split: str = "",
        examples: int | None = None,
    ) -> list[dict[str, object]]:
        rows: list[dict[str, object]] = []
        for category in CATEGORIES:
            before, after = TRANSITIONS[category]
            boundary_count = self.boundary_counts[category]
            covered_count = self.covered_text_units[category]
            rows.append(
                {
                    "scope": scope,
                    "source": source,
                    "task": task,
                    "eval_split": eval_split,
                    "examples": examples if examples is not None else "",
                    "transition": f"{before}_to_{after}",
                    "policy_before": before,
                    "policy_after": after,
                    "added_category": category,
                    "text_units": self.text_units,
                    "eojeols": self.eojeols,
                    "boundary_count": boundary_count,
                    "boundaries_per_100_eojeols": (
                        100 * boundary_count / self.eojeols if self.eojeols else 0.0
                    ),
                    "sentence_coverage_count": covered_count,
                    "sentence_coverage_pct": (
                        100 * covered_count / self.text_units
                        if self.text_units
                        else 0.0
                    ),
                }
            )
        return rows


def measure_texts(
    texts: Iterable[str],
    analyzer: MorphAnalyzer,
    policy: BoundaryPolicy,
    settings: TokenizationSettings,
    *,
    progress_label: str,
    progress_every: int,
) -> BoundaryFrequencyMeasurement:
    measurement = BoundaryFrequencyMeasurement()
    for index, text in enumerate(texts, start=1):
        measurement.observe(text, analyzer, policy, settings)
        if progress_every > 0 and index % progress_every == 0:
            print(f"[{progress_label}] text_units={index}", flush=True)
    print(
        f"[{progress_label}] done text_units={measurement.text_units} "
        f"eojeols={measurement.eojeols}",
        flush=True,
    )
    return measurement


def write_rows(path: Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _validate_limit(value: int | None, name: str) -> None:
    if value is not None and value < 1:
        raise ValueError(f"{name} must be positive")


def self_test() -> None:
    from kotopa.morph import MorphToken

    class FakeAnalyzer:
        def analyze(self, text: str):
            return {
                "밥을": [MorphToken("밥", "NNG"), MorphToken("을", "JKO")],
                "대학생": [MorphToken("대", "XPN"), MorphToken("학생", "NNG")],
                "한국경제": [MorphToken("한국", "NNP"), MorphToken("경제", "NNG")],
            }[text]

    measurement = measure_texts(
        ["밥을 대학생", "한국경제"],
        FakeAnalyzer(),
        BoundaryPolicy.from_config("b3"),
        TokenizationSettings(),
        progress_label="self-test",
        progress_every=0,
    )
    assert measurement.text_units == 2
    assert measurement.eojeols == 3
    assert measurement.boundary_counts == Counter({"JE": 1, "X": 1, "OTHER": 1})
    assert measurement.covered_text_units == Counter({"JE": 1, "X": 1, "OTHER": 1})
    je = next(
        row
        for row in measurement.rows(scope="test", source="self-test")
        if row["added_category"] == "JE"
    )
    assert je["boundaries_per_100_eojeols"] == 100 / 3
    assert je["sentence_coverage_pct"] == 50.0
    print("self-test passed")


def _load_tasks(config: dict[str, Any], selected: set[str] | None) -> list[dict[str, Any]]:
    tasks = [
        task for task in config.get("tasks", []) if selected is None or task["name"] in selected
    ]
    if not tasks:
        raise ValueError("No downstream tasks selected")
    return tasks


def main() -> None:
    args = parse_args()
    if args.self_test:
        self_test()
        return
    _validate_limit(args.max_reference_lines, "--max-reference-lines")
    _validate_limit(args.max_examples, "--max-examples")
    if args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    if not args.reference_corpus.is_file():
        raise FileNotFoundError(args.reference_corpus)

    experiments = load_yaml(args.experiments_config)
    downstream_config = load_yaml(args.downstream_config)
    settings = settings_from_config(experiments)
    analyzer_name = experiments.get("morph", {}).get("analyzer", "mecab")
    from kotopa.morph import build_analyzer

    analyzer = build_analyzer(analyzer_name)
    policy = BoundaryPolicy.from_config(experiments, "b3")
    rows: list[dict[str, object]] = []

    print(f"[boundary-frequency/reference] {args.reference_corpus}", flush=True)
    with args.reference_corpus.open("r", encoding="utf-8") as source:
        lines: Iterable[str] = (line.rstrip("\r\n") for line in source)
        if args.max_reference_lines is not None:
            lines = islice(lines, args.max_reference_lines)
        reference = measure_texts(
            lines,
            analyzer,
            policy,
            settings,
            progress_label="boundary-frequency/reference",
            progress_every=args.progress_every,
        )
    rows.extend(
        reference.rows(
            scope="corpus_validation",
            source=str(args.reference_corpus),
        )
    )
    if reference.analysis_failures:
        print(
            f"[boundary-frequency/reference] analysis_failures={reference.analysis_failures}",
            flush=True,
        )

    if not args.reference_only:
        os.environ["HF_HOME"] = str(args.hf_cache)
        from kotopa.training.downstream import _load_dataset

        selected = set(args.tasks) if args.tasks else None
        for task in _load_tasks(downstream_config, selected):
            split = task.get("split_eval", "test")
            print(f"[boundary-frequency/{task['name']}/{split}] loading", flush=True)
            dataset_dict = _load_dataset(
                task["dataset"],
                task.get("dataset_config"),
                task.get("revision"),
                task.get("data_files"),
                task.get("dataset_kwargs"),
            )
            if split not in dataset_dict:
                raise ValueError(f"Evaluation split not found for {task['name']}: {split}")
            dataset = dataset_dict[split]
            if args.max_examples is not None:
                dataset = dataset.select(range(min(args.max_examples, len(dataset))))

            def text_stream() -> Iterator[str]:
                for row in dataset:
                    yield from task_texts(task, row)

            measured = measure_texts(
                text_stream(),
                analyzer,
                policy,
                settings,
                progress_label=f"boundary-frequency/{task['name']}/{split}",
                progress_every=args.progress_every,
            )
            rows.extend(
                measured.rows(
                    scope="downstream_eval",
                    source=task["dataset"],
                    task=task["name"],
                    eval_split=split,
                    examples=len(dataset),
                )
            )
            if measured.analysis_failures:
                print(
                    f"[boundary-frequency/{task['name']}] "
                    f"analysis_failures={measured.analysis_failures}",
                    flush=True,
                )

    write_rows(args.output, rows)
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
