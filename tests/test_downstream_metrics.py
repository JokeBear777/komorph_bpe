from pathlib import Path

import pytest

from kotopa.config import load_experiment_seeds, make_experiment_grid
from kotopa.io import load_yaml
from kotopa.training.downstream import (
    _parse_token_labels,
    align_word_labels,
    compute_ner_truncation_statistics,
    compute_ner_metrics,
)
from kotopa.training.mlm import validate_run_manifest
from scripts.run_downstream_grid import (
    _missing_artifacts,
    _result_identity_matches,
    _validate_manifest_tasks,
    build_downstream_manifest,
)


class FakeSeqeval:
    def compute(self, **_kwargs):
        return {"overall_f1": 1.0, "overall_precision": 0.5}


def test_naver_ner_contract():
    words, labels = _parse_token_labels("Alpha Beta", "LOC-B O")

    assert words == ["Alpha", "Beta"]
    assert labels == ["B-LOC", "O"]
    assert align_word_labels(
        ["ab", "cd"],
        "▁ab ▁cd",
        [1, 2],
        [(0, 2), (2, 3), (4, 6), (6, 7), (0, 0)],
    ) == [1, -100, 2, -100, -100]
    assert compute_ner_metrics(
        [["B-LOC", "O"]],
        [["B-LOC", "O"]],
        metric=FakeSeqeval(),
    ) == {"overall_f1": 1.0}


def test_ner_truncation_statistics_track_dropped_words_and_entities():
    stats = compute_ner_truncation_statistics(
        original_words=[4, 2],
        retained_words=[2, 2],
        entity_words=[2, 0],
        retained_entity_words=[1, 0],
    )

    assert stats == {
        "examples": 2,
        "truncated_examples": 1,
        "truncated_example_ratio": 0.5,
        "original_words": 6,
        "retained_words": 4,
        "dropped_words": 2,
        "dropped_word_ratio": pytest.approx(2 / 6),
        "entity_words": 2,
        "retained_entity_words": 1,
        "dropped_entity_words": 1,
        "dropped_entity_word_ratio": 0.5,
    }


def test_main_downstream_manifest_contract():
    config = load_yaml("configs/downstream.yaml")
    grid = make_experiment_grid("configs/experiments.yaml")
    assert list(grid.columns) == ["name", "vocab_size"]
    assert grid["name"].tolist() == [
        "b0-32k",
        "b0-64k",
        "b1-32k",
        "b1-64k",
        "b2-32k",
        "b2-64k",
        "b3-32k",
        "b3-64k",
    ]

    payload = build_downstream_manifest(
        grid,
        config,
        "models",
        "tokenizers",
        "artifacts/downstream",
    )

    validate_run_manifest(payload, expected_stage="downstream")
    assert "schema_version" not in payload
    mlm_seed, downstream_seeds = load_experiment_seeds()
    assert config["common"]["bf16"] is False
    assert [task["name"] for task in config["tasks"]] == [
        "kor_nli",
        "nsmc",
        "pawsx_ko",
        "naver_ner",
        "klue_sts",
    ]
    klue_sts = next(task for task in config["tasks"] if task["name"] == "klue_sts")
    assert klue_sts["kind"] == "sts_regression"
    assert klue_sts["primary_metric"] == "pearsonr"
    assert klue_sts["sentence1_col"] == "sentence1"
    assert klue_sts["sentence2_col"] == "sentence2"
    assert klue_sts["label_col"] == "labels"
    assert klue_sts["label_key"] == "real-label"
    assert klue_sts["split_train"] == "train"
    assert klue_sts["split_validation"] == "internal_validation"
    assert klue_sts["validation_split_ratio"] == pytest.approx(0.1)
    assert klue_sts["validation_split_seed"] == 42
    assert klue_sts["split_eval"] == "validation"
    assert len(payload["rows"]) == 200
    removed = {
        "boundary_contract_id",
        "tokenizer_name",
        "family",
        "algorithm",
        "policy_name",
        "policy_id",
        "failure_action",
        "description",
        "status",
    }
    assert not (removed & payload["rows"][0].keys())
    assert {row["seed"] for row in payload["rows"]} == set(downstream_seeds)
    assert all(
        Path(row["model_path"]).name.endswith(f"-s{mlm_seed}")
        for row in payload["rows"]
    )
    assert all(
        Path(row["output_dir"]).name.endswith(f"-s{row['seed']}")
        for row in payload["rows"]
    )
    assert all(
        Path(row["output_dir"]).parts[:2] == ("artifacts", "downstream")
        for row in payload["rows"]
    )
    assert _result_identity_matches(
        {"identity": {"name": "b0", "session_id": "old"}},
        {"name": "b0"},
    )


def test_manifest_seeds_come_from_experiment_config(tmp_path):
    experiments_config = tmp_path / "experiments.yaml"
    experiments_config.write_text(
        "seeds:\n  mlm: 11\n  downstream: [3, 5]\n",
        encoding="utf-8",
    )
    downstream_config = load_yaml("configs/downstream.yaml")
    grid = make_experiment_grid("configs/experiments.yaml")

    payload = build_downstream_manifest(
        grid,
        downstream_config,
        "models",
        "tokenizers",
        "downstream",
        experiments_config=experiments_config,
    )

    validate_run_manifest(
        payload,
        expected_stage="downstream",
        experiments_config=experiments_config,
    )
    assert len(payload["rows"]) == 80
    assert {row["seed"] for row in payload["rows"]} == {3, 5}
    assert all(Path(row["model_path"]).name.endswith("-s11") for row in payload["rows"])


def test_missing_downstream_artifacts_are_reported(tmp_path):
    row = {
        "model_path": str(tmp_path / "missing-model"),
        "tokenizer_path": str(tmp_path / "missing-tokenizer"),
    }

    assert _missing_artifacts([row]) == sorted(
        [
            str(tmp_path / "missing-model"),
            str(tmp_path / "missing-tokenizer" / "tokenizer.json"),
        ]
    )


def test_stale_downstream_manifest_is_rejected():
    with pytest.raises(ValueError, match="use a new --manifest path"):
        _validate_manifest_tasks(
            [{"task": "kor_nli"}, {"task": "legacy_sts"}],
            [{"name": "kor_nli"}, {"name": "klue_sts"}],
        )
