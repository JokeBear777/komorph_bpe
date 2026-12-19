from pathlib import Path

import pytest

from kotopa.config import load_experiment_seeds, make_experiment_grid
from kotopa.io import load_yaml
from kotopa.training.mlm import validate_run_manifest
from scripts.run_downstream_grid import _result_identity_matches, build_downstream_manifest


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
