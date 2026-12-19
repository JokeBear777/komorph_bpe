from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kotopa.training.downstream import (  # noqa: E402
    run_sts_regression,
    run_text_classification,
    run_token_classification,
)
from kotopa.training.mlm import (  # noqa: E402
    MAIN_DESIGN_POINT_COUNT,
    drive_safe_path,
    load_run_manifest,
    new_session_id,
    seeded_name,
    write_run_manifest,
)


def parse_args():
    p = argparse.ArgumentParser(description="Run the multi-seed downstream benchmark manifest.")
    p.add_argument("--grid", default="results/experiment_grid.csv")
    p.add_argument("--manifest", default=None)
    p.add_argument("--downstream-config", default="configs/downstream.yaml")
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--model-dir", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--summary-out", default="results/downstream/summary.csv")
    p.add_argument("--experiments-config", default="configs/experiments.yaml")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--continue-on-error", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--name", default=None, help="Run only rows matching this name.")
    p.add_argument("--task", action="append", default=None, help="Run only this task; repeatable.")
    p.add_argument(
        "--seed",
        action="append",
        type=int,
        default=None,
        help="Run only this seed; repeatable.",
    )
    return p.parse_args()


def _selected_tasks(
    config: dict[str, Any],
    requested: list[str] | None,
) -> list[dict[str, Any]]:
    tasks = config["tasks"]
    if requested is None:
        return tasks
    requested_set = set(requested)
    selected = [task for task in tasks if task["name"] in requested_set]
    missing = requested_set - {task["name"] for task in selected}
    if missing:
        raise ValueError(f"Unknown downstream tasks: {sorted(missing)}")
    return selected


def _selected_seeds(
    requested: list[int] | None,
    configured: tuple[int, ...],
) -> set[int]:
    if requested is None:
        return set(configured)
    selected = set(requested)
    unknown = selected - set(configured)
    if unknown:
        raise ValueError(f"Unknown downstream seeds: {sorted(unknown)}")
    return selected


def _validate_manifest_tasks(
    rows: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
) -> None:
    manifest_tasks = {str(row["task"]) for row in rows}
    configured_tasks = {str(task["name"]) for task in tasks}
    if manifest_tasks != configured_tasks:
        raise ValueError(
            "Downstream manifest tasks do not match the current config; "
            "remove the old manifest or use a new --manifest path. "
            f"manifest={sorted(manifest_tasks)}, config={sorted(configured_tasks)}"
        )


def _setting(task: dict[str, Any], common: dict[str, Any], name: str, default: Any = None) -> Any:
    return task.get(name, common.get(name, default))


def _metric_value(metrics: dict[str, Any], metric_name: str) -> float | None:
    for key in (f"eval_{metric_name}", metric_name):
        value = metrics.get(key)
        if value is not None:
            return float(value)
    return None


def _file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_result_identity(
    row: dict[str, Any],
    task: dict[str, Any],
    downstream_config: str | Path,
    experiments_config: str | Path,
) -> dict[str, Any]:
    return {
        "name": row["name"],
        "task": row["task"],
        "task_kind": row["task_kind"],
        "seed": int(row["seed"]),
        "model_path": row["model_path"],
        "tokenizer_path": row["tokenizer_path"],
        "dataset": task["dataset"],
        "dataset_config": task.get("dataset_config"),
        "dataset_revision": task.get("revision"),
        "dataset_kwargs": task.get("dataset_kwargs"),
        "data_files": task.get("data_files"),
        "split_train": task.get("split_train", "train"),
        "split_validation": task.get("split_validation"),
        "validation_split_ratio": task.get("validation_split_ratio"),
        "validation_split_seed": task.get("validation_split_seed"),
        "split_eval": task.get("split_eval", "validation"),
        "primary_metric": row["primary_metric"],
        "downstream_config": str(downstream_config),
        "downstream_config_sha256": _file_sha256(downstream_config),
        "experiments_config": str(experiments_config),
        "experiments_config_sha256": _file_sha256(experiments_config),
    }


def _result_identity_matches(metrics: dict[str, Any], expected: dict[str, Any]) -> bool:
    actual = metrics.get("identity", {})
    return all(actual.get(key) == value for key, value in expected.items())


def _missing_artifacts(rows: list[dict[str, Any]]) -> list[str]:
    paths = {
        Path(row["model_path"])
        for row in rows
    } | {
        Path(row["tokenizer_path"]) / "tokenizer.json"
        for row in rows
    }
    return sorted(str(path) for path in paths if not path.exists())


def build_downstream_manifest(
    grid: pd.DataFrame,
    config: dict[str, Any],
    model_root: str | Path,
    tokenizer_dir: str | Path,
    output_root: str | Path,
    tasks: list[dict[str, Any]] | None = None,
    experiments_config: str | Path = "configs/experiments.yaml",
) -> dict[str, Any]:
    from kotopa.config import load_experiment_seeds

    mlm_seed, downstream_seeds = load_experiment_seeds(experiments_config)
    if len(grid) != MAIN_DESIGN_POINT_COUNT:
        raise ValueError(
            f"Main grid must contain {MAIN_DESIGN_POINT_COUNT} design points, "
            f"found {len(grid)}"
        )
    selected_tasks = tasks or _selected_tasks(config, None)
    if not selected_tasks:
        raise ValueError("Downstream config must contain at least one task")

    rows: list[dict[str, Any]] = []
    for exp in grid.to_dict("records"):
        name = str(exp["name"])
        mlm_model_path = drive_safe_path(
            model_root, "mlm", seeded_name(name, mlm_seed)
        )
        for seed in downstream_seeds:
            run_name = seeded_name(name, seed)
            session_id = new_session_id(name, seed)
            for task in selected_tasks:
                task_name = task["name"]
                output_dir = drive_safe_path(output_root, task_name, run_name)
                rows.append(
                    {
                        "name": name,
                        "vocab_size": int(exp["vocab_size"]),
                        "task": task_name,
                        "task_kind": task["kind"],
                        "seed": seed,
                        "session_id": session_id,
                        "model_path": str(mlm_model_path),
                        "tokenizer_path": str(Path(tokenizer_dir) / name),
                        "output_dir": str(output_dir),
                        "metrics_path": str(output_dir / "result.json"),
                        "resume_from_checkpoint": None,
                        "primary_metric": task.get("primary_metric", task.get("metric", "score")),
                    }
                )
    return {"stage": "downstream", "rows": rows}


def _rebase_downstream_manifest_paths(
    payload: dict[str, Any],
    *,
    model_root: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    output_root: str | Path | None = None,
    experiments_config: str | Path = "configs/experiments.yaml",
) -> None:
    from kotopa.config import load_experiment_seeds

    mlm_seed, _ = load_experiment_seeds(experiments_config)
    for row in payload["rows"]:
        name = str(row["name"])
        if model_root is not None:
            row["model_path"] = str(
                drive_safe_path(model_root, "mlm", seeded_name(name, mlm_seed))
            )
        if tokenizer_dir is not None:
            row["tokenizer_path"] = str(Path(tokenizer_dir) / name)
        if output_root is not None:
            output_dir = drive_safe_path(
                output_root,
                str(row["task"]),
                seeded_name(name, int(row["seed"])),
            )
            row["output_dir"] = str(output_dir)
            row["metrics_path"] = str(output_dir / "result.json")


def _run_task(
    task: dict[str, Any],
    common: dict[str, Any],
    row: dict[str, Any],
    experiments_config: str | Path,
) -> dict[str, Any]:
    shared = {
        "dataset_name": task["dataset"],
        "dataset_config": task.get("dataset_config"),
        "dataset_revision": task.get("revision"),
        "dataset_kwargs": task.get("dataset_kwargs"),
        "data_files": task.get("data_files"),
        "model_path": row["model_path"],
        "tokenizer_path": row["tokenizer_path"],
        "output_dir": row["output_dir"],
        "max_length": int(_setting(task, common, "max_length", 128)),
        "split_train": task.get("split_train", "train"),
        "split_eval": task.get("split_eval", "validation"),
        "num_train_epochs": float(_setting(task, common, "epochs", 3.0)),
        "batch_size": int(_setting(task, common, "batch_size", 16)),
        "learning_rate": float(_setting(task, common, "learning_rate", 2e-5)),
        "warmup_ratio": float(_setting(task, common, "warmup_ratio", 0.0)),
        "weight_decay": float(_setting(task, common, "weight_decay", 0.0)),
        "lr_scheduler_type": str(_setting(task, common, "lr_scheduler_type", "linear")),
        "max_grad_norm": float(_setting(task, common, "max_grad_norm", 1.0)),
        "bf16": bool(_setting(task, common, "bf16", False)),
        "seed": int(row["seed"]),
        "resume_from_checkpoint": row.get("resume_from_checkpoint"),
    }
    if task["kind"] == "classification":
        return run_text_classification(
            **shared,
            text_col=task["text_col"],
            text_pair_col=task.get("text_pair_col"),
            label_col=task["label_col"],
            metric_name=task.get("metric", "accuracy"),
            split_validation=task.get("split_validation"),
            validation_split_ratio=task.get("validation_split_ratio"),
            validation_split_seed=int(task.get("validation_split_seed", 42)),
            experiments_config=experiments_config,
        )
    if task["kind"] == "sts_regression":
        return run_sts_regression(
            **shared,
            sentence1_col=task["sentence1_col"],
            sentence2_col=task["sentence2_col"],
            label_col=task.get("label_col", "labels"),
            label_key=task.get("label_key", "real-label"),
            binary_threshold=float(task.get("binary_threshold", 3.0)),
            metric_name=task.get("primary_metric", "pearsonr"),
            split_validation=task.get("split_validation"),
            validation_split_ratio=task.get("validation_split_ratio"),
            validation_split_seed=int(task.get("validation_split_seed", 42)),
            experiments_config=experiments_config,
        )
    if task["kind"] == "token_classification":
        return run_token_classification(
            **shared,
            tokens_col=task["tokens_col"],
            label_col=task["label_col"],
            split_validation=task.get("split_validation"),
            validation_split_ratio=task.get("validation_split_ratio"),
            validation_split_seed=int(task.get("validation_split_seed", 42)),
            experiments_config=experiments_config,
        )
    raise ValueError(f"Unsupported downstream task kind: {task['kind']}")


def main() -> None:
    from kotopa.config import load_experiment_seeds, read_grid
    from kotopa.io import load_yaml

    args = parse_args()
    downstream_config = load_yaml(args.downstream_config)
    common = downstream_config.get("common", {})
    tasks = _selected_tasks(downstream_config, None)
    _, downstream_seeds = load_experiment_seeds(args.experiments_config)
    selected_seeds = _selected_seeds(args.seed, downstream_seeds)
    manifest_path = Path(args.manifest) if args.manifest else None

    if manifest_path and manifest_path.exists():
        payload = load_run_manifest(
            manifest_path,
            expected_stage="downstream",
            experiments_config=args.experiments_config,
        )
        if any(
            value is not None
            for value in (args.model_dir, args.tokenizer_dir, args.output_root)
        ):
            _rebase_downstream_manifest_paths(
                payload,
                model_root=args.model_dir,
                tokenizer_dir=args.tokenizer_dir,
                output_root=args.output_root,
                experiments_config=args.experiments_config,
            )
            write_run_manifest(
                manifest_path,
                payload,
                experiments_config=args.experiments_config,
            )
    else:
        payload = build_downstream_manifest(
            grid=read_grid(args.grid),
            config=downstream_config,
            model_root=args.model_dir or "artifacts/models",
            tokenizer_dir=args.tokenizer_dir or "artifacts/tokenizers",
            output_root=args.output_root or "artifacts/downstream",
            tasks=tasks,
            experiments_config=args.experiments_config,
        )
        if manifest_path:
            write_run_manifest(
                manifest_path,
                payload,
                experiments_config=args.experiments_config,
            )

    rows = payload["rows"]
    expected_rows = MAIN_DESIGN_POINT_COUNT * len(tasks) * len(downstream_seeds)
    if len(rows) != expected_rows:
        raise ValueError(
            f"Main downstream manifest must contain {expected_rows} rows, "
            f"found {len(rows)}"
        )
    _validate_manifest_tasks(rows, tasks)
    if args.name:
        rows = [row for row in rows if row["name"] == args.name]
    if args.task:
        requested_tasks = set(args.task)
        rows = [row for row in rows if row["task"] in requested_tasks]
    rows = [row for row in rows if int(row["seed"]) in selected_seeds]
    if not rows:
        raise ValueError("No downstream rows matched --name/--task/--seed filters")
    if not args.dry_run and (missing := _missing_artifacts(rows)):
        raise FileNotFoundError("Missing downstream artifacts:\n" + "\n".join(missing))
    task_by_name = {task["name"]: task for task in tasks}
    results: list[dict[str, Any]] = []

    for row in rows:
        if args.dry_run:
            results.append({**row, "status": "planned"})
            continue
        metrics_path = Path(row["metrics_path"])
        expected_identity = _expected_result_identity(
            row=row,
            task=task_by_name[row["task"]],
            downstream_config=args.downstream_config,
            experiments_config=args.experiments_config,
        )
        if args.skip_existing and metrics_path.exists():
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
            if _result_identity_matches(metrics, expected_identity):
                results.append(
                    {
                        **row,
                        "status": "skipped_existing",
                        "score": _metric_value(metrics, row["primary_metric"]),
                    }
                )
                continue
        try:
            metrics = _run_task(
                task=task_by_name[row["task"]],
                common=common,
                row=row,
                experiments_config=args.experiments_config,
            )
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(
                json.dumps(
                    {
                        "task": row["task"],
                        "precision": "bf16"
                        if bool(_setting(task_by_name[row["task"]], common, "bf16", False))
                        else "fp32",
                        "identity": expected_identity,
                        **metrics,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            results.append(
                {
                    **row,
                    "status": "ok",
                    "score": _metric_value(metrics, row["primary_metric"]),
                }
            )
        except Exception as exc:
            results.append({**row, "status": "error", "error": repr(exc)})
            if not args.continue_on_error:
                raise

    summary = pd.DataFrame(results)
    summary = summary.reindex(columns=["name", "task", "seed", "score"])
    if not args.dry_run and summary["score"].isna().any():
        raise RuntimeError("Downstream summary contains missing scores")
    summary_path = Path(args.summary_out)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(summary_path, index=False)
    print(f"saved downstream summary: {summary_path} ({len(summary)} rows)")


if __name__ == "__main__":
    main()
