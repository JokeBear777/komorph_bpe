from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from kotopa.training.mlm import (  # noqa: E402
    MAIN_DESIGN_POINT_COUNT,
    drive_safe_path,
    load_run_manifest,
    new_session_id,
    seeded_name,
    write_run_manifest,
)


def parse_args():
    p = argparse.ArgumentParser(description="Create or inspect the fixed-seed MLM run manifest.")
    p.add_argument("--grid", default="results/experiment_grid.csv")
    p.add_argument("--manifest", required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--root", default=None)
    p.add_argument("--drive-root", default=None)
    p.add_argument("--tokenizer-dir", default=None)
    p.add_argument("--experiments-config", default="configs/experiments.yaml")
    p.add_argument("--train-file", default=None)
    p.add_argument("--valid-file", default=None)
    return p.parse_args()


def build_mlm_manifest(
    grid: pd.DataFrame,
    root: str | Path,
    tokenizer_dir: str | Path,
    train_file: str | Path,
    valid_file: str | Path | None,
    experiments_config: str | Path = "configs/experiments.yaml",
) -> dict[str, Any]:
    from kotopa.config import load_experiment_seeds

    mlm_seed, _ = load_experiment_seeds(experiments_config)
    if len(grid) != MAIN_DESIGN_POINT_COUNT:
        raise ValueError(
            f"Main grid must contain {MAIN_DESIGN_POINT_COUNT} design points, found {len(grid)}"
        )
    rows: list[dict[str, Any]] = []
    for exp in grid.to_dict("records"):
        name = str(exp["name"])
        output_dir = drive_safe_path(root, "mlm", seeded_name(name, mlm_seed))
        rows.append(
            {
                "name": name,
                "vocab_size": int(exp["vocab_size"]),
                "seed": mlm_seed,
                "session_id": new_session_id(name, mlm_seed),
                "train_file": str(train_file),
                "valid_file": str(valid_file) if valid_file else None,
                "tokenizer_path": str(Path(tokenizer_dir) / name),
                "output_dir": str(output_dir),
                "resume_from_checkpoint": None,
            }
        )
    return {"stage": "mlm", "rows": rows}


def _rebase_mlm_manifest_paths(
    payload: dict[str, Any],
    *,
    root: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    train_file: str | Path | None = None,
    valid_file: str | Path | None = None,
) -> None:
    for row in payload["rows"]:
        name = str(row["name"])
        if root is not None:
            row["output_dir"] = str(
                drive_safe_path(root, "mlm", seeded_name(name, int(row["seed"])))
            )
        if tokenizer_dir is not None:
            row["tokenizer_path"] = str(Path(tokenizer_dir) / name)
        if train_file is not None:
            row["train_file"] = str(train_file)
        if valid_file is not None:
            row["valid_file"] = str(valid_file)


def main() -> None:
    from kotopa.config import read_grid

    args = parse_args()
    manifest_path = Path(args.manifest)
    root_override = args.drive_root if args.drive_root is not None else args.root
    if manifest_path.exists():
        payload = load_run_manifest(
            manifest_path,
            expected_stage="mlm",
            experiments_config=args.experiments_config,
        )
        if any(
            value is not None
            for value in (
                root_override,
                args.tokenizer_dir,
                args.train_file,
                args.valid_file,
            )
        ):
            _rebase_mlm_manifest_paths(
                payload,
                root=root_override,
                tokenizer_dir=args.tokenizer_dir,
                train_file=args.train_file,
                valid_file=args.valid_file,
            )
            write_run_manifest(
                manifest_path,
                payload,
                experiments_config=args.experiments_config,
            )
    else:
        grid = read_grid(args.grid)
        payload = build_mlm_manifest(
            grid=grid,
            root=root_override or "artifacts/models",
            tokenizer_dir=args.tokenizer_dir or "artifacts/tokenizers",
            train_file=args.train_file or "data/processed/corpus.min_sanitized.txt",
            valid_file=args.valid_file or "data/processed/valid.min_sanitized.txt",
            experiments_config=args.experiments_config,
        )
        write_run_manifest(
            manifest_path,
            payload,
            experiments_config=args.experiments_config,
        )

    rows = pd.DataFrame(payload["rows"])
    if len(rows) != MAIN_DESIGN_POINT_COUNT:
        raise ValueError(
            f"Main manifest must contain {MAIN_DESIGN_POINT_COUNT} rows, found {len(rows)}"
        )
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(out, index=False)
        print(f"saved MLM plan: {out} ({len(rows)} rows)")
    elif args.dry_run:
        print(rows.to_csv(index=False), end="")
    else:
        raise SystemExit("Execution is manifest-driven through scripts/train_mlm.py; pass --dry-run")


if __name__ == "__main__":
    main()
