from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--train-file", default=None)
    p.add_argument("--valid-file", default=None)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--config", default="configs/model_bert_medium.yaml")
    p.add_argument("--experiments-config", default="configs/experiments.yaml")
    p.add_argument("--strategy", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--manifest", default=None)
    p.add_argument("--name", default=None)
    p.add_argument(
        "--mapped-dataset-dir",
        default=None,
        help="Directory created by prepare_mapped_datasets.py.",
    )
    p.add_argument(
        "--resume-from-checkpoint",
        default=None,
        help="Path to a Trainer checkpoint directory, for example output/checkpoint-90000.",
    )
    return p.parse_args()


def _manifest_path_value(manifest_entry, name, override):
    if override is not None or manifest_entry is None:
        return override
    return manifest_entry.get(name)


if __name__ == "__main__":
    args = parse_args()
    from kotopa.config import load_experiment_seeds
    from kotopa.training.mlm import load_run_manifest, manifest_row, train_mlm_from_scratch

    mlm_seed, _ = load_experiment_seeds(args.experiments_config)

    manifest_entry = None
    if args.manifest:
        if not args.name:
            raise SystemExit("--name is required with --manifest")
        manifest_entry = manifest_row(
            load_run_manifest(
                args.manifest,
                expected_stage="mlm",
                experiments_config=args.experiments_config,
            ),
            args.name,
        )
    elif not all((args.train_file, args.tokenizer, args.output_dir)):
        raise SystemExit(
            "--train-file, --tokenizer, and --output-dir are required without --manifest"
        )

    def selected(name, fallback=None, *, required=False):
        if manifest_entry is None:
            return fallback
        if required:
            return manifest_entry[name]
        return manifest_entry.get(name, fallback)

    resume_from_checkpoint = args.resume_from_checkpoint
    if manifest_entry is not None and not resume_from_checkpoint:
        resume_from_checkpoint = manifest_entry.get("resume_from_checkpoint")

    train_mlm_from_scratch(
        train_file=_manifest_path_value(manifest_entry, "train_file", args.train_file),
        valid_file=_manifest_path_value(manifest_entry, "valid_file", args.valid_file),
        tokenizer_path=_manifest_path_value(
            manifest_entry, "tokenizer_path", args.tokenizer
        ),
        output_dir=_manifest_path_value(manifest_entry, "output_dir", args.output_dir),
        config_path=args.config,
        experiments_config=args.experiments_config,
        strategy_name=selected("strategy_name", args.strategy),
        seed=int(
            selected(
                "seed",
                args.seed if args.seed is not None else mlm_seed,
                required=True,
            )
        ),
        resume_from_checkpoint=resume_from_checkpoint,
        name=selected("name", args.name, required=True),
        session_id=selected("session_id", None, required=True),
        manifest_path=args.manifest,
        mapped_dataset_dir=selected("mapped_dataset_dir", args.mapped_dataset_dir),
    )
