from __future__ import annotations

from pathlib import Path

import pandas as pd

from kotopa.io import load_yaml


def load_experiment_seeds(
    config_path: str | Path = "configs/experiments.yaml",
) -> tuple[int, tuple[int, ...]]:
    cfg = load_yaml(config_path)
    seeds = cfg.get("seeds")
    if not isinstance(seeds, dict):
        raise ValueError(f"Experiment config is missing a seeds mapping: {config_path}")
    if "mlm" not in seeds:
        raise ValueError(f"Experiment config is missing seeds.mlm: {config_path}")
    mlm_seed = int(seeds["mlm"])

    downstream_values = seeds.get("downstream")
    if not isinstance(downstream_values, list) or not downstream_values:
        raise ValueError(
            f"Experiment config seeds.downstream must be a non-empty list: {config_path}"
        )
    downstream_seeds = tuple(int(seed) for seed in downstream_values)
    if len(downstream_seeds) != len(set(downstream_seeds)):
        raise ValueError(
            f"Experiment config seeds.downstream contains duplicates: {config_path}"
        )
    return mlm_seed, downstream_seeds


def make_experiment_grid(config_path: str | Path) -> pd.DataFrame:
    cfg = load_yaml(config_path)
    policies = cfg["boundary_policies"]
    rows: list[dict[str, object]] = []

    for design in cfg["design_points"]:
        policy_name = str(design["policy"])
        if policy_name not in policies:
            raise ValueError(f"Unknown boundary policy: {policy_name}")
        for vocab_size in design["vocab_sizes"]:
            vocab_size = int(vocab_size)
            vocab_slug = f"{vocab_size // 1000}k"
            rows.append(
                {
                    "name": f"{policy_name}-{vocab_slug}",
                    "vocab_size": vocab_size,
                }
            )
    return pd.DataFrame(rows)


def read_grid(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"name", "vocab_size"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Grid file is missing columns: {sorted(missing)}")
    return df
