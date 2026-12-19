from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


ID_COLS = ["name", "vocab_size"]
LATENCY_CONDITION_COLS = [
    "checkpoint_seed",
    "device",
    "gpu_name",
    "precision",
    "batch_size",
    "max_length",
    "padding_strategy",
    "warmup",
    "repeat",
    "sample_seed",
]
TASK_SAMPLE_COLS = ["dataset_split", "dataset_revision", "sample_size"]


def parse_args():
    p = argparse.ArgumentParser(description="Build the merged result table and task plots.")
    p.add_argument("--intrinsic", default="results/phase1_intrinsic.csv")
    p.add_argument("--downstream", default="results/downstream")
    p.add_argument("--latency-dir", default="results/latency")
    p.add_argument("--out", default="results/final/benchmark_results.csv")
    p.add_argument("--plot-dir")
    return p.parse_args()


def read_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def read_downstream(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.is_file():
        return pd.read_csv(path)
    if not path.exists():
        return pd.DataFrame()

    seed_files = sorted(path.glob("summary-*.csv"))
    if seed_files:
        return pd.concat((pd.read_csv(file) for file in seed_files), ignore_index=True)
    return read_csv(path / "summary.csv")


def read_latency_dir(path: str | Path) -> pd.DataFrame:
    rows = []
    root = Path(path)
    if not root.exists():
        return pd.DataFrame()
    for file in sorted(root.rglob("*.json")):
        metrics = json.loads(file.read_text("utf-8"))
        if metrics.get("measurement_target") != "downstream":
            continue
        required = {
            "name",
            "task",
            "latency_kind",
            "end_to_end_latency_p50_ms",
            "end_to_end_latency_p95_ms",
            "mean_end_to_end_latency_ms_per_text",
            *LATENCY_CONDITION_COLS,
            "dataset_split",
            "sample_size",
        }
        missing = sorted(key for key in required if metrics.get(key) is None)
        if "dataset_revision" not in metrics:
            missing.append("dataset_revision")
        if missing:
            raise ValueError(f"Latency result {file} is missing fields: {missing}")
        rows.append(
            {
                "name": metrics.get("name"),
                "task": metrics.get("task"),
                **{key: metrics.get(key) for key in LATENCY_CONDITION_COLS},
                **{key: metrics.get(key) for key in TASK_SAMPLE_COLS},
                "latency_kind": metrics.get("latency_kind"),
                "end_to_end_latency_p50_ms": metrics.get("end_to_end_latency_p50_ms"),
                "end_to_end_latency_p95_ms": metrics.get("end_to_end_latency_p95_ms"),
                "mean_end_to_end_latency_ms_per_text": metrics.get(
                    "mean_end_to_end_latency_ms_per_text"
                ),
            }
        )
    latency = pd.DataFrame(rows)
    if latency.empty:
        return latency
    if not latency["latency_kind"].eq("end_to_end").all():
        raise ValueError("Latency results must all use latency_kind=end_to_end")
    if not latency["batch_size"].eq(1).all() or not latency["max_length"].eq(128).all():
        raise ValueError("Latency results must all use batch_size=1 and max_length=128")
    for column in LATENCY_CONDITION_COLS:
        values = latency[column].drop_duplicates().tolist()
        if len(values) != 1:
            raise ValueError(f"Latency conditions differ for {column}: {values}")
    for task, rows_for_task in latency.groupby("task", dropna=False):
        for column in TASK_SAMPLE_COLS:
            values = rows_for_task[column].drop_duplicates().tolist()
            if len(values) != 1:
                raise ValueError(
                    f"Latency sample conditions differ for task={task}, {column}: {values}"
                )
    duplicated = latency.duplicated(["name", "task"], keep=False)
    if duplicated.any():
        pairs = latency.loc[duplicated, ["name", "task"]].drop_duplicates().to_dict("records")
        raise ValueError(f"Duplicate latency results: {pairs}")
    return latency[
        [
            "name",
            "task",
            "end_to_end_latency_p50_ms",
            "end_to_end_latency_p95_ms",
        ]
    ]


def merge(
    intrinsic: pd.DataFrame,
    downstream: pd.DataFrame,
    latency: pd.DataFrame,
) -> pd.DataFrame:
    if downstream.empty:
        base = intrinsic[[col for col in ID_COLS if col in intrinsic.columns]].drop_duplicates()
    else:
        required = ["name", "task", "seed", "score"]
        missing = set(required) - set(downstream.columns)
        if missing:
            raise ValueError(f"Downstream summary is missing columns: {sorted(missing)}")
        selected = downstream[required].copy()
        duplicated = selected.duplicated(["name", "task", "seed"], keep=False)
        if duplicated.any():
            rows = selected.loc[duplicated, ["name", "task", "seed"]].to_dict("records")
            raise ValueError(f"Duplicate downstream seed results: {rows}")

        expected_seeds = frozenset(selected["seed"].drop_duplicates())
        seed_sets = selected.groupby(["name", "task"])["seed"].agg(frozenset)
        incomplete = seed_sets[seed_sets.ne(expected_seeds)]
        if not incomplete.empty:
            groups = [
                {"name": name, "task": task, "seeds": sorted(seeds)}
                for (name, task), seeds in incomplete.items()
            ]
            raise ValueError(
                f"Downstream groups must use the same seed set {sorted(expected_seeds)}: "
                f"{groups}"
            )

        base = selected.groupby(["name", "task"], as_index=False).agg(
            score_mean=("score", "mean"),
            score_std=("score", "std"),
            seed_count=("seed", "nunique"),
        )

    keep_intrinsic = [
        col for col in intrinsic.columns if col in set(ID_COLS + ["fertility"])
    ]
    if keep_intrinsic:
        required = {"name", "fertility"}
        missing = required - set(keep_intrinsic)
        if missing:
            raise ValueError(f"Intrinsic results are missing columns: {sorted(missing)}")
        small = intrinsic[keep_intrinsic]
        duplicated = small.duplicated("name", keep=False)
        if duplicated.any():
            names = sorted(small.loc[duplicated, "name"].unique())
            raise ValueError(f"Duplicate intrinsic results: {names}")
        base = base.merge(
            small.drop(
                columns=[
                    col
                    for col in small.columns
                    if col in base.columns and col != "name"
                ]
            ),
            on="name",
            how="left",
            validate="many_to_one",
        )
    if not latency.empty:
        join_cols = [col for col in ["name", "task"] if col in base.columns]
        base = base.merge(
            latency,
            on=join_cols or ["name"],
            how="left",
            validate="many_to_one",
        )
    return base


def _plot_task_panels(df: pd.DataFrame, x: str, xlabel: str, out_path: Path) -> bool:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    required = {"name", "task", "score_mean", x}
    if not required.issubset(df.columns):
        return False
    plot_df = df.dropna(subset=list(required)).copy()
    if plot_df.empty:
        return False
    tasks = list(dict.fromkeys(plot_df["task"]))
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.5))
    axes = axes.ravel()
    names = list(dict.fromkeys(plot_df["name"]))
    colors = {name: plt.cm.tab10(i % 10) for i, name in enumerate(names)}

    for index, task in enumerate(tasks):
        ax = axes[index]
        task_df = plot_df[plot_df["task"].eq(task)]
        points = task_df.groupby("name", as_index=False).agg(
            x_value=(x, "median"),
            score_mean=("score_mean", "first"),
            score_std=("score_std", "first"),
            vocab_size=("vocab_size", "first") if "vocab_size" in task_df else ("name", "size"),
        )
        for _, point in points.iterrows():
            marker = "s" if point["vocab_size"] == 64000 else "o"
            ax.errorbar(
                point["x_value"],
                point["score_mean"],
                yerr=0.0 if pd.isna(point["score_std"]) else point["score_std"],
                fmt=marker,
                color=colors[point["name"]],
                capsize=3,
                label=point["name"] if index == 0 else None,
            )
        ax.set_title(str(task))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean downstream score")
        ax.grid(alpha=0.2)

    for ax in axes[len(tasks) :]:
        ax.remove()
    handles, labels = axes[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return True


def plot_relationships(df: pd.DataFrame, plot_dir: str | Path) -> list[Path]:
    plot_dir = Path(plot_dir)
    outputs = []
    fertility_path = plot_dir / "performance_per_fertility.png"
    if _plot_task_panels(
        df,
        "fertility",
        "Fertility (tokens per original eojeol)",
        fertility_path,
    ):
        outputs.append(fertility_path)

    latency_path = plot_dir / "performance_per_latency.png"
    if _plot_task_panels(
        df,
        "end_to_end_latency_p50_ms",
        "End-to-end latency p50 [ms/request]",
        latency_path,
    ):
        outputs.append(latency_path)
    return outputs


def main() -> None:
    args = parse_args()
    out = merge(
        read_csv(args.intrinsic),
        read_downstream(args.downstream),
        read_latency_dir(args.latency_dir),
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    plots = plot_relationships(out, args.plot_dir or path.parent)
    print(f"saved {path} ({len(out)} rows); plots={', '.join(map(str, plots)) or 'none'}")


if __name__ == "__main__":
    main()
