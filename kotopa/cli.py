from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer

from kotopa.config import make_experiment_grid, read_grid

app = typer.Typer(no_args_is_help=True)


@app.command("make-grid")
def make_grid(
    config: Path = typer.Option(..., "--config", help="Path to experiments.yaml"),
    out: Path = typer.Option(..., "--out", help="Output CSV path"),
):
    df = make_experiment_grid(config)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {out} ({len(df)} experiments)")

@app.command("train-tokenizers")
def train_tokenizers(
    grid: Path = typer.Option(..., "--grid"),
    corpus: Path = typer.Option(..., "--corpus"),
    out_dir: Path = typer.Option(..., "--out-dir"),
    cache_dir: Path = typer.Option(Path("artifacts/pretokenized_corpora"), "--cache-dir"),
    experiments_config: Path = typer.Option(
        Path("configs/experiments.yaml"), "--experiments-config"
    ),
    overwrite: bool = typer.Option(False, "--overwrite"),
):
    from kotopa.tokenization.builders import train_from_grid

    df = read_grid(grid)
    logs = train_from_grid(
        df,
        corpus,
        out_dir,
        experiments_config=experiments_config,
        overwrite=overwrite,
        cache_dir=cache_dir,
    )
    log_df = pd.DataFrame(logs)
    log_path = out_dir / "train_log.csv"
    log_df.to_csv(log_path, index=False)
    print(f"done {len(logs)} tokenizers. log={log_path}")

@app.command("intrinsic")
def intrinsic(
    grid: Path = typer.Option(..., "--grid"),
    corpus: Path = typer.Option(
        ...,
        "--corpus",
        help="Held-out raw-text corpus; original whitespace defines eojeols",
    ),
    tokenizer_dir: Path = typer.Option(..., "--tokenizer-dir"),
    out: Path = typer.Option(..., "--out"),
    sample_size: int | None = typer.Option(None, "--sample-size"),
    experiments_config: Path = typer.Option(Path("configs/experiments.yaml"), "--experiments-config"),
):
    from kotopa.intrinsic import run_intrinsic_grid

    df = read_grid(grid)
    result = run_intrinsic_grid(
        df,
        tokenizer_dir=tokenizer_dir,
        corpus_path=corpus,
        out_path=out,
        sample_size=sample_size,
        experiments_config=experiments_config,
    )
    print(f"saved {out} ({len(result)} rows)")


if __name__ == "__main__":
    app()
