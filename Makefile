.PHONY: prepare-corpus grid train-tokenizers intrinsic mlm-manifest downstream-manifest downstream results test

prepare-corpus:
	python scripts/prepare_corpus_hf.py

grid:
	kotopa make-grid --config configs/experiments.yaml --out results/experiment_grid.csv

train-tokenizers:
	kotopa train-tokenizers --grid results/experiment_grid.csv --corpus data/processed/tokenizer_subsets/tokenizer_train_10pct.min_sanitized.txt --out-dir artifacts/tokenizers

intrinsic:
	kotopa intrinsic --grid results/experiment_grid.csv --corpus data/processed/valid.min_sanitized.txt --tokenizer-dir artifacts/tokenizers --out results/phase1_intrinsic.csv

mlm-manifest:
	python scripts/run_mlm_grid.py --manifest results/manifests/mlm-main.json --out results/manifests/mlm-main.csv

downstream-manifest:
	python scripts/run_downstream_grid.py --manifest results/manifests/downstream-main.json --dry-run --summary-out results/manifests/downstream-main.csv

downstream:
	python scripts/run_downstream_grid.py --manifest results/manifests/downstream-main.json --skip-existing

results:
	python scripts/build_results.py

test:
	python -m pytest -q
