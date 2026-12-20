# An Empirical Study of Morpheme Types in Korean Subword Tokenization

**Sang-Min Kim, Ye-Ram Lee, and Young-Je Lee ** · HCLT 2026

[https://koreascience.kr/article/CFKO202630150430755.view](https://koreascience.kr/article/CFKO202630150430755.view)

This repository contains the experiment code for our study of morpheme types in Korean subword tokenization. We compare four BPE tokenization strategies that preserve different sets of morpheme boundaries, using vocabularies of 32K and 64K. We evaluate each strategy on five Korean NLP tasks and measure fertility, the number of subword tokens per original *eojeol*.

## Installation

Use Python 3.10 or later. Install the package and the MeCab-ko dependencies from the repository root:

```bash
python -m pip install -e ".[morph]"
```

Use a CUDA-enabled PyTorch environment for pre-training and fine-tuning. The paper experiments were run on a single NVIDIA A100 40 GB GPU.

## Tokenization Strategies

| Strategy | Boundaries preserved before BPE training |
| --- | --- |
| B0 | Original whitespace only |
| B1 | B0 + boundaries associated with Korean particles (*josa*) and endings (*eomi*) |
| B2 | B1 + affix boundaries |
| B3 | All boundaries identified by MeCab-ko, including lexical morpheme boundaries |

MeCab-ko provides surface forms and POS tags. We insert whitespace at the selected boundaries so BPE merges cannot cross them. We use the same BPE training settings across strategies, apart from the boundary policy and vocabulary size.

## Experiments

### Datasets

We use [KOREAN-WEBTEXT](https://huggingface.co/datasets/HAERAE-HUB/KOREAN-WEBTEXT) for tokenizer training and masked language modeling. We hold out 1% of the corpus for fertility evaluation. For tokenizer training, we draw a separate 10% sample from the training split, stratified by source and token-count range.

```bash
python scripts/prepare_corpus_hf.py
kotopa make-grid --config configs/experiments.yaml --out results/experiment_grid.csv
kotopa train-tokenizers --grid results/experiment_grid.csv --corpus data/processed/tokenizer_subsets/tokenizer_train_10pct.min_sanitized.txt --out-dir artifacts/tokenizers
```

### Pre-training

Pre-train one BERT-medium model per tokenizer for 100,000 masked language modeling steps. The model and training settings are in `configs/model_bert_medium.yaml`.

```bash
python scripts/run_mlm_grid.py --manifest results/manifests/mlm-main.json --out results/manifests/mlm-main.csv
python scripts/prepare_mapped_datasets.py
python scripts/train_mlm.py --manifest results/manifests/mlm-main.json --name b0-32k --mapped-dataset-dir artifacts/mapped_datasets
```

The last command trains one model. Repeat it for each `name` in the manifest CSV.

### Evaluation

We fine-tune each model with five seeds (`0, 7, 17, 42, 119`). We report accuracy for KorNLI, NSMC, and PAWS-X-ko, Pearson correlation for KLUE-STS, and F1 for NAVER NER. Task settings and data splits are specified in `configs/downstream.yaml`.

```bash
python scripts/run_downstream_grid.py --manifest results/manifests/downstream-main.json --skip-existing
kotopa intrinsic --grid results/experiment_grid.csv --corpus data/processed/valid.min_sanitized.txt --tokenizer-dir artifacts/tokenizers --out results/phase1_intrinsic.csv
```

Fertility is the total number of generated subword tokens divided by the total number of whitespace-delimited *eojeol* in the original held-out text. The denominator is counted before morphological splitting.

## Results

The table below summarizes the five-task mean and fertility reported in Tables 3 and 4 of the paper. See Table 2 for per-task means and standard deviations.

| Vocabulary | Strategy | Mean score (± SD) | Fertility |
| --- | --- | ---: | ---: |
| 32K | B0 | 77.73 ± 0.18 | 1.812 |
| 32K | B1 | 78.66 ± 0.17 | 2.219 |
| 32K | B2 | 79.02 ± 0.22 | 2.262 |
| 32K | B3 | 79.14 ± 0.35 | 2.327 |
| 64K | B0 | 78.09 ± 0.23 | 1.573 |
| 64K | B1 | 78.60 ± 0.24 | 2.060 |
| 64K | B2 | 78.76 ± 0.20 | 2.121 |
| 64K | B3 | 79.52 ± 0.09 | 2.223 |

Adding particle and ending boundaries yielded the largest increase in fertility at both vocabulary sizes and the largest mean score gain at 32K. At 64K, the largest mean score gain came from moving from B2 to B3.

**[Figure 1: Frequency of newly preserved boundaries](https://koreascience.kr/article/CFKO202630150430755.pdf#page=4).** `experiment/measure_boundary_frequency.py` computes counts per 100 original *eojeol* for the held-out corpus and downstream data.

![Figure 1: Frequency of newly preserved morpheme boundaries per 100 original eojeol](figures/figure-1-boundary-frequency.jpg)

**[Figure 2: POS distribution of tokens added at 64K](https://koreascience.kr/article/CFKO202630150430755.pdf#page=5).** `experiment/analyze_vocab_composition.py --write-token-details` exports the 64K-minus-32K vocabulary differences. Figure 2 uses tokens added under B3.

![Figure 2: POS distribution of tokens added when increasing the B3 vocabulary from 32K to 64K](figures/figure-2-added-vocabulary-pos.jpg)

## Citation

```bibtex
@inproceedings{kim-etal-2026-morpheme-types,
  title     = {An Empirical Study of Morpheme Types in Korean Subword Tokenization},
  author    = {Kim, Sang-Min and Lee, Ye-Ram and Lee, Young-Je},
  booktitle = {Proceedings of the 2026 Annual Conference on Human and Language Technology},
  year      = {2026},
  pages     = {367--372},
  url       = {https://koreascience.kr/article/CFKO202630150430755.view}
}
```
