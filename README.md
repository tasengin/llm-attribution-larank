# Online and Active Multiclass Kernel Learning for LLM-Generator Attribution

Official code and reproducibility archive for:

> **Which Model Wrote This? Online and Active Multiclass Kernel Learning for LLM-Generator Attribution**  
> Engin Tas (Afyon Kocatepe University)

This repository provides a self-contained implementation of the linear-base multiclass **LaRank** solver (`larank.py`), all experiment drivers for seven-way LLM-generator attribution and pairwise same-generator verification, archived per-run result tables, and scripts that reproduce every reported statistic and figure directly from the raw CSV outputs.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `larank.py` | NumPy-only online/active multiclass Crammer–Singer LaRank solver (`LaRankMulticlass`). |
| `data_utils.py`, `data.py` | Corpus loading, column normalization, stratified in-domain splits, and leave-one-topic-out splits. |
| `siamese_model.py`, `checkpoint_loader.py`, `embeddings.py` | Siamese transformer architecture and batched frozen-embedding extraction. |
| `pairwise_maps.py` | Explicit linear-base pairwise kernel feature maps: symmetric TPPK ($\varphi_+$) and antisymmetric MLPK ($\varphi_-$). |
| `baselines.py` | Multiclass batch baselines (`linear_svm`, `svm_cs`, `rbf_svm`, `logistic`, `knn`). |
| `diagnose_larank_cv.py` | Train-only 5-fold stratified CV on the dedicated development split (`seed 0`, test split discarded). |
| `run_experiment.py` | Seven-way attribution on general-purpose frozen embeddings (`results_full/`, `results_full_5epoch_undertrained/`, `results_full_v2/`). |
| `run_experiment_finetuned.py` | Leak-free per-split BERT fine-tuning and seven-way attribution (`results_finetuned/`, `results_finetuned_v2/`). |
| `active_learning.py` | Pool-based Crammer–Singer margin acquisition vs. random acquisition (`results_active/`). |
| `streaming.py` | Incremental generator-arrival streaming vs. full batch refitting (`results_streaming/`). |
| `stylometry_baseline.py` | CPU-only TF-IDF (word/char) and classical stylometry baselines (`results_stylometry/`). |
| `pairwise_larank.py` | Pairwise same-generator verification under TPPK and MLPK (`results_pairwise/`). |
| `control_pairwise.py` | Matched raw/standardized/max-iteration/logistic-regression pairwise controls (`results_control/`). |
| `paper_stats.py` | Single source of truth computing all reported numbers and statistical tests into `figures/numbers.json`. |
| `figstyle.py`, `make_figures.py` | Generates all publication figures (`figures/*.pdf`, `figures/*.png`). |
| `tests/` | Unit tests for split isolation, LaRank dual invariants, and pairwise kernel identities. |
| `results_*/` | Raw per-run CSV result files supporting every table and figure in the paper. |

---

## Quick Reproduction (Statistics, Figures, and Unit Tests)

All summary statistics, hypothesis tests, and figures can be regenerated in seconds on CPU directly from the archived `results_*/` files without downloading the corpus or running GPU training:

```bash
pip install -r requirements.txt

# 1. Run unit tests (data splits, LaRank dual invariants, TPPK/MLPK identities)
pytest tests/ -v

# 2. Recompute every reported scalar and statistical test -> figures/numbers.json
python3 paper_stats.py

# 3. Regenerate all data-driven figures -> figures/*.pdf and figures/*.png
python3 make_figures.py
```

### Strict Development / Evaluation Separation

`paper_stats.py` enforces strict separation between development and evaluation seeds via explicit assertions (`0 not in present`):
- **Development validation:** `seed 0` only (`results_validation/dev_seed0_5fold_fold{0..4}.csv`, train-only 5-fold stratified CV; test split discarded).
- **Multiclass, active learning, streaming, stylometry:** evaluation `seeds 1–5` (in-domain: 5 runs; cross-topic: 6 topics × 5 seeds = 30 runs).
- **Pairwise verification and preprocessing controls:** evaluation `seeds 1–10` (10 runs per kernel/condition).

---

## Re-Running Experiments from Raw Data

### 1. Corpus
Download the public DAIGT essay corpus files (`train_v4_drcat_01.csv` and `daigt_magic_generations.csv`) from the Kaggle *LLM - Detect AI Generated Text* / DAIGT release and place them under `data/` (or pass `--data-dir /path/to/data`).

### 2. Example Commands

```bash
# Train-only 5-fold CV budget/hyperparameter selection on development seed 0
python3 diagnose_larank_cv.py \
    --data-dir data --checkpoint checkpoints/siamese.pth \
    --training-log checkpoints/training_log.json --seed 0 --n-splits 5

# General-purpose embeddings (20-epoch tuned budget, evaluation seed 1)
python3 run_experiment.py \
    --data-dir data --checkpoint checkpoints/siamese.pth \
    --training-log checkpoints/training_log.json \
    --split random --seed 1 --larank-epochs 20 --C 1.0 --tau 1e-3

# Leak-free task-specific BERT fine-tuning (cross-topic split, evaluation seed 1)
python3 run_experiment_finetuned.py \
    --data-dir data --split leave_topic_out \
    --holdout-domain "Driverless cars" --seed 1 --cache-embeddings embcache_ft

# Pool-based active learning on cached fine-tuned embeddings (evaluation seed 1)
python3 active_learning.py \
    --data-dir data --cache-dir embcache_ft --repr ft --seed-only 1

# Encoder-free TF-IDF and stylometry baselines (CPU-only, evaluation seed 1)
python3 stylometry_baseline.py --data-dir data --seed-only 1

# Incremental generator-arrival streaming (evaluation seed 1)
python3 streaming.py \
    --data-dir data --checkpoint checkpoints/siamese.pth \
    --training-log checkpoints/training_log.json --seed 1

# Pairwise same-generator verification (TPPK and MLPK, evaluation seed 1)
python3 pairwise_larank.py \
    --data-dir data --checkpoint checkpoints/siamese.pth \
    --training-log checkpoints/training_log.json --pmap tppk --seed 1 --larank-epochs 15

# Matched pairwise preprocessing control (evaluation seed 1)
python3 control_pairwise.py \
    --data-dir data --checkpoint checkpoints/siamese.pth \
    --training-log checkpoints/training_log.json --pmap tppk --seed 1
```

---

## Environment

All reported experiments were executed with Python 3.10, PyTorch 2.1.0+cu118, `transformers` 4.35.2, scikit-learn 1.3.2, and NumPy 1.26.2.

## License

Released under the [MIT License](LICENSE).
