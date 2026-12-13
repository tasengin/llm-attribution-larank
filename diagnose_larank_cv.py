"""Train-only internal 5-fold stratified CV for LaRank budget/hyperparameter validation.

Takes the dedicated development split (seed 0 by default), discards its test
split completely (never encodes or evaluates on test_df), and runs stratified
K-fold CV strictly inside train_df (n = 8,330). Supports --fold for parallel
cluster execution.

Usage:
  python3 diagnose_larank_cv.py --data-dir data --checkpoint checkpoints/siamese.pth \
      --training-log checkpoints/training_log.json --seed 0 --n-splits 5 --fold 0
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoTokenizer

from baselines import BASELINE_NAMES, make_baseline, multiclass_metrics
from checkpoint_loader import load_siamese
from data import (
    CLASSES,
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCES,
    load_labeled_corpus,
    random_split,
    subsample_balanced_multiclass,
)
from embeddings import encode_texts_to_features
from larank import LaRankMulticlass

LARANK_CONFIGS = [
    (5, 1.0, 1e-4),
    (20, 1.0, 1e-4),
    (5, 5.0, 1e-4),
    (5, 0.1, 1e-4),
    (20, 5.0, 1e-4),
    (20, 1.0, 1e-3),
]


def fit_larank(Xtr, ytr, C, tau, seed, n_epochs):
    solver = LaRankMulticlass(dim=Xtr.shape[1], C=C, tau=tau, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(ytr)
    for _ in range(n_epochs):
        for idx in rng.permutation(n):
            solver.add(Xtr[idx], int(ytr[idx]), x_id=int(idx))
    return solver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--training-log", default=None)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--seed", type=int, default=0,
                    help="Dedicated development seed (excluded from all evaluation tables).")
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--fold", type=int, default=None,
                    help="Run only this 0-indexed CV fold (for array parallelism).")
    ap.add_argument("--output-dir", default="results_validation")
    args = ap.parse_args()

    df = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    df = subsample_balanced_multiclass(df, 1700, seed=args.seed)
    train_df, _discarded_test_df = random_split(df, test_frac=0.3, seed=args.seed)
    del _discarded_test_df
    print(f"dev_seed={args.seed} train_only={len(train_df)} (test split discarded untouched)", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_siamese(args.checkpoint, args.training_log, args.model_name, 0.15, device)
    tokenizer = AutoTokenizer.from_pretrained(meta["model_name"])
    X = encode_texts_to_features(model, tokenizer, train_df["text"].tolist(), device, 256, 256, desc="train_only").numpy()
    y = train_df["class_id"].to_numpy()
    n_classes = len(CLASSES)

    skf = StratifiedKFold(n_splits=args.n_splits, shuffle=True, random_state=args.seed)
    splits = list(skf.split(X, y))
    folds = [args.fold] if args.fold is not None else list(range(args.n_splits))

    rows = []
    for fidx in folds:
        tr_idx, va_idx = splits[fidx]
        Xtr, ytr = X[tr_idx], y[tr_idx]
        Xva, yva = X[va_idx], y[va_idx]
        print(f"\n=== fold {fidx}/{args.n_splits} (sub-train={len(ytr)}, val={len(yva)}) ===", flush=True)

        for name in BASELINE_NAMES:
            t0 = time.time()
            bl = make_baseline(name, C=1.0, seed=args.seed + fidx).fit(Xtr, ytr)
            m = multiclass_metrics(yva, bl.predict(Xva), n_classes)
            dt = time.time() - t0
            rows.append({
                "dev_seed": args.seed, "fold": fidx, "model": name,
                "epochs": np.nan, "C": 1.0, "tau": np.nan,
                "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                "nsv": np.nan, "fit_s": dt,
            })
            print(f"  {name:12s}: acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} ({dt:.1f}s)", flush=True)

        for n_epochs, C, tau in LARANK_CONFIGS:
            t0 = time.time()
            solver = fit_larank(Xtr, ytr, C=C, tau=tau, seed=args.seed + fidx, n_epochs=n_epochs)
            pred = np.array([solver.predict(x) for x in Xva], dtype=int)
            m = multiclass_metrics(yva, pred, n_classes)
            dt = time.time() - t0
            rows.append({
                "dev_seed": args.seed, "fold": fidx, "model": "larank",
                "epochs": n_epochs, "C": C, "tau": tau,
                "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                "nsv": solver.get_nsv(), "fit_s": dt,
            })
            print(
                f"  larank ep={n_epochs:2d} C={C:3.1f} tau={tau:.0e}: "
                f"acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} nsv={solver.get_nsv()} ({dt:.1f}s)",
                flush=True,
            )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sfx = f"_fold{args.fold}" if args.fold is not None else ""
    out_path = out_dir / f"dev_seed{args.seed}_5fold{sfx}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
