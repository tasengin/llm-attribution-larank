"""Multiclass LLM-generator attribution driver on frozen general-purpose embeddings.

Evaluates LaRankMulticlass alongside batch baselines on a single
(split, holdout, seed) configuration and writes results.csv.

Usage:
  python3 run_experiment.py --data-dir data --checkpoint checkpoints/siamese.pth \
      --training-log checkpoints/training_log.json --split random --seed 1
  python3 run_experiment.py --data-dir data --checkpoint checkpoints/siamese.pth \
      --split leave_topic_out --holdout-domain "Driverless cars" --seed 1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer

from baselines import BASELINE_NAMES, make_baseline, multiclass_metrics
from checkpoint_loader import load_siamese
from data import (
    CLASSES,
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCES,
    leave_topic_out_split,
    load_labeled_corpus,
    random_split,
    subsample_balanced_multiclass,
)
from embeddings import encode_texts_to_features
from larank import LaRankMulticlass


def encode_corpus(model, tokenizer, device, texts, desc, max_length=256, batch_size=256):
    return encode_texts_to_features(model, tokenizer, texts, device, max_length, batch_size, desc=desc).numpy()


def _encode_cached(model, tokenizer, device, train_df, test_df, args, holdout_tag):
    """Encode documents, reusing cached NumPy arrays when available."""
    if not args.cache_embeddings:
        return (
            encode_corpus(model, tokenizer, device, train_df["text"].tolist(), "encode train"),
            encode_corpus(model, tokenizer, device, test_df["text"].tolist(), "encode test"),
        )
    tag = f"{args.split}_{holdout_tag.replace(' ', '_').replace('?', '')}_seed{args.seed}"
    cache_dir = Path(args.cache_embeddings)
    cache_dir.mkdir(parents=True, exist_ok=True)
    ftr, fte = cache_dir / f"{tag}_Xtr.npy", cache_dir / f"{tag}_Xte.npy"
    if ftr.is_file() and fte.is_file():
        print(f"  [cache hit] {tag}", flush=True)
        return np.load(ftr), np.load(fte)
    Xtr = encode_corpus(model, tokenizer, device, train_df["text"].tolist(), "encode train")
    Xte = encode_corpus(model, tokenizer, device, test_df["text"].tolist(), "encode test")
    np.save(ftr, Xtr)
    np.save(fte, Xte)
    return Xtr, Xte


def fit_larank(Xtr, ytr, C, tau, seed, n_epochs):
    solver = LaRankMulticlass(dim=Xtr.shape[1], C=C, tau=tau, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(ytr)
    for _ in range(n_epochs):
        for idx in rng.permutation(n):
            solver.add(Xtr[idx], int(ytr[idx]), x_id=int(idx))
    return solver


def predict_larank(solver, X):
    return np.array([solver.predict(x) for x in X], dtype=int)


def _row(tag, model_name, m, extra):
    flat = {k: v for k, v in m.items() if k not in ("confusion_matrix", "f1_per_class")}
    return {
        **tag,
        "model": model_name,
        **extra,
        **flat,
        "confusion_matrix": json.dumps(m["confusion_matrix"]),
        "f1_per_class": json.dumps(m["f1_per_class"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--training-log", default=None)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--encoder", default="bert")
    ap.add_argument("--split", choices=["random", "leave_topic_out"], default="random")
    ap.add_argument("--holdout-domain", default=None)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-per-class", type=int, default=1700)
    ap.add_argument("--larank-epochs", type=int, default=20)
    ap.add_argument("--tau", type=float, default=1e-3)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--cache-embeddings", default=None, help="Directory for caching encoded features")
    ap.add_argument("--output-dir", default="results_full")
    args = ap.parse_args()

    if args.smoke:
        args.n_per_class = min(args.n_per_class, 150)
        args.larank_epochs = min(args.larank_epochs, 2)

    print("=== Multiclass attribution (general-purpose embeddings) ===", flush=True)
    df = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    if args.n_per_class:
        df = subsample_balanced_multiclass(df, args.n_per_class, args.seed)
    print(f"total documents: {len(df)}", flush=True)

    if args.split == "random":
        train_df, test_df = random_split(df, test_frac=0.3, seed=args.seed)
        holdout_tag = "-"
    else:
        if not args.holdout_domain:
            raise SystemExit("--holdout-domain is required for --split leave_topic_out")
        train_df, test_df = leave_topic_out_split(df, args.holdout_domain)
        holdout_tag = args.holdout_domain
    print(f"split={args.split} holdout={holdout_tag} train={len(train_df)} test={len(test_df)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_siamese(args.checkpoint, args.training_log, args.model_name, 0.15, device)
    print(f"loaded encoder: {meta['model_name']} feature_dim={meta['feature_dim']}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(meta["model_name"])

    Xtr, Xte = _encode_cached(model, tokenizer, device, train_df, test_df, args, holdout_tag)
    ytr, yte = train_df["class_id"].to_numpy(), test_df["class_id"].to_numpy()
    n_classes = len(CLASSES)

    tag = {
        "encoder": args.encoder,
        "split": args.split,
        "holdout": holdout_tag,
        "seed": args.seed,
        "n_train": len(ytr),
        "n_test": len(yte),
    }
    rows = []

    print("training LaRank...", flush=True)
    solver = fit_larank(Xtr, ytr, args.C, tau=args.tau, seed=args.seed, n_epochs=args.larank_epochs)
    pred = predict_larank(solver, Xte)
    m = multiclass_metrics(yte, pred, n_classes)
    rows.append(_row(tag, "larank", m, {"nsv": solver.get_nsv(), "n_epochs": args.larank_epochs}))
    print(f"  larank: acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f} nsv={solver.get_nsv()}", flush=True)

    for name in BASELINE_NAMES:
        bl = make_baseline(name, C=args.C, seed=args.seed).fit(Xtr, ytr)
        pred = bl.predict(Xte)
        m = multiclass_metrics(yte, pred, n_classes)
        rows.append(_row(tag, name, m, {"nsv": "-", "n_epochs": "-"}))
        print(f"  {name}: acc={m['accuracy']:.4f} f1_macro={m['f1_macro']:.4f}", flush=True)

    out_df = pd.DataFrame(rows)
    safe_holdout = holdout_tag.replace(" ", "_") if holdout_tag != "-" else "na"
    run_tag = f"{args.encoder}_{args.split}_{safe_holdout}_seed{args.seed}"
    run_dir = Path(args.output_dir) / run_tag
    run_dir.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(run_dir / "results.csv", index=False)
    print(f"\nwrote {run_dir / 'results.csv'}", flush=True)


if __name__ == "__main__":
    main()
