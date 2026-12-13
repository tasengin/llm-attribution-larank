"""Incremental generator-arrival streaming experiment vs. full batch refitting.

Starts with three classes (human + two LLM generators) and introduces one new
generator class at each arrival step. LaRank absorbs only the newly arrived
class incrementally via `add()`, while batch LinearSVC refits from scratch on
all classes seen so far. Both are evaluated on the fixed test set restricted to
seen classes, recording macro-F1 and cumulative wall-clock training time.

Usage:
  python3 streaming.py --data-dir data --checkpoint checkpoints/siamese.pth \
      --training-log checkpoints/training_log.json --seed 1 --output-dir results_streaming
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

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

ARRIVAL = [0, 1, 2, 3, 4, 5, 6]
INITIAL = 3  # human + first two generators present initially


def evaluate(predict, Xte, yte, seen):
    m = np.isin(yte, list(seen))
    if m.sum() == 0:
        return {}
    pred = predict(Xte[m])
    return {
        "accuracy": float(accuracy_score(yte[m], pred)),
        "f1_macro": float(f1_score(yte[m], pred, average="macro", zero_division=0)),
        "n_test": int(m.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--training-log", default=None)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-per-class", type=int, default=1700)
    ap.add_argument("--larank-epochs", type=int, default=20)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1e-3)
    ap.add_argument("--output-dir", default="results_streaming")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Streaming generator arrivals, seed {args.seed} ===", flush=True)

    df = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    df = subsample_balanced_multiclass(df, args.n_per_class, args.seed)
    train_df, test_df = random_split(df, test_frac=0.3, seed=args.seed)

    model, meta = load_siamese(args.checkpoint, args.training_log, args.model_name, 0.15, device)
    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    Xtr = encode_texts_to_features(model, tok, train_df["text"].tolist(), device, 256, 256, desc="train").numpy()
    Xte = encode_texts_to_features(model, tok, test_df["text"].tolist(), device, 256, 256, desc="test").numpy()
    ytr, yte = train_df["class_id"].to_numpy(), test_df["class_id"].to_numpy()

    rng = np.random.default_rng(args.seed)
    solver = LaRankMulticlass(dim=Xtr.shape[1], C=args.C, tau=args.tau, seed=args.seed)
    rows = []
    larank_s = batch_s = 0.0

    for step in range(INITIAL, len(ARRIVAL) + 1):
        seen = set(ARRIVAL[:step])
        newly = ARRIVAL[step - 1] if step > INITIAL else None
        idx = np.where(np.isin(ytr, list(seen)))[0]

        stream = (
            np.where(ytr == newly)[0] if newly is not None
            else np.where(np.isin(ytr, list(seen)))[0]
        )
        t0 = time.perf_counter()
        for _ in range(args.larank_epochs):
            for i in rng.permutation(stream):
                solver.add(Xtr[i], int(ytr[i]), x_id=int(i))
        larank_s += time.perf_counter() - t0

        t0 = time.perf_counter()
        sc = StandardScaler().fit(Xtr[idx])
        svm = LinearSVC(C=args.C, dual="auto").fit(sc.transform(Xtr[idx]), ytr[idx])
        step_batch = time.perf_counter() - t0
        batch_s += step_batch

        lr = evaluate(lambda X: np.array([solver.predict(x) for x in X]), Xte, yte, seen)
        bl = evaluate(lambda X: svm.predict(sc.transform(X)), Xte, yte, seen)
        rows.append({
            "seed": args.seed, "step": step, "n_classes": len(seen),
            "new_class": CLASSES[newly] if newly is not None else "-",
            "n_train_seen": len(idx),
            "larank_acc": lr.get("accuracy"), "larank_f1": lr.get("f1_macro"),
            "batch_acc": bl.get("accuracy"), "batch_f1": bl.get("f1_macro"),
            "larank_cum_s": larank_s, "batch_cum_s": batch_s,
            "batch_step_s": step_batch, "nsv": solver.get_nsv(),
        })
        print(
            f"  step {step} (+{rows[-1]['new_class']:<8} {len(seen)} classes): "
            f"LaRank f1={lr.get('f1_macro', float('nan')):.4f} "
            f"batch f1={bl.get('f1_macro', float('nan')):.4f} | "
            f"cum s: LaRank {larank_s:.0f} vs batch {batch_s:.0f}",
            flush=True,
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / f"seed{args.seed}.csv", index=False)
    print(f"\nwrote {out / f'seed{args.seed}.csv'}", flush=True)


if __name__ == "__main__":
    main()
