"""Pairwise same-generator verification with explicit TPPK and MLPK feature maps.

Applies unmodified LaRankMulticlass (K=2) and batch LinearSVC to explicit
linear-base pairwise feature maps (symmetric TPPK phi_+ or antisymmetric MLPK
phi_-) over L2-normalized document embeddings.

Usage:
  python3 pairwise_larank.py --data-dir data --checkpoint checkpoints/siamese.pth \
      --training-log checkpoints/training_log.json --pmap tppk --seed 1 --larank-epochs 15
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

from checkpoint_loader import load_siamese
from data import (
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCES,
    load_labeled_corpus,
    random_split,
    subsample_balanced_multiclass,
)
from embeddings import encode_texts_to_features
from larank import LaRankMulticlass
from pairwise_maps import l2_normalize_rows, mlpk_feature_map, tppk_feature_map

FEATURE_MAPS = {"tppk": tppk_feature_map, "mlpk": mlpk_feature_map}


def sample_identity_pairs(class_ids: np.ndarray, n_pairs: int, seed: int):
    """Sample balanced same-identity (y=1) and different-identity (y=0) pairs across all 7 classes."""
    rng = np.random.default_rng(seed)
    classes = np.unique(class_ids)
    idx_by_class = {c: np.where(class_ids == c)[0] for c in classes}
    i1 = np.empty(n_pairs, dtype=int)
    i2 = np.empty(n_pairs, dtype=int)
    y = np.empty(n_pairs, dtype=int)
    for k in range(n_pairs):
        if rng.random() < 0.5:
            c = classes[rng.integers(0, len(classes))]
            pool = idx_by_class[c]
            a = int(rng.choice(pool))
            b = int(rng.choice(pool))
            if a == b and len(pool) > 1:
                while b == a:
                    b = int(rng.choice(pool))
            y[k] = 1
        else:
            c1, c2 = rng.choice(classes, size=2, replace=False)
            a = int(rng.choice(idx_by_class[c1]))
            b = int(rng.choice(idx_by_class[c2]))
            y[k] = 0
        i1[k], i2[k] = a, b
    return i1, i2, y


def fit_larank_pairwise(Phi, y, C, tau, seed, n_epochs):
    solver = LaRankMulticlass(dim=Phi.shape[1], C=C, tau=tau, seed=seed)
    rng = np.random.default_rng(seed)
    n = len(y)
    traj = []
    for ep in range(1, n_epochs + 1):
        for idx in rng.permutation(n):
            solver.add(Phi[idx], int(y[idx]), x_id=int(idx))
        traj.append({"epoch": ep, "nsv": solver.get_nsv(), "dual": solver.dual})
        print(f"  epoch {ep}/{n_epochs} complete (nsv={solver.get_nsv()}, dual={solver.dual:.2f})", flush=True)
    return solver, traj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--training-log", default=None)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--pmap", choices=["tppk", "mlpk"], default="tppk")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--n-per-class", type=int, default=1700)
    ap.add_argument("--n-pairs-train", type=int, default=8000)
    ap.add_argument("--n-pairs-test", type=int, default=3000)
    ap.add_argument("--larank-epochs", type=int, default=15)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--output-dir", default="results_pairwise")
    args = ap.parse_args()

    if args.smoke:
        args.n_per_class = 150
        args.n_pairs_train = 400
        args.n_pairs_test = 200
        args.larank_epochs = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Pairwise-kernel LaRank ({args.pmap}): same-generator verification ===", flush=True)
    df = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    df = subsample_balanced_multiclass(df, args.n_per_class, args.seed)
    train_df, test_df = random_split(df, test_frac=0.3, seed=args.seed)
    print(f"train docs={len(train_df)} test docs={len(test_df)}", flush=True)

    model, meta = load_siamese(args.checkpoint, args.training_log, args.model_name, 0.15, device)
    tokenizer = AutoTokenizer.from_pretrained(meta["model_name"])
    Xtr_doc = encode_texts_to_features(model, tokenizer, train_df["text"].tolist(), device, 256, 256, desc="encode train").numpy()
    Xte_doc = encode_texts_to_features(model, tokenizer, test_df["text"].tolist(), device, 256, 256, desc="encode test").numpy()
    ytr_doc = train_df["class_id"].to_numpy()
    yte_doc = test_df["class_id"].to_numpy()

    i1, i2, y_pairs_tr = sample_identity_pairs(ytr_doc, args.n_pairs_train, args.seed)
    j1, j2, y_pairs_te = sample_identity_pairs(yte_doc, args.n_pairs_test, args.seed + 1)
    print(f"train pairs={len(y_pairs_tr)} (same={y_pairs_tr.sum()}) test pairs={len(y_pairs_te)} (same={y_pairs_te.sum()})", flush=True)

    An, Bn = l2_normalize_rows(Xtr_doc[i1]), l2_normalize_rows(Xtr_doc[i2])
    Aq, Bq = l2_normalize_rows(Xte_doc[j1]), l2_normalize_rows(Xte_doc[j2])
    fmap = FEATURE_MAPS[args.pmap]
    Phi_tr = fmap(An, Bn)
    Phi_te = fmap(Aq, Bq)
    print(f"feature dimension: {Phi_tr.shape[1]}", flush=True)

    print("\n--- pairwise LaRank ---", flush=True)
    t0 = time.time()
    solver, _ = fit_larank_pairwise(Phi_tr, y_pairs_tr, args.C, args.tau, args.seed, args.larank_epochs)
    fit_s = time.time() - t0
    dec_larank = np.array([solver.class_scores(x).get(1, 0.0) - solver.class_scores(x).get(0, 0.0) for x in Phi_te])
    pred_larank = (dec_larank > 0).astype(int)
    acc = accuracy_score(y_pairs_te, pred_larank)
    f1 = f1_score(y_pairs_te, pred_larank, average="macro")
    auc = roc_auc_score(y_pairs_te, dec_larank)
    print(
        f"pairwise LaRank ({args.pmap}): acc={acc:.4f} f1_macro={f1:.4f} auc={auc:.4f} "
        f"nsv={solver.get_nsv()} fit_time={fit_s:.1f}s",
        flush=True,
    )

    print("\n--- batch LinearSVC baseline (standardized feature map) ---", flush=True)
    scaler = StandardScaler().fit(Phi_tr)
    svc = LinearSVC(C=args.C, dual="auto")
    svc.fit(scaler.transform(Phi_tr), y_pairs_tr)
    dec_svc = svc.decision_function(scaler.transform(Phi_te))
    pred_svc = (dec_svc > 0).astype(int)
    acc_svc = accuracy_score(y_pairs_te, pred_svc)
    f1_svc = f1_score(y_pairs_te, pred_svc, average="macro")
    auc_svc = roc_auc_score(y_pairs_te, dec_svc)
    print(f"batch LinearSVC ({args.pmap}): acc={acc_svc:.4f} f1_macro={f1_svc:.4f} auc={auc_svc:.4f}", flush=True)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "pmap": args.pmap, "seed": args.seed, "model": "larank",
            "accuracy": acc, "f1_macro": f1, "auc": auc,
            "nsv": solver.get_nsv(), "fit_time_s": fit_s,
        },
        {
            "pmap": args.pmap, "seed": args.seed, "model": "linear_svc",
            "accuracy": acc_svc, "f1_macro": f1_svc, "auc": auc_svc,
            "nsv": "-", "fit_time_s": "-",
        },
    ]
    out_path = out_dir / f"{args.pmap}_seed{args.seed}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
