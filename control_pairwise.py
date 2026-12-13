"""Controlled pairwise preprocessing and convergence benchmark.

Holds the sampled document pairs fixed and refits batch linear solvers under
four controlled preprocessing/iteration conditions while recording convergence
warnings and wall-clock fit time:
  - raw         : LinearSVC on raw phi_+ (identical features to LaRank)
  - std         : LinearSVC on standardized phi_+ (default max_iter=1000)
  - std_maxiter : LinearSVC on standardized phi_+ (max_iter=8000)
  - raw_logreg  : LogisticRegression on raw phi_+

Usage:
  python3 control_pairwise.py --data-dir data --checkpoint checkpoints/siamese.pth \
      --training-log checkpoints/training_log.json --seed 1 --output-dir results_control
"""
import argparse
import time
import warnings
from pathlib import Path

import pandas as pd
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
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
from pairwise_larank import FEATURE_MAPS, sample_identity_pairs
from pairwise_maps import l2_normalize_rows


def _score(name, fitter, Phi_tr, y_tr, Phi_te, y_te):
    """Fit one batch configuration, capturing convergence status and wall clock."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        est = fitter().fit(Phi_tr, y_tr)
        fit_s = time.perf_counter() - t0
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    dec = est.decision_function(Phi_te)
    if dec.ndim > 1:
        dec = dec[:, 1] if dec.shape[1] == 2 else dec.ravel()
    pred = (dec > 0).astype(int)
    return {
        "condition": name,
        "accuracy": float(accuracy_score(y_te, pred)),
        "f1_macro": float(f1_score(y_te, pred, average="macro")),
        "auc": float(roc_auc_score(y_te, dec)),
        "converged": bool(converged),
        "fit_time_s": float(fit_s),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--training-log", default=None)
    ap.add_argument("--model-name", default="bert-base-uncased")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--pmap", default="tppk", choices=["tppk", "mlpk"])
    ap.add_argument("--n-per-class", type=int, default=1700)
    ap.add_argument("--n-pairs-train", type=int, default=8000)
    ap.add_argument("--n-pairs-test", type=int, default=3000)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--output-dir", default="results_control")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Pairwise preprocessing control: {args.pmap} seed {args.seed} ===", flush=True)

    df = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    df = subsample_balanced_multiclass(df, args.n_per_class, args.seed)
    train_df, test_df = random_split(df, test_frac=0.3, seed=args.seed)

    model, meta = load_siamese(args.checkpoint, args.training_log, args.model_name, 0.15, device)
    tok = AutoTokenizer.from_pretrained(meta["model_name"])
    Xtr = encode_texts_to_features(model, tok, train_df["text"].tolist(), device, 256, 256, desc="train").numpy()
    Xte = encode_texts_to_features(model, tok, test_df["text"].tolist(), device, 256, 256, desc="test").numpy()

    i1, i2, ytr = sample_identity_pairs(train_df["class_id"].to_numpy(), args.n_pairs_train, args.seed)
    j1, j2, yte = sample_identity_pairs(test_df["class_id"].to_numpy(), args.n_pairs_test, args.seed + 1)
    fmap = FEATURE_MAPS[args.pmap]
    Phi_tr = fmap(l2_normalize_rows(Xtr[i1]), l2_normalize_rows(Xtr[i2]))
    Phi_te = fmap(l2_normalize_rows(Xte[j1]), l2_normalize_rows(Xte[j2]))
    print(f"phi: train {Phi_tr.shape}, test {Phi_te.shape}", flush=True)

    sc = StandardScaler().fit(Phi_tr)
    Str, Ste = sc.transform(Phi_tr), sc.transform(Phi_te)

    rows = []
    for name, fitter, tr, te in (
        ("raw", lambda: LinearSVC(C=args.C, dual="auto"), Phi_tr, Phi_te),
        ("std", lambda: LinearSVC(C=args.C, dual="auto"), Str, Ste),
        ("std_maxiter", lambda: LinearSVC(C=args.C, dual="auto", max_iter=8000), Str, Ste),
        ("raw_logreg", lambda: LogisticRegression(C=args.C, max_iter=1000), Phi_tr, Phi_te),
    ):
        r = _score(name, fitter, tr, ytr, te, yte)
        r.update(pmap=args.pmap, seed=args.seed)
        rows.append(r)
        print(
            f"  {name:<12} auc={r['auc']:.4f} acc={r['accuracy']:.4f} "
            f"converged={r['converged']} fit={r['fit_time_s']:.1f}s",
            flush=True,
        )

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_path = out / f"{args.pmap}_seed{args.seed}.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nwrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
