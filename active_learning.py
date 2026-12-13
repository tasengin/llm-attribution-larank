"""Pool-based margin-gated active learning and passive learning-curve evaluation.

Compares LaRank's native Crammer-Singer margin acquisition against its own
random-acquisition baseline, and batch LinearSVC margin sampling against batch
random sampling, at matched label budgets on cached document embeddings.

Usage:
  python3 active_learning.py --data-dir data --repr ft --seed-only 1 --output-dir results_active
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from data import (
    CLASSES,
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCES,
    load_labeled_corpus,
    random_split,
    subsample_balanced_multiclass,
)
from larank import LaRankMulticlass

FRACTIONS = (0.05, 0.10, 0.20, 0.40, 0.60, 0.80, 1.00)


def _load_cached(cache_dir: Path, split: str, holdout: str, seed: int):
    tag = f"{split}_{holdout.replace(' ', '_').replace('?', '')}_seed{seed}"
    return np.load(cache_dir / f"{tag}_Xtr.npy"), np.load(cache_dir / f"{tag}_Xte.npy")


def fit_larank(X, y, C, tau, seed, epochs):
    s = LaRankMulticlass(dim=X.shape[1], C=C, tau=tau, seed=seed)
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(y)):
            s.add(X[i], int(y[i]), x_id=int(i))
    return s


def larank_scores(s, X):
    """Compute per-class linear scores for all examples via a single matrix product."""
    ks = sorted(s.outputs)
    W = np.stack([s.outputs[k].w for k in ks])
    return X @ W.T, ks


def larank_predict_fast(s, X):
    S_, ks = larank_scores(s, X)
    return np.asarray(ks)[S_.argmax(axis=1)]


def larank_margin(s, X):
    """Top-two Crammer-Singer margin (smaller margin = higher uncertainty)."""
    S_, _ = larank_scores(s, X)
    if S_.shape[1] < 2:
        return np.zeros(len(X))
    part = np.partition(S_, -2, axis=1)
    return part[:, -1] - part[:, -2]


def svm_margin(clf, sc, X):
    d = clf.decision_function(sc.transform(X))
    part = np.partition(d, -2, axis=1)
    return part[:, -1] - part[:, -2]


def passive_curve(Xtr, ytr, Xte, yte, args, tag):
    rows, rng = [], np.random.default_rng(args.seed)
    order = rng.permutation(len(ytr))
    for frac in FRACTIONS:
        idx = order[: max(len(CLASSES) * 2, int(round(frac * len(ytr))))]
        if len(np.unique(ytr[idx])) < 2:
            continue
        t0 = time.perf_counter()
        s = fit_larank(Xtr[idx], ytr[idx], args.C, args.tau, args.seed, args.larank_epochs)
        lf = f1_score(yte, larank_predict_fast(s, Xte), average="macro", zero_division=0)
        lt = time.perf_counter() - t0
        scaler = StandardScaler().fit(Xtr[idx])
        clf = LinearSVC(C=args.C, dual="auto").fit(scaler.transform(Xtr[idx]), ytr[idx])
        bf = f1_score(yte, clf.predict(scaler.transform(Xte)), average="macro", zero_division=0)
        rows.append({
            **tag, "curve": "passive", "frac": frac, "n_labels": len(idx),
            "larank_f1": lf, "batch_f1": bf, "larank_fit_s": lt, "nsv": s.get_nsv(),
        })
        print(f"    passive {frac:>4.0%} n={len(idx):<5} LaRank={lf:.4f} batch={bf:.4f}", flush=True)
    return rows


def active_curve(Xtr, ytr, Xte, yte, args, tag):
    """Pool-based active learning across four matched-budget strategies."""
    rng = np.random.default_rng(args.seed)
    n = len(ytr)
    seed_n = max(len(CLASSES) * 3, int(0.05 * n))
    budgets = [int(round(f * n)) for f in FRACTIONS if int(round(f * n)) > seed_n]
    start = rng.permutation(n)[:seed_n]
    rows = []

    for strat in ("larank_active", "larank_random", "svm_active", "svm_random"):
        lab, model = start.copy(), None
        for target in budgets:
            pool = np.setdiff1d(np.arange(n), lab, assume_unique=False)
            need = target - len(lab)
            if need > 0 and len(pool) > 0:
                if strat == "larank_active" and model is not None:
                    pick = pool[np.argsort(larank_margin(model, Xtr[pool]))[:need]]
                elif strat == "svm_active" and model is not None:
                    c, sc = model
                    pick = pool[np.argsort(svm_margin(c, sc, Xtr[pool]))[:need]]
                else:
                    pick = rng.choice(pool, size=min(need, len(pool)), replace=False)
                lab = np.concatenate([lab, pick])
            if len(np.unique(ytr[lab])) < 2:
                continue
            if strat.startswith("larank"):
                model = fit_larank(Xtr[lab], ytr[lab], args.C, args.tau, args.seed, args.larank_epochs)
                f1 = f1_score(yte, larank_predict_fast(model, Xte), average="macro", zero_division=0)
            else:
                sc = StandardScaler().fit(Xtr[lab])
                c = LinearSVC(C=args.C, dual="auto").fit(sc.transform(Xtr[lab]), ytr[lab])
                model = (c, sc)
                f1 = f1_score(yte, c.predict(sc.transform(Xte)), average="macro", zero_division=0)
            rows.append({
                **tag, "curve": "active", "strategy": strat,
                "n_labels": len(lab), "frac": len(lab) / n, "f1_macro": f1,
            })
            print(f"    {strat:<14} n={len(lab):<5} F1={f1:.4f}", flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--cache-dir", default=None, help="Directory holding cached *_Xtr.npy / *_Xte.npy")
    ap.add_argument("--repr", default="ft", choices=["gp", "ft"])
    ap.add_argument("--split", default="random")
    ap.add_argument("--holdout", default="-")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-only", type=int, default=None, help="Run a single seed")
    ap.add_argument("--larank-epochs", type=int, default=20)
    ap.add_argument("--C", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=1e-3)
    ap.add_argument("--output-dir", default="results_active")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir) if args.cache_dir else Path("embcache" if args.repr == "gp" else "embcache_ft")
    base = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    allrows = []
    seeds = [args.seed_only] if args.seed_only is not None else list(range(1, args.seeds + 1))
    for seed in seeds:
        args.seed = seed
        df = subsample_balanced_multiclass(base, 1700, seed)
        tr, te = random_split(df, test_frac=0.3, seed=seed)
        Xtr, Xte = _load_cached(cache_dir, args.split, args.holdout, seed)
        ytr, yte = tr["class_id"].to_numpy(), te["class_id"].to_numpy()
        assert len(ytr) == len(Xtr) and len(yte) == len(Xte), "cache/label mismatch"
        tag = {"repr": args.repr, "split": args.split, "holdout": args.holdout, "seed": seed}
        print(f"[seed {seed}] n_train={len(ytr)}", flush=True)
        allrows += passive_curve(Xtr, ytr, Xte, yte, args, tag)
        allrows += active_curve(Xtr, ytr, Xte, yte, args, tag)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sfx = f"_seed{args.seed_only}" if args.seed_only is not None else ""
    pd.DataFrame(allrows).to_csv(out / f"{args.repr}{sfx}.csv", index=False)
    print(f"\nwrote {out / f'{args.repr}{sfx}.csv'}", flush=True)


if __name__ == "__main__":
    main()
