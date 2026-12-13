"""Encoder-free surface baselines (TF-IDF and classical stylometry) on matched splits.

Evaluates four CPU-only surface representations with LinearSVC on the identical
in-domain and leave-one-topic-out splits used by the embedding experiments:
  - char_tfidf : character 3-5-gram TF-IDF (max 200k features, sublinear TF)
  - word_tfidf : word 1-2-gram TF-IDF (max 200k features, sublinear TF)
  - stylo      : 61 hand-crafted surface/lexical/punctuation/function-word features
  - stylo+char : concatenation of stylo and char_tfidf

Usage:
  python3 stylometry_baseline.py --data-dir data --seed-only 1 --output-dir results_stylometry
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from baselines import multiclass_metrics
from data import (
    CLASSES,
    DEFAULT_DATA_DIR,
    DEFAULT_SOURCES,
    leave_topic_out_split,
    load_labeled_corpus,
    random_split,
    subsample_balanced_multiclass,
)

FUNCTION_WORDS = (
    "the a an and or but if of to in for on with as at by from that this "
    "it is was are were be been has have had do does did not no so than "
    "then there their they he she we you i our your his her its"
).split()
_SENT = re.compile(r"[.!?]+")
_WORD = re.compile(r"[A-Za-z']+")

TOPICS = [
    "Car-free cities",
    "Does the electoral college work?",
    "Driverless cars",
    "Facial action coding system",
    "Mandatory extracurricular activities",
    "Summer projects",
]


def stylometric_features(texts):
    """Extract 61 classical surface statistics with no learned parameters."""
    rows = []
    for t in texts:
        t = str(t)
        words = _WORD.findall(t.lower())
        n = max(len(words), 1)
        wl = np.array([len(w) for w in words]) if words else np.array([0.0])
        sents = [s for s in _SENT.split(t) if s.strip()]
        sl = np.array([len(_WORD.findall(s)) for s in sents]) if sents else np.array([0.0])
        counts = {w: 0 for w in FUNCTION_WORDS}
        for w in words:
            if w in counts:
                counts[w] += 1
        denom = len(t or " ")
        rows.append([
            len(set(words)) / n,
            wl.mean(), wl.std(), sl.mean(), sl.std(),
            len(sents) / n,
            sum(t.count(c) for c in ",;:") / denom,
            sum(t.count(c) for c in ".!?") / denom,
            t.count('"') / denom, t.count("'") / denom,
            t.count("-") / denom, t.count("(") / denom,
            sum(ch.isdigit() for ch in t) / denom,
            sum(ch.isupper() for ch in t) / denom,
        ] + [counts[w] / n for w in FUNCTION_WORDS])
    return np.asarray(rows, dtype=float)


def _fit_eval(name, Xtr, ytr, Xte, yte, C=1.0, seed=0):
    t0 = time.perf_counter()
    clf = LinearSVC(C=C, dual="auto", random_state=seed).fit(Xtr, ytr)
    fit_s = time.perf_counter() - t0
    m = multiclass_metrics(yte, clf.predict(Xte), len(CLASSES))
    return {
        "model": name,
        "accuracy": m["accuracy"],
        "f1_macro": m["f1_macro"],
        "fit_time_s": fit_s,
        "n_features": Xtr.shape[1],
        "f1_per_class": json.dumps(m["f1_per_class"]),
        "confusion_matrix": json.dumps(m["confusion_matrix"]),
    }


def run_split(train_df, test_df, seed):
    tr_txt, te_txt = train_df["text"].tolist(), test_df["text"].tolist()
    ytr, yte = train_df["class_id"].to_numpy(), test_df["class_id"].to_numpy()
    out = []

    ch = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, max_features=200_000, sublinear_tf=True)
    Ctr, Cte = ch.fit_transform(tr_txt), ch.transform(te_txt)
    out.append(_fit_eval("char_tfidf", Ctr, ytr, Cte, yte, seed=seed))

    wd = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, max_features=200_000, sublinear_tf=True)
    out.append(_fit_eval("word_tfidf", wd.fit_transform(tr_txt), ytr, wd.transform(te_txt), yte, seed=seed))

    sc = StandardScaler()
    Str = sc.fit_transform(stylometric_features(tr_txt))
    Ste = sc.transform(stylometric_features(te_txt))
    out.append(_fit_eval("stylo", Str, ytr, Ste, yte, seed=seed))
    out.append(
        _fit_eval(
            "stylo+char",
            sparse.hstack([sparse.csr_matrix(Str), Ctr]).tocsr(),
            ytr,
            sparse.hstack([sparse.csr_matrix(Ste), Cte]).tocsr(),
            yte,
            seed=seed,
        )
    )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    ap.add_argument("--n-per-class", type=int, default=1700)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--seed-only", type=int, default=None, help="Run a single seed and write results_seed<N>.csv")
    ap.add_argument("--output-dir", default="results_stylometry")
    args = ap.parse_args()

    base = load_labeled_corpus(args.data_dir, DEFAULT_SOURCES, max_rows_per_source=60000)
    rows = []
    seed_iter = [args.seed_only] if args.seed_only is not None else list(range(1, args.seeds + 1))

    for seed in seed_iter:
        df = subsample_balanced_multiclass(base, args.n_per_class, seed)
        tr, te = random_split(df, test_frac=0.3, seed=seed)
        for r in run_split(tr, te, seed):
            r.update(split="random", holdout="-", seed=seed, n_train=len(tr), n_test=len(te))
            rows.append(r)
        print(
            f"[random seed {seed}] " + "  ".join(f"{r['model']}={r['f1_macro']:.3f}" for r in rows[-4:]),
            flush=True,
        )

    for topic in TOPICS:
        for seed in seed_iter:
            df = subsample_balanced_multiclass(base, args.n_per_class, seed)
            tr, te = leave_topic_out_split(df, topic)
            if len(te) < 50 or tr["class_id"].nunique() < len(CLASSES):
                continue
            for r in run_split(tr, te, seed):
                r.update(split="leave_topic_out", holdout=topic, seed=seed, n_train=len(tr), n_test=len(te))
                rows.append(r)
        print(f"[topic {topic[:28]!r}] done", flush=True)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fname = f"results_seed{args.seed_only}.csv" if args.seed_only is not None else "results.csv"
    pd.DataFrame(rows).to_csv(out / fname, index=False)
    res_df = pd.DataFrame(rows)
    print("\n=== macro-F1 by model and split ===")
    print(res_df.groupby(["split", "model"])["f1_macro"].agg(["mean", "std", "size"]).round(4).to_string())
    print(f"\nwrote {out / fname}")


if __name__ == "__main__":
    main()
