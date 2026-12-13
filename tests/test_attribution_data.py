"""Unit tests for data splitting and zero-leakage guarantees (NumPy + pandas only).

Run:
  pytest tests/test_attribution_data.py -v
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data import CLASS_TO_ID, CLASSES, leave_topic_out_split, random_split, subsample_balanced_multiclass  # noqa: E402


def _toy_df(n_per_class=50, n_domains=3, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    domains = [f"topic{i}" for i in range(n_domains)]
    for c in CLASSES:
        for i in range(n_per_class):
            rows.append({
                "text": f"{c}-doc-{i}",
                "label": 0 if c == "human" else 1,
                "generator": c,
                "domain": domains[int(rng.integers(0, n_domains))],
                "class_id": CLASS_TO_ID[c],
            })
    return pd.DataFrame(rows)


def test_class_mapping_covers_all_seven():
    assert len(CLASSES) == 7
    assert CLASS_TO_ID["human"] == 0
    assert len(set(CLASS_TO_ID.values())) == 7


def test_random_split_no_leakage_and_all_classes_present():
    df = _toy_df(n_per_class=60)
    train_df, test_df = random_split(df, test_frac=0.3, seed=1)
    assert set(train_df["text"]).isdisjoint(set(test_df["text"]))
    assert set(train_df["class_id"]) == set(range(7))
    assert set(test_df["class_id"]) == set(range(7))
    for c in range(7):
        n_c = (df["class_id"] == c).sum()
        n_test_c = (test_df["class_id"] == c).sum()
        assert abs(n_test_c / n_c - 0.3) < 0.05


def test_random_split_is_deterministic_given_seed():
    df = _toy_df(n_per_class=40)
    tr1, te1 = random_split(df, 0.25, seed=7)
    tr2, te2 = random_split(df, 0.25, seed=7)
    assert list(tr1["text"]) == list(tr2["text"])
    assert list(te1["text"]) == list(te2["text"])


def test_leave_topic_out_split_isolates_holdout_domain():
    df = _toy_df(n_per_class=60, n_domains=3)
    train_df, test_df = leave_topic_out_split(df, "topic1")
    assert (test_df["domain"] == "topic1").all()
    assert (train_df["domain"] != "topic1").all()
    assert set(train_df["text"]).isdisjoint(set(test_df["text"]))
    assert set(train_df["class_id"]) == set(range(7))
    assert set(test_df["class_id"]) == set(range(7))


def test_subsample_balanced_multiclass_caps_per_class():
    df = _toy_df(n_per_class=100)
    sub = subsample_balanced_multiclass(df, n_per_class=20, seed=0)
    counts = sub["class_id"].value_counts()
    assert (counts <= 20).all()
    assert set(counts.index) == set(range(7))


def test_subsample_balanced_multiclass_noop_when_fewer_than_cap():
    df = _toy_df(n_per_class=10)
    sub = subsample_balanced_multiclass(df, n_per_class=100, seed=0)
    assert len(sub) == len(df)
