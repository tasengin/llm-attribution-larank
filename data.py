"""Data pipeline for seven-way LLM-generator attribution.

Maps each document to one of seven generator classes:
  {human, llama, mistral, gpt, claude, palm, falcon} -> class_id in {0..6},
and provides deterministic stratified random splits (in-domain) and
leave-one-topic-out splits (cross-topic).
"""
import os
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

from data_utils import load_combined

DEFAULT_DATA_DIR = os.environ.get("ATTRIBUTION_DATA_DIR", "data")
DEFAULT_SOURCES = ["train_v4_drcat_01.csv", "daigt_magic_generations.csv"]

CLASSES = ["human", "llama", "mistral", "gpt", "claude", "palm", "falcon"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}


def load_labeled_corpus(
    data_dir: str,
    sources: Sequence[str] = DEFAULT_SOURCES,
    max_rows_per_source=None,
) -> pd.DataFrame:
    """Load corpus CSVs, keep the seven known generator classes, and assign class_id."""
    df = load_combined(data_dir, list(sources), max_rows_per_source)
    df = df[df["generator"].isin(CLASSES)].reset_index(drop=True)
    df["class_id"] = df["generator"].map(CLASS_TO_ID).astype(int)
    return df


def random_split(df: pd.DataFrame, test_frac: float, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified in-domain train/test split."""
    rng = np.random.default_rng(seed)
    test_idx = []
    for c in df["class_id"].unique():
        idx = df.index[df["class_id"] == c].to_numpy()
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_frac)))
        test_idx.append(idx[:n_test])
    test_idx = np.concatenate(test_idx)
    test_mask = df.index.isin(test_idx)
    train_df = df[~test_mask].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    test_df = df[test_mask].sample(frac=1.0, random_state=seed + 1).reset_index(drop=True)
    return train_df, test_df


def leave_topic_out_split(df: pd.DataFrame, holdout_domain: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Cross-topic split: isolate one prompt/topic entirely into the test set."""
    test_df = df[df["domain"] == holdout_domain].reset_index(drop=True)
    train_df = df[df["domain"] != holdout_domain].reset_index(drop=True)
    return train_df, test_df


def subsample_balanced_multiclass(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    """Cap each class to at most n_per_class documents using a fixed RNG seed."""
    rng = np.random.default_rng(seed)
    parts = []
    for c in df["class_id"].unique():
        sub = df[df["class_id"] == c]
        if len(sub) > n_per_class:
            sub = sub.sample(n=n_per_class, random_state=int(rng.integers(0, 2**31 - 1)))
        parts.append(sub)
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)
