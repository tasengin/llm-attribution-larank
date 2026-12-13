"""CSV corpus loading and column normalization for essay attribution datasets."""
from pathlib import Path
from typing import List, Optional

import pandas as pd


def normalize_columns(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """Normalize corpus columns to (text, label, generator, domain)."""
    if "generated" in df.columns and "label" not in df.columns:
        df = df.rename(columns={"generated": "label"})
    if "text" not in df.columns or "label" not in df.columns:
        return None
    out = df.copy()
    out["label"] = pd.to_numeric(out["label"], errors="coerce")
    out = out.dropna(subset=["text", "label"]).reset_index(drop=True)
    out["label"] = out["label"].astype(int)

    gen = None
    for c in ("model", "source"):
        if c in out.columns:
            gen = out[c].astype(str)
            break
    out["generator"] = "unknown" if gen is None else gen.values
    out.loc[out["label"] == 0, "generator"] = "human"
    out["domain"] = out["prompt_name"].astype(str).values if "prompt_name" in out.columns else "unknown"
    return out[["text", "label", "generator", "domain"]]


def _read_balanced(path: Path, cap: Optional[int], chunksize: int = 100_000) -> Optional[pd.DataFrame]:
    """Read a CSV in chunks, collecting up to cap//2 rows per binary class when capped."""
    if cap is None:
        raw = pd.read_csv(path, low_memory=False)
        return normalize_columns(raw)

    per_class = max(1, cap // 2)
    buckets = {0: [], 1: []}
    counts = {0: 0, 1: 0}
    for chunk in pd.read_csv(path, low_memory=False, chunksize=chunksize):
        norm = normalize_columns(chunk)
        if norm is None:
            return None
        for lbl in (0, 1):
            if counts[lbl] >= per_class:
                continue
            sub = norm[norm["label"] == lbl]
            need = per_class - counts[lbl]
            if len(sub) > 0:
                take = sub.iloc[:need]
                buckets[lbl].append(take)
                counts[lbl] += len(take)
        if counts[0] >= per_class and counts[1] >= per_class:
            break
    parts = [p for lbl in (0, 1) for p in buckets[lbl]]
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True)


def load_combined(
    data_dir: str,
    sources: List[str],
    max_rows_per_source: Optional[int] = None,
) -> pd.DataFrame:
    """Combine and deduplicate multiple corpus CSV files."""
    base = Path(data_dir)
    parts = []
    for name in sources:
        path = base / name
        if not path.is_file():
            print(f"  [warn] missing source file, skipped: {path}")
            continue
        df = _read_balanced(path, max_rows_per_source)
        if df is not None:
            df = df.copy()
            df["file_source"] = name
            parts.append(df)
    if not parts:
        raise RuntimeError(f"load_combined: no data loaded from {base} ({sources}).")
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates(subset=["text", "label"]).reset_index(drop=True)
