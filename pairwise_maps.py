"""Explicit pairwise kernel feature maps for linear-base kernels.

Provides:
  - tppk_feature_map: symmetric tensor product map phi_+(a, b) of dimension
    d(d+1)/2 whose inner product equals the Tensor Product Pairwise Kernel
    K_TPPK((a, b), (c, d)) = <a, c><b, d> + <a, d><b, c>.
  - mlpk_feature_map: antisymmetric difference map phi_-(a, b) = a - b of
    dimension d whose inner product equals the Metric Learning Pairwise Kernel
    K_MLPK((a, b), (c, d)) = <a, c> - <a, d> - <b, c> + <b, d>.
  - l2_normalize_rows: row-wise unit L2 normalization (cosine base kernel).
"""
import numpy as np


def mlpk_feature_map(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Antisymmetric difference map phi_-(a, b) = a - b."""
    return (A - B).astype(np.float64, copy=False)


def tppk_feature_map(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Symmetric tensor-product map phi_+(a, b) of dimension d(d+1)/2.

    Satisfies <phi_+(a, b), phi_+(c, d)> = <a, c><b, d> + <a, d><b, c>.
    """
    d = A.shape[1]
    iu0, iu1 = np.triu_indices(d)
    comp = A[:, iu0] * B[:, iu1] + A[:, iu1] * B[:, iu0]
    diag = iu0 == iu1
    comp[:, diag] /= np.sqrt(2.0)
    return comp


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    """Scale each row vector to unit L2 norm."""
    X = np.asarray(X, dtype=np.float64)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
