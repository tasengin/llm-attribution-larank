"""Unit tests for LaRankMulticlass invariants and explicit pairwise kernel maps.

Run:
  pytest tests/test_larank.py -v
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from larank import LaRankMulticlass  # noqa: E402
from pairwise_maps import l2_normalize_rows, mlpk_feature_map, tppk_feature_map  # noqa: E402


def test_larank_multiclass_learns_separable_clusters():
    rng = np.random.default_rng(42)
    K, d, n_per = 4, 8, 25
    centers = np.eye(d)[:K] * 3.0
    X = np.vstack([centers[k] + 0.25 * rng.standard_normal((n_per, d)) for k in range(K)])
    y = np.repeat(np.arange(K), n_per)

    solver = LaRankMulticlass(dim=d, C=1.0, tau=1e-3, seed=0)
    for _ in range(5):
        for i in rng.permutation(len(y)):
            solver.add(X[i], int(y[i]), x_id=int(i))

    preds = np.array([solver.predict(x) for x in X])
    assert (preds == y).mean() > 0.98
    assert np.isclose(solver.dual, solver.get_dual(), atol=1e-6)
    # Crammer-Singer dual conservation: sum_y beta_y(x_id) == 0 for every pattern
    for x_id in solver.patterns:
        total_beta = sum(out.get_beta(x_id) for out in solver.outputs.values())
        assert abs(total_beta) < 1e-9


def test_tppk_and_mlpk_kernel_identities():
    rng = np.random.default_rng(7)
    A = l2_normalize_rows(rng.standard_normal((12, 16)))
    B = l2_normalize_rows(rng.standard_normal((12, 16)))
    C = l2_normalize_rows(rng.standard_normal((10, 16)))
    D = l2_normalize_rows(rng.standard_normal((10, 16)))

    Kac, Kbd = A @ C.T, B @ D.T
    Kad, Kbc = A @ D.T, B @ C.T

    # TPPK identity: <phi_+(a,b), phi_+(c,d)> = <a,c><b,d> + <a,d><b,c>
    Phi_ab_tppk = tppk_feature_map(A, B)
    Phi_cd_tppk = tppk_feature_map(C, D)
    assert np.allclose(Phi_ab_tppk @ Phi_cd_tppk.T, Kac * Kbd + Kad * Kbc, atol=1e-10)
    # Symmetry: phi_+(a,b) == phi_+(b,a)
    assert np.allclose(tppk_feature_map(A, B), tppk_feature_map(B, A), atol=1e-12)

    # MLPK identity: <phi_-(a,b), phi_-(c,d)> = <a,c> - <a,d> - <b,c> + <b,d>
    Phi_ab_mlpk = mlpk_feature_map(A, B)
    Phi_cd_mlpk = mlpk_feature_map(C, D)
    assert np.allclose(Phi_ab_mlpk @ Phi_cd_mlpk.T, Kac - Kad - Kbc + Kbd, atol=1e-10)
    # Antisymmetry: phi_-(a,b) == -phi_-(b,a)
    assert np.allclose(mlpk_feature_map(A, B), -mlpk_feature_map(B, A), atol=1e-12)
