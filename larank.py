"""Online and active multiclass LaRank solver (Bordes et al., 2007).

NumPy-only implementation of linear-base multiclass Crammer-Singer LaRank with
adaptive ProcessNew / ProcessOld / Optimize scheduling and per-example box
constraint weights.

Key design details:
  - Each class y maintains a `LaRankOutput` holding an explicit linear weight
    vector `w_y` and a sparse per-example dual map `beta_y(x_id)`.
  - `add(x, y, x_id, w)` executes one ProcessNew step on the incoming example,
    followed by an adaptively scheduled mix of ProcessOld (reprocessing a
    uniformly sampled working-set pattern) and Optimize (updating a sampled
    pattern restricted to its active support classes). Selection weights track
    an exponential moving average of dual objective gain per second.
  - All three operations share `_process`, which identifies the steepest ascent
    class (`yp`) and steepest descent class (`ym`), checks the `tau` margin
    gate, and applies a clipped SMO/Newton dual step updating both classes
    while preserving sum_y beta_y(x_id) = 0.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass
class Pattern:
    """One training example currently stored in the solver's working set."""

    x_id: int
    x: np.ndarray  # (d,) float64
    y: int
    w: float = 1.0  # per-example box-constraint multiplier


class LaRankOutput:
    """Per-class linear weight vector and sparse dual variables."""

    __slots__ = ("w", "beta")

    def __init__(self, dim: int):
        self.w = np.zeros(dim, dtype=np.float64)
        self.beta: Dict[int, float] = {}

    def score(self, x: np.ndarray) -> float:
        return float(self.w @ x)

    def gradient(self, x: np.ndarray, is_true_class: bool) -> float:
        return (1.0 if is_true_class else 0.0) - self.score(x)

    def get_beta(self, x_id: int) -> float:
        return self.beta.get(x_id, 0.0)

    def is_support(self, x_id: int) -> bool:
        return self.get_beta(x_id) != 0.0

    def update(self, x: np.ndarray, lam: float, x_id: int) -> None:
        self.w += lam * x
        self.beta[x_id] = self.beta.get(x_id, 0.0) + lam

    def get_nsv(self) -> int:
        return sum(1 for b in self.beta.values() if b != 0.0)

    def get_w2(self) -> float:
        return float(self.w @ self.w)


class LaRankMulticlass:
    """Online/active multiclass LaRank solver over integer class labels.

    Classes are registered lazily on first sight, allowing incremental class
    arrivals without pre-specifying the total number of classes K.
    """

    def __init__(
        self,
        dim: int,
        C: float = 1.0,
        tau: float = 1e-4,
        seed: int = 0,
        cleanup_every: int = 2000,
    ):
        self.dim = dim
        self.C = C
        self.tau = tau
        self.cleanup_every = cleanup_every
        self._rng = np.random.default_rng(seed)

        self.outputs: Dict[int, LaRankOutput] = {}

        # Compact working-set container supporting O(1) uniform sampling and
        # O(1) swap-with-last removal.
        self.patterns: Dict[int, Pattern] = {}
        self._pattern_ids: List[int] = []
        self._id_to_pos: Dict[int, int] = {}

        self.nb_seen = 0
        self.nb_removed = 0
        self.n_pro = 0
        self.n_rep = 0
        self.n_opt = 0
        self.w_pro = 1.0
        self.w_rep = 1.0
        self.w_opt = 1.0
        self.dual = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add(self, x: np.ndarray, y: int, x_id: int, w: float = 1.0) -> Tuple[int, float]:
        """Run one ProcessNew step on (x, y, x_id) followed by adaptively
        scheduled ProcessOld / Optimize steps.

        Returns (predicted_class, dual_increase_from_processnew).
        """
        self.nb_seen += 1
        self._get_or_create_output(y)

        existing = self.patterns.get(x_id)
        pattern = existing if existing is not None else Pattern(x_id, x, y, w)

        t0 = _now()
        ypred, dual_inc = self._process(pattern, "new")
        self.dual += dual_inc
        duration = _now() - t0
        coeff = dual_inc / (10.0 * (1e-5 + duration))
        self.n_pro += 1
        self.w_pro = 0.05 * coeff + 0.95 * self.w_pro

        while True:
            wsum = self.w_pro + self.w_rep + self.w_opt
            floor = wsum / 20.0
            if self.w_pro < floor:
                self.w_pro = floor
            if self.w_rep < floor:
                self.w_rep = floor
            if self.w_opt < floor:
                self.w_opt = floor
            wsum = self.w_pro + self.w_rep + self.w_opt
            r = self._rng.random() * wsum
            if r <= self.w_pro:
                break
            elif r <= self.w_pro + self.w_rep:
                t0 = _now()
                di = self._reprocess()
                self.dual += di
                duration = _now() - t0
                coeff = di / (1e-5 + duration)
                self.n_rep += 1
                self.w_rep = 0.05 * coeff + 0.95 * self.w_rep
            else:
                t0 = _now()
                di = self._optimize()
                self.dual += di
                duration = _now() - t0
                coeff = di / (1e-5 + duration)
                self.n_opt += 1
                self.w_opt = 0.05 * coeff + 0.95 * self.w_opt

        if self.nb_seen % self.cleanup_every == 0:
            self.nb_removed += self._cleanup()

        return ypred, dual_inc

    def predict(self, x: np.ndarray) -> int:
        best_y, best_score = None, -np.inf
        for y, out in self.outputs.items():
            s = out.score(x)
            if s > best_score:
                best_score, best_y = s, y
        return best_y

    def class_scores(self, x: np.ndarray) -> Dict[int, float]:
        """Return linear decision scores keyed by class label."""
        return {y: out.score(x) for y, out in self.outputs.items()}

    def compute_gap(self) -> float:
        """Compute duality-gap diagnostic over the current working set."""
        sum_sl = 0.0
        sum_bi = 0.0
        for x_id in self._pattern_ids:
            p = self.patterns[x_id]
            out = self.outputs.get(p.y)
            if out is None:
                continue
            sum_bi += out.get_beta(x_id)
            gi = out.gradient(p.x, is_true_class=True)
            gmin = np.inf
            for y2, out2 in self.outputs.items():
                if y2 != p.y and out2.is_support(x_id):
                    g = out2.gradient(p.x, is_true_class=False)
                    if g < gmin:
                        gmin = g
            if np.isfinite(gmin):
                sum_sl += max(0.0, gi - gmin) * (self.C * p.w)
        return max(0.0, self.get_w2() + sum_sl - sum_bi)

    def get_dual(self) -> float:
        """Recompute dual objective directly from current (w, beta) state."""
        sum_beta_true = 0.0
        for x_id in self._pattern_ids:
            p = self.patterns[x_id]
            out = self.outputs.get(p.y)
            if out is not None:
                sum_beta_true += out.get_beta(x_id)
        return sum_beta_true - self.get_w2() / 2.0

    def get_nsv(self) -> int:
        return sum(out.get_nsv() for out in self.outputs.values())

    def get_w2(self) -> float:
        return sum(out.get_w2() for out in self.outputs.values())

    # ------------------------------------------------------------------
    # Internal optimization step
    # ------------------------------------------------------------------

    def _process(self, pattern: Pattern, ptype: str) -> Tuple[int, float]:
        x, y, x_id, wgt = pattern.x, pattern.y, pattern.x_id, pattern.w

        grads: List[Tuple[int, float]] = []
        scores: List[Tuple[int, float]] = []
        for cls, out in self.outputs.items():
            if ptype == "optimize" and not out.is_support(x_id):
                continue
            is_true = cls == y
            g = out.gradient(x, is_true)
            grads.append((cls, g))
            scores.append((cls, (1.0 - g) if is_true else -g))

        if not grads:
            return y, 0.0

        ypred = max(scores, key=lambda t: t[1])[0]
        grads_desc = sorted(grads, key=lambda t: -t[1])

        yp = out_p = None
        g_yp = 0.0
        for cls, g in grads_desc:
            out = self.outputs[cls]
            support = (ptype == "optimize") or out.is_support(x_id)
            goodclass = cls == y
            cap = self.C * wgt if goodclass else 0.0
            if (not support and goodclass) or (support and out.get_beta(x_id) < cap):
                yp, g_yp, out_p = cls, g, out
                break
        if yp is None:
            return ypred, 0.0

        ym = out_m = None
        g_ym = 0.0
        for cls, g in reversed(grads_desc):
            out = self.outputs[cls]
            support = (ptype == "optimize") or out.is_support(x_id)
            goodclass = cls == y
            if (not goodclass) or (support and out.get_beta(x_id) > 0.0):
                ym, g_ym, out_m = cls, g, out
                break
        if ym is None:
            return ypred, 0.0

        if (g_yp - g_ym) < self.tau:
            return ypred, 0.0

        if ptype == "new":
            self._insert_pattern(pattern)

        kii = float(x @ x)
        if kii <= 0.0:
            return ypred, 0.0

        lam = (g_yp - g_ym) / (2.0 * kii)
        if ptype == "optimize" or out_p.is_support(x_id):
            beta_p = out_p.get_beta(x_id)
            if yp == y:
                lam = min(lam, self.C * wgt - beta_p)
            else:
                lam = min(lam, abs(beta_p))
        else:
            lam = min(lam, self.C * wgt)

        out_p.update(x, lam, x_id)
        out_m.update(x, -lam, x_id)
        dual_increase = lam * ((g_yp - g_ym) - lam * kii)
        return ypred, dual_increase

    def _reprocess(self) -> float:
        if not self._pattern_ids:
            return 0.0
        for _ in range(10):
            _, di = self._process(self._sample_pattern(), "old")
            if di != 0.0:
                return di
        return 0.0

    def _optimize(self) -> float:
        if not self._pattern_ids:
            return 0.0
        total = 0.0
        for _ in range(10):
            _, di = self._process(self._sample_pattern(), "optimize")
            total += di
        return total

    def _cleanup(self) -> int:
        removed = 0
        for x_id in list(self._pattern_ids):
            p = self.patterns[x_id]
            out = self.outputs.get(p.y)
            if out is None or not out.is_support(x_id):
                self._remove_pattern(x_id)
                removed += 1
        return removed

    # ------------------------------------------------------------------
    # Working-set bookkeeping
    # ------------------------------------------------------------------

    def _get_or_create_output(self, y: int) -> LaRankOutput:
        out = self.outputs.get(y)
        if out is None:
            out = LaRankOutput(self.dim)
            self.outputs[y] = out
        return out

    def _insert_pattern(self, pattern: Pattern) -> None:
        if pattern.x_id in self.patterns:
            self.patterns[pattern.x_id] = pattern
            return
        self.patterns[pattern.x_id] = pattern
        self._id_to_pos[pattern.x_id] = len(self._pattern_ids)
        self._pattern_ids.append(pattern.x_id)

    def _remove_pattern(self, x_id: int) -> None:
        pos = self._id_to_pos.pop(x_id, None)
        if pos is None:
            return
        last_id = self._pattern_ids[-1]
        self._pattern_ids[pos] = last_id
        self._id_to_pos[last_id] = pos
        self._pattern_ids.pop()
        del self.patterns[x_id]
        for out in self.outputs.values():
            out.beta.pop(x_id, None)

    def _sample_pattern(self) -> Pattern:
        idx = self._rng.integers(0, len(self._pattern_ids))
        return self.patterns[self._pattern_ids[idx]]


def _now() -> float:
    return time.perf_counter()
