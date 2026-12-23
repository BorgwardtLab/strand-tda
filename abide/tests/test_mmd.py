"""Unit + calibration tests for abide/mmd_test.py.

These tests use a simple synthetic RBF kernel on diagrams collapsed to a
scalar summary (total persistence), which is enough to validate the
Gram-matrix → MMD² → permutation → asymptotic pipeline independently of
GUDHI's SWK/PSSK implementations.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import BaseEstimator, TransformerMixin

from abide.mmd_test import mmd_two_sample, _biased_mmd2_from_gram


class _TotalPersistenceRBF(BaseEstimator, TransformerMixin):
    """Toy kernel: map each diagram to its total H1 persistence, then RBF."""

    def __init__(self, bandwidth=1.0):
        self.bandwidth = bandwidth

    def _summary(self, X):
        vals = []
        for d in X:
            pts = d.get(1, np.empty((0, 2)))
            vals.append((pts[:, 1] - pts[:, 0]).sum() if len(pts) else 0.0)
        return np.asarray(vals, dtype=np.float64)

    def fit(self, X, y=None):
        self.ref_ = self._summary(X)
        return self

    def transform(self, X):
        s = self._summary(X)
        diff = s[:, None] - self.ref_[None, :]
        return np.exp(-(diff ** 2) / (2 * self.bandwidth ** 2))


def _synthetic_diagram(n_points, persistence_loc, rng):
    births = rng.uniform(0.0, 0.5, size=n_points)
    deaths = births + rng.exponential(persistence_loc, size=n_points)
    return {0: np.empty((0, 2)), 1: np.column_stack([births, deaths])}


def test_biased_mmd2_zero_for_identical_groups():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(10)
    combined = np.concatenate([x, x])  # group A == group B
    K = np.exp(-((combined[:, None] - combined[None, :]) ** 2))
    # A and B are literally the same 10 points → biased MMD² == 0
    assert abs(_biased_mmd2_from_gram(K, n_a=10)) < 1e-12


def test_mmd_detects_real_difference():
    rng = np.random.default_rng(1)
    # Group A: short persistence; Group B: 4x longer
    a = [_synthetic_diagram(20, 0.05, rng) for _ in range(40)]
    b = [_synthetic_diagram(20, 0.20, rng) for _ in range(40)]
    result = mmd_two_sample(
        a, b,
        kernel=_TotalPersistenceRBF(bandwidth=0.5),
        kernel_name="toy_rbf",
        n_permutations=500,
        compute_asymptotic=True,
        seed=42,
    )
    assert result.mmd_squared > 0
    assert result.pvalue_permutation < 0.05, result
    # Asymptotic should broadly agree
    assert result.pvalue_asymptotic < 0.2


def test_mmd_calibration_under_null():
    """Under H0 (both groups same distribution), rejection ≈ nominal α."""
    rng = np.random.default_rng(2)
    n_trials = 60
    rejections = 0
    for t in range(n_trials):
        a = [_synthetic_diagram(15, 0.1, rng) for _ in range(25)]
        b = [_synthetic_diagram(15, 0.1, rng) for _ in range(25)]
        result = mmd_two_sample(
            a, b,
            kernel=_TotalPersistenceRBF(bandwidth=0.5),
            kernel_name="toy_rbf",
            n_permutations=200,
            compute_asymptotic=False,
            seed=1000 + t,
        )
        if result.pvalue_permutation < 0.05:
            rejections += 1
    # 60 trials at α=0.05 ~ rejection rate in [0, 0.2] most of the time
    assert rejections <= 0.25 * n_trials, (
        f"Calibration too loose: {rejections}/{n_trials} reject at α=0.05"
    )


def test_mmd_raises_on_empty_group():
    with pytest.raises(ValueError):
        mmd_two_sample([], [{0: np.empty((0, 2)), 1: np.empty((0, 2))}],
                       kernel=_TotalPersistenceRBF())
