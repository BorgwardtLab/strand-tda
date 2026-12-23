"""Unit + smoke tests for the developmental contrast modules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


# ------------------------------------------------------------------- cohort

def _phen(rows):
    return pd.DataFrame(rows)


def test_label_developmental_filters_to_td():
    from abide.developmental_cohort import label_developmental
    phen = _phen([
        {"DX_GROUP": 1, "AGE_AT_SCAN": 9.0},   # ASD child — excluded
        {"DX_GROUP": 2, "AGE_AT_SCAN": 9.0},   # TD child
        {"DX_GROUP": 2, "AGE_AT_SCAN": 15.0},  # TD adolescent — excluded
        {"DX_GROUP": 2, "AGE_AT_SCAN": 25.0},  # TD adult
        {"DX_GROUP": 2, "AGE_AT_SCAN": np.nan}, # missing age — excluded
    ])
    lab = label_developmental(phen)
    assert list(lab) == [pd.NA, "child", pd.NA, "adult", pd.NA]


def test_label_developmental_age_boundaries():
    from abide.developmental_cohort import label_developmental
    # 13.0 should be neither child nor adult; 18.0 should be adult.
    phen = _phen([
        {"DX_GROUP": 2, "AGE_AT_SCAN": 12.99},
        {"DX_GROUP": 2, "AGE_AT_SCAN": 13.0},
        {"DX_GROUP": 2, "AGE_AT_SCAN": 17.99},
        {"DX_GROUP": 2, "AGE_AT_SCAN": 18.0},
    ])
    lab = label_developmental(phen).tolist()
    assert lab == ["child", pd.NA, pd.NA, "adult"]


# ----------------------------------------------------------------------- R&T

def _make_diagram(rng, n=15, scale=1.0):
    births = rng.uniform(0, 0.5 * scale, n)
    deaths = births + rng.exponential(0.3 * scale, n)
    return {0: np.empty((0, 2)), 1: np.column_stack([births, deaths])}


def test_rt_loss_is_nonneg_under_separation():
    """Energy distance is non-negative when groups differ on a metric."""
    from abide.rt_test import _rt_loss
    rng = np.random.default_rng(0)
    # Distance matrix: A clusters near 0, B clusters near 5, in 1-D.
    a = rng.normal(0, 0.1, 20)
    b = rng.normal(5, 0.1, 20)
    pts = np.concatenate([a, b])
    D = np.abs(pts[:, None] - pts[None, :])
    L = _rt_loss(D, n_a=20)
    assert L > 4.0  # should be ~ 5 (energy distance ≈ 2*|μa - μb|)


def test_rt_loss_near_zero_under_null():
    from abide.rt_test import _rt_loss
    rng = np.random.default_rng(0)
    pts = rng.normal(0, 1, 60)
    D = np.abs(pts[:, None] - pts[None, :])
    losses = []
    for seed in range(50):
        perm = np.random.default_rng(seed).permutation(60)
        Dp = D[np.ix_(perm, perm)]
        losses.append(_rt_loss(Dp, n_a=30))
    # Permuted null should center near zero.
    assert abs(np.mean(losses)) < 0.2


@pytest.mark.slow
def test_rt_two_sample_null_calibration(tmp_path):
    """Type I rate ~ 5% under exchangeability, full integration through wasserstein."""
    from abide.rt_test import rt_two_sample
    rng = np.random.default_rng(0)
    rejected = 0
    n_trials = 30
    for trial in range(n_trials):
        a = [_make_diagram(rng) for _ in range(12)]
        b = [_make_diagram(rng) for _ in range(12)]
        res = rt_two_sample(a, b, dim=1, n_permutations=199,
                            seed=trial, n_jobs=4)
        if res.pvalue < 0.05:
            rejected += 1
    # Allow a generous CI: 30 trials at 5% nominal → expected 1.5 rejections,
    # 95% bound is roughly 5; assert below 7 to keep the test stable.
    assert rejected <= 7, f"Type I high: {rejected}/{n_trials}"


@pytest.mark.slow
def test_rt_two_sample_detects_alternative(tmp_path):
    from abide.rt_test import rt_two_sample
    rng = np.random.default_rng(0)
    a = [_make_diagram(rng, scale=1.0) for _ in range(12)]
    b = [_make_diagram(rng, scale=3.0) for _ in range(12)]
    res = rt_two_sample(a, b, dim=1, n_permutations=199, seed=0, n_jobs=4)
    assert res.pvalue < 0.05


def test_rt_distance_cache_roundtrip(tmp_path):
    """The cache reproduces the exact distance matrix it stored."""
    from abide.rt_test import (
        compute_pairwise_wasserstein,
        load_or_compute_distance_matrix,
    )
    rng = np.random.default_rng(0)
    diags = [_make_diagram(rng, n=8) for _ in range(6)]
    cache = tmp_path / "D.npz"
    D1 = load_or_compute_distance_matrix(diags, dim=1, cache_path=cache, n_jobs=2)
    assert cache.exists()
    D2 = load_or_compute_distance_matrix(diags, dim=1, cache_path=cache, n_jobs=2)
    np.testing.assert_array_equal(D1, D2)
    # Symmetric, zero diagonal.
    assert np.allclose(D1, D1.T)
    assert np.allclose(np.diag(D1), 0)


# --------------------------------------------------------------- subset reuse

def test_sensitivity_filter_keeps_phen_aligned():
    """Empty-diagram filter must drop matching phen rows, or positional
    indices into cached Gram / W₁ matrices drift in run_scenario.
    """
    from abide.developmental_cohort import filter_aligned as _filter_aligned
    diagrams = [
        {0: np.array([[0.0, 1.0]]), 1: np.empty((0, 2))},          # ok
        {0: np.empty((0, 2)), 1: np.empty((0, 2))},                 # empty
        {0: np.array([[0.0, 0.5]]), 1: np.array([[0.1, 0.3]])},    # ok
    ]
    phen = pd.DataFrame({"subject_id": ["s1", "s2", "s3"], "x": [1, 2, 3]})
    d, p = _filter_aligned(diagrams, phen, dims=(0, 1))
    assert len(d) == len(p) == 2
    assert list(p["subject_id"]) == ["s1", "s3"]


def test_rt_subset_matches_full_recompute():
    """Sub-indexing the full distance matrix yields the same loss as a fresh
    compute on the subset — guards against the sensitivity reuse path
    silently disagreeing with a primary recompute.
    """
    from abide.rt_test import _rt_loss
    rng = np.random.default_rng(0)
    pts = np.concatenate([rng.normal(0, 1, 20), rng.normal(2, 1, 20)])
    D = np.abs(pts[:, None] - pts[None, :])
    keep_a = np.array([0, 1, 2, 4, 5])
    keep_b = np.array([20, 21, 22, 25])
    abs_idx = np.concatenate([keep_a, keep_b])
    D_sub = D[np.ix_(abs_idx, abs_idx)]
    L_sub = _rt_loss(D_sub, n_a=len(keep_a))
    # Recompute on the subset directly:
    pts_sub = pts[abs_idx]
    D_sub2 = np.abs(pts_sub[:, None] - pts_sub[None, :])
    L_sub2 = _rt_loss(D_sub2, n_a=len(keep_a))
    assert np.isclose(L_sub, L_sub2)
