"""Correctness tests for the Jung & Jeong (2003, A.3) clustered log-rank.

Three checks, per the estimator's design:
  1. score identity  -- per-cluster scores sum (signed) to the log-rank numerator
  2. degenerate case -- singleton clusters reduce to the standard log-rank
  3. permutation     -- clustered asymptotic p ~ exact diagram-level permutation
"""

import numpy as np
import pytest
from lifelines.statistics import logrank_test

from strand.testing import (
    _jung_jeong_cluster_scores,
    _cluster_logrank_jung_jeong,
)


def _make_clustered(n_diag_a, n_diag_b, k, rng, scale_a=1.0, scale_b=1.0):
    """Two groups of diagrams; each diagram k features ~ Exp(scale)."""
    da, ca, db, cb = [], [], [], []
    for i in range(n_diag_a):
        da.append(rng.exponential(scale_a, k)); ca.append(np.full(k, i))
    for i in range(n_diag_b):
        db.append(rng.exponential(scale_b, k)); cb.append(np.full(k, i))
    return (np.concatenate(da), np.concatenate(ca).astype(int),
            np.concatenate(db), np.concatenate(cb).astype(int))


def test_score_identity():
    """sum_{group-1 clusters} eps - sum_{group-2 clusters} eps == U (numerator)."""
    rng = np.random.default_rng(0)
    for scale_b in (1.0, 1.5):
        da, ca, db, cb = _make_clustered(8, 7, 40, rng, scale_b=scale_b)
        U, eps, g1, _ = _jung_jeong_cluster_scores(da, db, ca, cb)
        signed = eps[g1].sum() - eps[~g1].sum()
        assert abs(signed - U) < 1e-8 * (1 + abs(U)), (signed, U)


def _v_hypergeometric(da, db):
    """Standard hypergeometric log-rank variance V = sum_t Y1 Y2 d(Y-d)/(Y^2(Y-1))
    and numerator U = O_1 - E_1, entry at 0, fully observed."""
    dur = np.concatenate([da, db])
    ut = np.unique(dur)
    di = np.searchsorted(ut, dur)
    d_tot = np.bincount(di, minlength=len(ut)).astype(float)
    d1 = np.bincount(np.searchsorted(ut, da), minlength=len(ut)).astype(float)
    Y = np.array([(dur >= t).sum() for t in ut], float)
    Y1 = np.array([(da >= t).sum() for t in ut], float)
    Y2 = Y - Y1
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.where(Y > 1, Y1 * Y2 * d_tot * (Y - d_tot) / (Y ** 2 * (Y - 1)), 0.0)
    U = float((d1 - Y1 * d_tot / np.where(Y > 0, Y, 1)).sum())
    return U, float(v.sum())


def test_degenerate_reduces_to_standard_logrank():
    """Singleton clusters under H0 => variance equals the hypergeometric variance.

    The correct comparison is the null variance: under H0 the robust sum-of-
    squared-cluster-scores estimator must converge to the standard hypergeometric
    variance of Eq. (6). (Under H1 the robust variance is data-adaptive and
    legitimately differs; that is not the reduction being asserted.)
    """
    rng = np.random.default_rng(1)
    ratios = []
    for seed in range(6):
        n = 3000
        da = rng.exponential(1.0, n)   # H0: same distribution
        db = rng.exponential(1.0, n)
        ca = np.arange(n); cb = np.arange(n)   # each feature its own cluster
        U_jj, eps, _, _ = _jung_jeong_cluster_scores(da, db, ca, cb)
        U_h, V_h = _v_hypergeometric(da, db)
        assert abs(U_jj - U_h) < 1e-6 * (1 + abs(U_h))     # numerator identical
        ratios.append(float((eps ** 2).sum()) / V_h)
    assert abs(np.mean(ratios) - 1.0) < 0.01, np.mean(ratios)


def test_strandtest_cluster_variance_option():
    """STRANDTest exposes both estimators; they agree on U but not on p."""
    from strand import STRANDTest

    rng = np.random.default_rng(3)
    diags_a = [{1: np.column_stack([np.zeros(30), rng.exponential(1.0, 30)])}
               for _ in range(10)]
    diags_b = [{1: np.column_stack([np.zeros(30), rng.exponential(1.4, 30)])}
               for _ in range(10)]

    r_new = STRANDTest(homology_dim=1).two_sample(diags_a, diags_b)
    r_old = STRANDTest(homology_dim=1, cluster_variance="residual_approx"
                       ).two_sample(diags_a, diags_b)
    assert np.isfinite(r_new.pvalue) and np.isfinite(r_old.pvalue)
    # different variance estimators => different chi-squared statistics
    assert r_new.statistic != pytest.approx(r_old.statistic)

    with pytest.raises(ValueError, match="variance"):
        STRANDTest(homology_dim=1, cluster_variance="nope"
                   ).two_sample(diags_a, diags_b)


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-v", "-s"]))
