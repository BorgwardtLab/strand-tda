"""Robinson & Turner 2017 permutation test on persistence diagrams.

The classical non-parametric two-sample test for persistence diagrams: build
a pairwise Wasserstein distance matrix on all diagrams, then test whether
the within-group distances are smaller than between-group distances under
the random label permutation null.

Loss function (energy-distance form for a metric on diagrams):

    L = 2 * mean_{i in A, j in B} W(d_i, d_j)
      - mean_{i!=j, both in A} W(d_i, d_j)
      - mean_{i!=j, both in B} W(d_i, d_j)

This is the standard Székely-Rizzo energy distance applied to W₁: under H0
it concentrates near 0, under H1 it is positive. P-value is the fraction of
permutation losses ≥ observed. (Note: an MMD-style sign with a distance —
not a kernel — is the wrong form and gives a one-sided test that rejects
under the null.)

Uses persim.wasserstein (W₁ with L² ground metric, Hungarian matching) for
the pairwise distance. For a fixed cohort the (N, N) distance matrix is
cached to disk so the permutation test (O(B*N²)) and downstream sensitivity
scenarios (which just sub-index the matrix) are fast.

Reference: Robinson, A. & Turner, K. (2017). Hypothesis testing for
topological data analysis. Journal of Applied and Computational Topology.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np

log = logging.getLogger(__name__)


@dataclass
class RTTestResult:
    statistic: float
    pvalue_permutation: float
    n_permutations: int
    n_a: int
    n_b: int
    seed: int

    @property
    def pvalue(self) -> float:
        return self.pvalue_permutation


def _diagram_for_dim(diagram: dict, dim: int) -> np.ndarray:
    """Extract the (n, 2) array for a single homology dim, finite deaths only."""
    pts = diagram.get(dim)
    if pts is None or len(pts) == 0:
        return np.empty((0, 2), dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] < 2:
        return np.empty((0, 2), dtype=np.float64)
    finite = np.isfinite(pts[:, 1])
    return pts[finite, :2]


def compute_pairwise_wasserstein(
    diagrams: List[dict],
    dim: int,
    n_jobs: int = -1,
) -> np.ndarray:
    """Compute the (N, N) symmetric W₁ distance matrix for a single dim.

    Diagonal is zero. Empty diagrams contribute zero distance against each
    other but a positive distance to non-empty ones (= total persistence of
    the non-empty one, since persim matches the missing points to the
    diagonal).
    """
    from joblib import Parallel, delayed
    from persim import wasserstein

    arrays = [_diagram_for_dim(d, dim) for d in diagrams]
    N = len(arrays)

    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    log.info("R&T: computing %d pairwise W₁ distances (dim=%d, N=%d)",
             len(pairs), dim, N)

    def _one(i, j):
        return i, j, float(wasserstein(arrays[i], arrays[j]))

    results = Parallel(n_jobs=n_jobs, verbose=5)(
        delayed(_one)(i, j) for i, j in pairs
    )

    D = np.zeros((N, N), dtype=np.float64)
    for i, j, w in results:
        D[i, j] = D[j, i] = w
    return D


def load_or_compute_distance_matrix(
    diagrams: List[dict],
    dim: int,
    cache_path: Path,
    n_jobs: int = -1,
) -> np.ndarray:
    """Load (N, N) Wasserstein distance matrix from cache, computing on miss.

    The cache key is implicitly the diagram order — callers must pass the
    same ordering across runs. The shape is checked before reuse.
    """
    cache_path = Path(cache_path)
    N = len(diagrams)
    if cache_path.exists():
        arr = np.load(cache_path)
        if arr["D"].shape == (N, N):
            log.info("Reusing cached W₁ distance matrix from %s", cache_path)
            return arr["D"]
        log.warning(
            "Cached W₁ matrix at %s has shape %s != expected (%d, %d) — recomputing",
            cache_path, arr["D"].shape, N, N,
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    D = compute_pairwise_wasserstein(diagrams, dim, n_jobs=n_jobs)
    np.savez_compressed(cache_path, D=D)
    log.info("Cached W₁ distance matrix to %s", cache_path)
    return D


def _rt_loss(D: np.ndarray, n_a: int) -> float:
    """Energy distance on a precomputed pairwise distance matrix.

    Excludes diagonal from within-group means (self-distances are 0 by
    construction and would deflate the estimate).
    """
    N = D.shape[0]
    assert 0 < n_a < N
    n_b = N - n_a
    a, b = slice(0, n_a), slice(n_a, N)

    if n_a > 1:
        sum_aa = D[a, a].sum() - np.trace(D[a, a])
        mean_aa = sum_aa / (n_a * (n_a - 1))
    else:
        mean_aa = 0.0

    if n_b > 1:
        sum_bb = D[b, b].sum() - np.trace(D[b, b])
        mean_bb = sum_bb / (n_b * (n_b - 1))
    else:
        mean_bb = 0.0

    mean_ab = D[a, b].mean()
    return float(2.0 * mean_ab - mean_aa - mean_bb)


def rt_two_sample(
    diagrams_a: List[dict],
    diagrams_b: List[dict],
    dim: int,
    cache_path: Optional[Path] = None,
    n_permutations: int = 1000,
    seed: int = 42,
    n_jobs: int = -1,
    precomputed_distance: Optional[np.ndarray] = None,
) -> RTTestResult:
    """Robinson-Turner permutation test on a single homology dim.

    Parameters
    ----------
    diagrams_a, diagrams_b
        Persistence-diagram dicts. The combined order [A, B] defines the
        index layout of the cached distance matrix.
    cache_path
        Where to store / read the (N, N) Wasserstein matrix.
    precomputed_distance
        If provided, skip computation and use this matrix directly.
    """
    n_a, n_b = len(diagrams_a), len(diagrams_b)
    if n_a == 0 or n_b == 0:
        raise ValueError(f"Both groups must be non-empty (got n_a={n_a}, n_b={n_b})")

    combined = list(diagrams_a) + list(diagrams_b)

    if precomputed_distance is not None:
        D = np.asarray(precomputed_distance, dtype=np.float64)
        if D.shape != (n_a + n_b, n_a + n_b):
            raise ValueError(
                f"precomputed_distance shape {D.shape} != ({n_a + n_b}, {n_a + n_b})"
            )
    elif cache_path is not None:
        D = load_or_compute_distance_matrix(combined, dim, cache_path, n_jobs=n_jobs)
    else:
        D = compute_pairwise_wasserstein(combined, dim, n_jobs=n_jobs)

    observed = _rt_loss(D, n_a)

    rng = np.random.default_rng(seed)
    null = np.empty(n_permutations, dtype=np.float64)
    N = D.shape[0]
    for i in range(n_permutations):
        perm = rng.permutation(N)
        Dp = D[np.ix_(perm, perm)]
        null[i] = _rt_loss(Dp, n_a)

    pval = float(((null >= observed).sum() + 1) / (n_permutations + 1))

    return RTTestResult(
        statistic=observed,
        pvalue_permutation=pval,
        n_permutations=n_permutations,
        n_a=n_a,
        n_b=n_b,
        seed=seed,
    )
