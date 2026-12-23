"""Kernel two-sample MMD test for persistence diagrams.

Given two groups of diagrams and a PSD kernel (sklearn-style, returning a
Gram matrix from ``fit(X).transform(X)``), compute the biased MMD² statistic
and two p-values:

* Permutation p-value (primary): shuffle the group labels of the rows/columns
  of the precomputed Gram matrix. This is exact (Type-I correct) up to the
  number of permutations.

* Asymptotic p-value (sensitivity check): under H0 the scaled biased MMD²
  converges to Σᵢ λᵢ χ²₁(1), where λᵢ are eigenvalues of the centered Gram
  scaled by 1/N (Gretton et al. 2009, 2012).

The caller is responsible for supplying a kernel instantiated on a single
homology dimension (e.g. ``GUDHISlicedWassersteinKernel(homology_dims=(1,))``)
so the returned p-values are per-dimension, matching STRAND's slicing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np


@dataclass
class MMDTestResult:
    mmd_squared: float
    pvalue_permutation: float
    pvalue_asymptotic: float
    n_permutations: int
    kernel_name: str
    n_a: int
    n_b: int
    seed: int

    @property
    def pvalue(self) -> float:
        """Primary p-value (permutation)."""
        return self.pvalue_permutation


def _biased_mmd2_from_gram(K: np.ndarray, n_a: int) -> float:
    """Biased MMD² = mean(K_XX) + mean(K_YY) - 2 mean(K_XY)."""
    k_xx = K[:n_a, :n_a]
    k_yy = K[n_a:, n_a:]
    k_xy = K[:n_a, n_a:]
    return float(k_xx.mean() + k_yy.mean() - 2.0 * k_xy.mean())


def _permutation_null(
    K: np.ndarray,
    n_a: int,
    n_permutations: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Permutation null by shuffling row/col indices of the Gram matrix."""
    N = K.shape[0]
    null = np.empty(n_permutations, dtype=np.float64)
    for i in range(n_permutations):
        perm = rng.permutation(N)
        Kp = K[np.ix_(perm, perm)]
        null[i] = _biased_mmd2_from_gram(Kp, n_a)
    return null


def _asymptotic_pvalue(
    K: np.ndarray,
    n_a: int,
    observed_mmd2: float,
    n_draws: int,
    rng: np.random.Generator,
) -> float:
    """Gretton 2009/2012 spectral null: Σᵢ λᵢ χ²₁."""
    N = K.shape[0]
    H = np.eye(N) - np.ones((N, N)) / N
    K_centered = H @ K @ H
    K_centered = 0.5 * (K_centered + K_centered.T)  # enforce symmetry
    eigvals = np.linalg.eigvalsh(K_centered)
    eigvals = np.clip(eigvals, 0.0, None) / N

    # Draw from Σᵢ λᵢ χ²₁. n * MMD² ~ this null (use n_a * n_b / N as effective n).
    n_b = N - n_a
    scale = (n_a * n_b) / N
    chi2 = rng.chisquare(df=1, size=(n_draws, len(eigvals)))
    draws = chi2 @ eigvals  # (n_draws,)
    threshold = scale * observed_mmd2
    return float((draws >= threshold).mean())


def mmd_two_sample(
    diagrams_a: List[dict],
    diagrams_b: List[dict],
    kernel,
    kernel_name: str = "kernel",
    n_permutations: int = 1000,
    compute_asymptotic: bool = True,
    n_asymptotic_draws: int = 10_000,
    seed: int = 42,
    precomputed_gram: Optional[np.ndarray] = None,
) -> MMDTestResult:
    """Biased MMD² two-sample test with permutation + asymptotic p-values.

    Parameters
    ----------
    diagrams_a, diagrams_b
        Two lists of persistence-diagram dicts.
    kernel
        Sklearn-style PSD kernel whose ``fit(combined).transform(combined)``
        returns the (N, N) Gram matrix. For single-dimension analysis,
        instantiate with ``homology_dims=(d,)``.
    precomputed_gram
        If provided, skip fitting the kernel and use this Gram directly.
        Useful for caching between dimensions or for tests.
    """
    n_a = len(diagrams_a)
    n_b = len(diagrams_b)
    if n_a == 0 or n_b == 0:
        raise ValueError(f"Both groups must be non-empty (got n_a={n_a}, n_b={n_b})")

    combined = list(diagrams_a) + list(diagrams_b)

    if precomputed_gram is None:
        kernel.fit(combined)
        K = np.asarray(kernel.transform(combined), dtype=np.float64)
    else:
        K = np.asarray(precomputed_gram, dtype=np.float64)
    if K.shape != (n_a + n_b, n_a + n_b):
        raise ValueError(
            f"Gram matrix shape {K.shape} does not match n_a+n_b={n_a + n_b}"
        )

    observed = _biased_mmd2_from_gram(K, n_a)

    rng = np.random.default_rng(seed)
    null = _permutation_null(K, n_a, n_permutations, rng)
    # Two-sided is irrelevant for biased MMD² (non-negative under alternative).
    pval_perm = float(((null >= observed).sum() + 1) / (n_permutations + 1))

    pval_asym = float("nan")
    if compute_asymptotic:
        pval_asym = _asymptotic_pvalue(K, n_a, observed, n_asymptotic_draws, rng)

    return MMDTestResult(
        mmd_squared=observed,
        pvalue_permutation=pval_perm,
        pvalue_asymptotic=pval_asym,
        n_permutations=n_permutations,
        kernel_name=kernel_name,
        n_a=n_a,
        n_b=n_b,
        seed=seed,
    )
