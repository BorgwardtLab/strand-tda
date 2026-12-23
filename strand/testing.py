"""STRAND Test: Hypothesis testing for comparing persistence diagrams."""

import sys
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from lifelines import KaplanMeierFitter, CoxPHFitter
from lifelines.statistics import logrank_test, multivariate_logrank_test
from dataclasses import dataclass, field

# Python 3.8+ compatibility
if sys.version_info >= (3, 8):
    from typing import Literal, List, Tuple, Optional, Union
else:
    try:
        from typing_extensions import Literal
    except ImportError:
        Literal = str
    from typing import List, Tuple, Optional, Union

from ._parsers import parse_diagram, DiagramLike


# =============================================================================
# FAST LOG-RANK FOR PERMUTATIONS
# =============================================================================

def _precompute_logrank_tables(
    durations: np.ndarray,
    entry_times: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Precompute event-time index arrays and global risk/death counts.

    Returns d_idx, e_idx (length-N indices into the unique event-time grid),
    Y_total and d_total at each unique time, and a ``valid`` mask selecting
    times with Y_total >= 2 and d_total >= 1. Memory is O(N + T), avoiding
    the (N, T) at-risk matrix used previously.
    """
    n = len(durations)
    durations = np.asarray(durations, dtype=np.float64)
    if entry_times is None:
        entry_times = np.zeros(n, dtype=np.float64)
    else:
        entry_times = np.asarray(entry_times, dtype=np.float64)

    unique_times = np.unique(durations)
    T = len(unique_times)

    d_idx = np.searchsorted(unique_times, durations)
    e_idx = np.searchsorted(unique_times, entry_times, side="left")

    d_total = np.bincount(d_idx, minlength=T).astype(np.float64)
    delta = np.zeros(T + 1, dtype=np.int64)
    np.add.at(delta, e_idx, 1)
    np.add.at(delta, d_idx + 1, -1)
    Y_total = np.cumsum(delta[:T]).astype(np.float64)

    valid = (Y_total >= 2) & (d_total >= 1)

    return d_idx, e_idx, Y_total, d_total, valid


def _logrank_stat_from_tables(
    group_mask: np.ndarray,
    d_idx: np.ndarray,
    e_idx: np.ndarray,
    Y_total: np.ndarray,
    d_total: np.ndarray,
    valid: np.ndarray,
) -> float:
    """Compute log-rank chi-squared statistic for one group assignment."""
    T = len(Y_total)
    d_idx_g = d_idx[group_mask]
    e_idx_g = e_idx[group_mask]

    d1 = np.bincount(d_idx_g, minlength=T).astype(np.float64)
    delta1 = np.zeros(T + 1, dtype=np.int64)
    np.add.at(delta1, e_idx_g, 1)
    np.add.at(delta1, d_idx_g + 1, -1)
    Y1 = np.cumsum(delta1[:T]).astype(np.float64)

    Y_v = Y_total[valid]
    d_v = d_total[valid]
    Y1_v = Y1[valid]
    d1_v = d1[valid]

    E1 = Y1_v * d_v / Y_v
    U = (d1_v - E1).sum()

    Y2 = Y_v - Y1_v
    V = (Y1_v * Y2 * d_v * (Y_v - d_v)) / (Y_v ** 2 * (Y_v - 1))
    V_sum = V.sum()

    if V_sum <= 0:
        return 0.0

    return U ** 2 / V_sum


def _permutation_logrank(
    durations_a: np.ndarray,
    durations_b: np.ndarray,
    entry_a: Optional[np.ndarray] = None,
    entry_b: Optional[np.ndarray] = None,
    n_permutations: int = 1000,
    seed: int = 42,
) -> Tuple[float, float]:
    """
    Permutation log-rank test.
    
    Computes the log-rank statistic on the observed data, then permutes
    group assignments (keeping group sizes fixed) to build an empirical
    null distribution. Valid regardless of within-group dependence
    structure, including structural dependence from the elder rule.
    
    Uses precomputed at-risk/dying matrices so each permutation requires
    only fast boolean indexing and summation.
    
    Parameters
    ----------
    durations_a, durations_b : arrays
        Event times for groups A and B.
    entry_a, entry_b : arrays, optional
        Left-truncation times.
    n_permutations : int
        Number of permutations.
    seed : int
        Random seed.
    
    Returns
    -------
    observed_stat : float
        Observed log-rank chi-squared statistic.
    perm_pvalue : float
        Permutation p-value with +1/+1 correction (Phipson & Smyth, 2010).
    """
    n_a = len(durations_a)
    n_total = n_a + len(durations_b)
    
    all_dur = np.concatenate([durations_a, durations_b])
    
    if entry_a is not None and entry_b is not None:
        all_entry = np.concatenate([entry_a, entry_b])
    else:
        all_entry = None
    
    d_idx, e_idx, Y_total, d_total, valid = _precompute_logrank_tables(
        all_dur, all_entry
    )

    obs_mask = np.zeros(n_total, dtype=bool)
    obs_mask[:n_a] = True
    observed_stat = _logrank_stat_from_tables(
        obs_mask, d_idx, e_idx, Y_total, d_total, valid
    )

    rng = np.random.default_rng(seed)
    count_ge = 0

    indices = np.arange(n_total)
    for _ in range(n_permutations):
        rng.shuffle(indices)
        perm_mask = np.zeros(n_total, dtype=bool)
        perm_mask[indices[:n_a]] = True

        perm_stat = _logrank_stat_from_tables(
            perm_mask, d_idx, e_idx, Y_total, d_total, valid
        )

        if perm_stat >= observed_stat:
            count_ge += 1
    
    perm_pvalue = (count_ge + 1) / (n_permutations + 1)
    
    return float(observed_stat), float(perm_pvalue)


# =============================================================================
# CLUSTERED LOG-RANK TEST
# =============================================================================

def _cluster_variance_residual_approx(
    durations_a: np.ndarray,
    durations_b: np.ndarray,
    cluster_ids_a: np.ndarray,
    cluster_ids_b: np.ndarray,
    entry_a: Optional[np.ndarray] = None,
    entry_b: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Cluster-robust log-rank with a martingale-residual variance approximation.

    Each persistence diagram is a cluster. The numerator is the standard
    log-rank score U = O_1 - E_1. The variance is approximated by
    V = sum_k (sum_{i in cluster k} m_i)^2, where m_i = 1 - Lambda_hat(d_i) is
    the group-1 feature's martingale residual.

    This is an APPROXIMATION and is retained only so previously reported numbers
    remain reproducible. It has two known deficiencies: (i) only group-1 clusters
    contribute to the variance (group-2 residuals are set to zero), and (ii) the
    per-feature term is the raw residual rather than the influence-function
    weight. Use `_cluster_logrank_jung_jeong` for the correct estimator.
    """
    from scipy.stats import chi2

    n_a, n_b = len(durations_a), len(durations_b)
    n_total = n_a + n_b

    durations = np.concatenate([durations_a, durations_b]).astype(np.float64)
    is_group0 = np.concatenate(
        [np.ones(n_a, dtype=bool), np.zeros(n_b, dtype=bool)]
    )

    max_id_a = int(cluster_ids_a.max()) + 1 if len(cluster_ids_a) > 0 else 0
    clusters = np.concatenate(
        [cluster_ids_a, cluster_ids_b + max_id_a]
    ).astype(np.int64)

    if entry_a is not None and entry_b is not None:
        entry_times = np.concatenate([entry_a, entry_b]).astype(np.float64)
    else:
        entry_times = np.zeros(n_total, dtype=np.float64)

    unique_times = np.unique(durations)
    T = len(unique_times)

    d_idx = np.searchsorted(unique_times, durations)
    e_idx = np.searchsorted(unique_times, entry_times, side="left")

    d_total = np.bincount(d_idx, minlength=T).astype(np.float64)
    delta = np.zeros(T + 1, dtype=np.int64)
    np.add.at(delta, e_idx, 1)
    np.add.at(delta, d_idx + 1, -1)
    Y_total = np.cumsum(delta[:T]).astype(np.float64)

    ratio = np.where(Y_total > 0, d_total / np.maximum(Y_total, 1.0), 0.0)
    cum_ratio = np.concatenate([[0.0], np.cumsum(ratio)])
    e_idx_clip = np.minimum(e_idx, d_idx + 1)
    R = cum_ratio[d_idx + 1] - cum_ratio[e_idx_clip]

    contrib = np.where(is_group0, 1.0 - R, 0.0)
    U_numerator = float(contrib.sum())

    cluster_idx = np.unique(clusters, return_inverse=True)[1]
    cluster_scores = np.bincount(cluster_idx, weights=contrib)
    V_robust = float((cluster_scores ** 2).sum())

    if V_robust <= 0:
        return 0.0, 1.0

    chi2_stat = U_numerator ** 2 / V_robust
    p_value = 1.0 - chi2.cdf(chi2_stat, df=1)

    return float(chi2_stat), float(p_value)


def _cluster_logrank_jung_jeong(
    durations_a: np.ndarray,
    durations_b: np.ndarray,
    cluster_ids_a: np.ndarray,
    cluster_ids_b: np.ndarray,
    entry_a: Optional[np.ndarray] = None,
    entry_b: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """
    Two-sample log-rank for clustered survival data (Jung & Jeong 2003, A.3).

    Each persistence diagram is a cluster and each topological feature is a
    fully observed event within it. Clusters are assigned wholly to a group,
    with arbitrary within-cluster dependence and variable cluster sizes -- the
    design for which the Jung & Jeong (2003) estimator is derived.

    Numerator: the standard log-rank score U = O_1 - E_1 (unchanged).

    Variance (Appendix A.3): a sum of squared per-cluster martingale integrals,

        V = sum_{k=1,2} sum_{i in group k} eps_{k,i}^2 ,
        eps_{k,i} = sum_{j in cluster (k,i)} Y_{3-k}(p_kij) / Y(p_kij)
                  - sum_{all (k',i',j')} Y_{k,i}(p) Y_{3-k}(p) / Y(p)^2
                  = sum_t (Y_{3-k}(t)/Y(t)) [ dN_{k,i}(t) - Y_{k,i}(t) dN(t)/Y(t) ] .

    The first term collects the events in cluster (k,i); the second is that
    cluster's at-risk contribution to the events of every diagram in both groups
    -- the compensator, with conditional mean zero. Restoring it fixes the two
    deficiencies of `_cluster_variance_residual_approx`: group-2 clusters now
    contribute, and each feature enters through the influence-function weight
    (c_i - Y_1(t)/Y(t)) rather than the raw residual.

    Returns (chi2 statistic, p-value), chi2 = U^2 / V against chi2 with 1 d.f.

    Reference: Jung SH, Jeong JH (2003). Rank tests for clustered survival data.
    Lifetime Data Analysis 9(1):21-33, Appendix A.3.
    """
    from scipy.stats import chi2

    U, eps, _, _ = _jung_jeong_cluster_scores(
        durations_a, durations_b, cluster_ids_a, cluster_ids_b, entry_a, entry_b
    )
    V = float((eps ** 2).sum())
    if V <= 0:
        return 0.0, 1.0
    chi2_stat = U * U / V
    p_value = 1.0 - chi2.cdf(chi2_stat, df=1)
    return float(chi2_stat), float(p_value)


def _jung_jeong_cluster_scores(
    durations_a: np.ndarray,
    durations_b: np.ndarray,
    cluster_ids_a: np.ndarray,
    cluster_ids_b: np.ndarray,
    entry_a: Optional[np.ndarray] = None,
    entry_b: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray, np.ndarray, int]:
    """Core of the Jung & Jeong (2003, A.3) test; exposed for testing.

    Returns
    -------
    U : float
        Standard log-rank numerator O_1 - E_1.
    eps : np.ndarray
        Per-cluster martingale integrals eps_{k,i} (one per diagram).
    is_group1_cluster : np.ndarray of bool
        Whether each (compact-indexed) cluster belongs to group 1.
    n_total : int
        Total number of features.

    Score identity: sum_{group-1 clusters} eps - sum_{group-2 clusters} eps == U.
    """
    n_a, n_b = len(durations_a), len(durations_b)
    n_total = n_a + n_b

    durations = np.concatenate([durations_a, durations_b]).astype(np.float64)
    is_group1 = np.concatenate(
        [np.ones(n_a, dtype=bool), np.zeros(n_b, dtype=bool)]
    )  # group 1 == group A
    max_id_a = int(cluster_ids_a.max()) + 1 if len(cluster_ids_a) > 0 else 0
    clusters = np.concatenate(
        [cluster_ids_a, cluster_ids_b + max_id_a]
    ).astype(np.int64)

    if entry_a is not None and entry_b is not None:
        entry_times = np.concatenate([entry_a, entry_b]).astype(np.float64)
    else:
        entry_times = np.zeros(n_total, dtype=np.float64)

    unique_times = np.unique(durations)
    T = len(unique_times)
    d_idx = np.searchsorted(unique_times, durations)
    e_idx = np.searchsorted(unique_times, entry_times, side="left")
    e_clip = np.minimum(e_idx, d_idx + 1)

    def _risk(mask: np.ndarray) -> np.ndarray:
        delta = np.zeros(T + 1, dtype=np.int64)
        np.add.at(delta, e_idx[mask], 1)
        np.add.at(delta, d_idx[mask] + 1, -1)
        return np.cumsum(delta[:T]).astype(np.float64)

    Y = _risk(np.ones(n_total, dtype=bool))
    Y1 = _risk(is_group1)
    Y2 = Y - Y1
    d_total = np.bincount(d_idx, minlength=T).astype(np.float64)
    Ysafe = np.where(Y > 0, Y, 1.0)

    # ---- numerator U = O_1 - E_1 (identical to the standard log-rank) ----
    ratio = np.where(Y > 0, d_total / Ysafe, 0.0)
    cum_ratio = np.concatenate([[0.0], np.cumsum(ratio)])
    R = cum_ratio[d_idx + 1] - cum_ratio[e_clip]
    U = float(np.where(is_group1, 1.0 - R, 0.0).sum())

    # ---- per-feature score contributions (A.3) ----
    # group weight g_k(t) = Y_{3-k}(t)/Y(t)  (group 1 -> Y2/Y, group 2 -> Y1/Y)
    g1 = Y2 / Ysafe
    g2 = Y1 / Ysafe
    # first term per feature: g_k(death_j)
    a = np.where(is_group1, g1[d_idx], g2[d_idx])
    # second term per feature: integral of w_k(t)=d(t) g_k(t)/Y(t) over [entry,death]
    w1 = d_total * g1 / Ysafe
    w2 = d_total * g2 / Ysafe
    cw1 = np.concatenate([[0.0], np.cumsum(w1)])
    cw2 = np.concatenate([[0.0], np.cumsum(w2)])
    b = np.where(is_group1, cw1[d_idx + 1] - cw1[e_clip],
                 cw2[d_idx + 1] - cw2[e_clip])
    s = a - b

    cluster_idx = np.unique(clusters, return_inverse=True)[1]
    n_clusters = int(cluster_idx.max()) + 1 if len(cluster_idx) else 0
    eps = np.bincount(cluster_idx, weights=s, minlength=n_clusters)
    is_group1_cluster = np.zeros(n_clusters, dtype=bool)
    is_group1_cluster[cluster_idx[is_group1]] = True
    return U, eps, is_group1_cluster, n_total


def _clustered_logrank(
    durations_a: np.ndarray,
    durations_b: np.ndarray,
    cluster_ids_a: np.ndarray,
    cluster_ids_b: np.ndarray,
    entry_a: Optional[np.ndarray] = None,
    entry_b: Optional[np.ndarray] = None,
    variance: str = "jung_jeong",
) -> Tuple[float, float]:
    """Cluster-robust two-sample log-rank (each diagram is a cluster).

    ``variance='jung_jeong'`` (default) uses the Jung & Jeong (2003, Appendix
    A.3) estimator. ``variance='residual_approx'`` selects the earlier
    martingale-residual approximation, retained only for reproducing previously
    reported numbers.
    """
    if variance == "jung_jeong":
        fn = _cluster_logrank_jung_jeong
    elif variance == "residual_approx":
        fn = _cluster_variance_residual_approx
    else:
        raise ValueError("variance must be 'jung_jeong' or 'residual_approx'")
    return fn(durations_a, durations_b, cluster_ids_a, cluster_ids_b,
              entry_a, entry_b)


# =============================================================================
# RESULT DATACLASS
# =============================================================================

@dataclass
class TestResult:
    """
    Result of a STRAND hypothesis test.
    
    Attributes
    ----------
    statistic : float
        Test statistic (chi-squared for log-rank).
    pvalue : float
        P-value from the primary test (standard or clustered log-rank).
    hazard_ratio : float
        Hazard ratio (group B vs A). HR > 1 means B "dies" faster.
    hr_ci_low : float
        Lower 95% CI for HR.
    hr_ci_high : float
        Upper 95% CI for HR.
    method : str
        Test method description.
    n_features : List[int]
        Number of features per group.
    clustered : bool
        Whether clustered (robust) variance was used.
    n_clusters : List[int]
        Number of clusters (diagrams) per group.
    variance_ratio : float
        Ratio V_robust / V_standard. Values > 1 indicate positive
        within-cluster correlation inflating standard variance.
    permutation_pvalue : float
        Permutation p-value (NaN if not computed).
    n_permutations : int
        Number of permutations used (0 if not computed).
    """
    statistic: float
    pvalue: float
    hazard_ratio: float
    hr_ci_low: float
    hr_ci_high: float
    method: str = "log-rank"
    n_features: List = field(default_factory=list)
    clustered: bool = False
    n_clusters: List = field(default_factory=list)
    variance_ratio: float = 1.0
    permutation_pvalue: float = float('nan')
    n_permutations: int = 0
    
    def __repr__(self) -> str:
        sig = "***" if self.pvalue < 0.001 else "**" if self.pvalue < 0.01 else "*" if self.pvalue < 0.05 else ""
        
        lines = [
            "TestResult(",
            f"  statistic  = {self.statistic:.3f},",
            f"  pvalue     = {self.pvalue:.4g} {sig}",
            f"  HR         = {self.hazard_ratio:.3f} (95% CI: {self.hr_ci_low:.3f}-{self.hr_ci_high:.3f}),",
            f"  n_features = {self.n_features}",
        ]
        
        if self.clustered:
            lines.append(f"  clustered  = True (n_clusters={self.n_clusters}, V_ratio={self.variance_ratio:.3f})")
        
        if not np.isnan(self.permutation_pvalue):
            perm_sig = "*" if self.permutation_pvalue < 0.05 else ""
            lines.append(f"  perm_pval  = {self.permutation_pvalue:.4g} {perm_sig} ({self.n_permutations} perms)")
        
        lines.append(")")
        
        return "\n".join(lines)
    
    @property
    def significant(self) -> bool:
        """Whether result is significant at alpha=0.05."""
        return self.pvalue < 0.05
    
    def summary(self) -> str:
        """One-line summary."""
        sig = "significant" if self.significant else "not significant"
        parts = [f"HR={self.hazard_ratio:.2f}, p={self.pvalue:.4g} ({sig})"]
        if self.clustered:
            parts.append(f"V_ratio={self.variance_ratio:.2f}")
        if not np.isnan(self.permutation_pvalue):
            parts.append(f"perm_p={self.permutation_pvalue:.4g}")
        return ", ".join(parts)


class STRANDTest(BaseEstimator):
    """
    Hypothesis testing for comparing groups of persistence diagrams.
    
    Uses log-rank test to compare survival distributions of persistence
    values between groups. Provides hazard ratios as effect size measures.
    
    Parameters
    ----------
    homology_dim : int, default=1
        Homology dimension to analyze.
    
    entry : {'zero', 'birth'}, default='zero'
        Entry time for survival analysis.
        
        - ``'zero'``: Compare persistence values.
        - ``'birth'``: Compare death times with truncation at birth.
    
    input_format : str, default='auto'
        Format of input persistence diagrams.
    
    clustered : bool, default=True
        Whether to use the clustered log-rank test with robust variance.
        When True, features from the same persistence diagram are treated
        as a cluster, and the variance is the clustered estimator of
        Jung & Jeong (2003). Automatically falls back to standard log-rank when
        there is only one diagram per group.

    cluster_variance : {'jung_jeong', 'residual_approx'}, default='jung_jeong'
        Clustered variance estimator (only used when ``clustered=True``).
        ``'jung_jeong'`` is the Jung & Jeong (2003, Appendix A.3) estimator.
        ``'residual_approx'`` is the earlier martingale-residual
        approximation, retained only to reproduce the numbers reported in
        arXiv v1 of the paper.

    n_permutations : int, default=0
        Number of permutations for the permutation log-rank test.
        When > 0, a permutation p-value is computed alongside the
        primary test and stored in result.permutation_pvalue.
        Set to 0 (default) to skip.
    
    seed : int, default=42
        Random seed for permutation test.
    
    Attributes
    ----------
    result_ : TestResult
        Test result after calling two_sample or multi_sample.
    
    kmf_per_group_ : list
        Fitted KM estimators for plotting.
    
    Examples
    --------
    >>> from strand import STRANDTest
    >>> # Standard clustered test (default)
    >>> test = STRANDTest(homology_dim=1)
    >>> result = test.two_sample(diagrams_a, diagrams_b)
    >>> print(result)
    
    >>> # With permutation validation
    >>> test = STRANDTest(homology_dim=1, n_permutations=1000)
    >>> result = test.two_sample(diagrams_a, diagrams_b)
    >>> print(f"Log-rank p={result.pvalue:.4f}, Perm p={result.permutation_pvalue:.4f}")
    
    Notes
    -----
    **Dependence structure in persistence diagrams.**
    
    Topological features within a persistence diagram exhibit two levels
    of dependence:
    
    - *Level 1 (within-diagram structural dependence)*: The elder rule and 
      shared geometry create local correlations between features. For 
      example, a hub vertex entering a degree-based filtration may 
      simultaneously merge multiple components, producing correlated 
      death times.
    
    - *Level 2 (across-diagram within-group dependence)*: When pooling 
      features from multiple diagrams, features from the same diagram 
      are correlated (due to Level 1) but independent across diagrams.
    
    The clustered log-rank test (Jung & Jeong, 2003) addresses Level 2 by
    treating each diagram as a cluster and computing its clustered variance.
    This also absorbs Level 1 dependence holistically.

    With several diagrams per group, the standard (unclustered) log-rank test
    counts features rather than diagrams and can reject a true null far above
    the nominal level (up to 67% at alpha = 0.05 in the paper's simulations),
    whereas the clustered test stays calibrated and agrees with the
    diagram-level permutation test (``strand.diagram_permutation_test``). The
    standard test is the appropriate one only when each group is a single
    diagram and its features are the sampling units. With few diagrams per
    group, use the diagram-level permutation test.
    """
    
    def __init__(
        self,
        homology_dim: int = 1,
        entry: Literal["zero", "birth"] = "zero",
        input_format: Literal["auto", "gudhi", "ripser", "giotto"] = "auto",
        clustered: bool = True,
        cluster_variance: Literal["jung_jeong", "residual_approx"] = "jung_jeong",
        n_permutations: int = 0,
        seed: int = 42,
    ):
        self.homology_dim = homology_dim
        self.entry = entry
        self.input_format = input_format
        self.clustered = clustered
        self.cluster_variance = cluster_variance
        self.n_permutations = n_permutations
        self.seed = seed
    
    def two_sample(
        self,
        diagrams_a: list,
        diagrams_b: list,
    ) -> TestResult:
        """
        Two-sample log-rank test.
        
        Parameters
        ----------
        diagrams_a, diagrams_b : lists of diagrams
            Two groups to compare.
        
        Returns
        -------
        result : TestResult
        """
        births_a, deaths_a, cids_a = self._extract_birth_death(diagrams_a)
        births_b, deaths_b, cids_b = self._extract_birth_death(diagrams_b)
        
        if len(deaths_a) == 0 or len(deaths_b) == 0:
            raise ValueError("One or both groups have no features")
        
        if self.entry == "zero":
            dur_a, dur_b = deaths_a - births_a, deaths_b - births_b
            entry_a, entry_b = None, None
        else:
            dur_a, dur_b = deaths_a, deaths_b
            entry_a, entry_b = births_a, births_b
        
        # Clustering requires >1 diagram per group
        use_clustered = (
            self.clustered
            and len(diagrams_a) > 1
            and len(diagrams_b) > 1
        )
        
        # ---- Primary test ----
        if use_clustered:
            stat, pval = _clustered_logrank(
                dur_a, dur_b, cids_a, cids_b, entry_a, entry_b,
                variance=self.cluster_variance,
            )
            # Standard stat for variance ratio diagnostic
            if entry_a is None:
                lr_std = logrank_test(dur_a, dur_b)
            else:
                lr_std = logrank_test(dur_a, dur_b, entry_A=entry_a, entry_B=entry_b)
            v_ratio = lr_std.test_statistic / stat if stat > 0 else 1.0
        else:
            if entry_a is None:
                lr = logrank_test(dur_a, dur_b)
            else:
                lr = logrank_test(dur_a, dur_b, entry_A=entry_a, entry_B=entry_b)
            stat = lr.test_statistic
            pval = lr.p_value
            v_ratio = 1.0
        
        # ---- Permutation test (optional) ----
        if self.n_permutations > 0:
            _, perm_pval = _permutation_logrank(
                dur_a, dur_b, entry_a, entry_b,
                n_permutations=self.n_permutations,
                seed=self.seed,
            )
        else:
            perm_pval = float('nan')
        
        # ---- Hazard ratio ----
        hr, hr_ci_low, hr_ci_high = self._cox_hazard_ratio(
            dur_a, dur_b, entry_a, entry_b, cids_a, cids_b
        )
        
        # ---- KM curves for plotting ----
        self.kmf_per_group_ = []
        for dur, ent, label in [(dur_a, entry_a, "A"), (dur_b, entry_b, "B")]:
            kmf = KaplanMeierFitter()
            if ent is not None:
                kmf.fit(durations=dur, entry=ent, label=f"Group {label}")
            else:
                kmf.fit(durations=dur, label=f"Group {label}")
            self.kmf_per_group_.append(kmf)
        
        # ---- Build result ----
        method_parts = ["log-rank"]
        if use_clustered:
            method_parts.append("(clustered)")
        if self.entry == "birth":
            method_parts.append("(truncated)")
        
        n_clusters_a = len(np.unique(cids_a)) if len(cids_a) > 0 else 0
        n_clusters_b = len(np.unique(cids_b)) if len(cids_b) > 0 else 0
        
        self.result_ = TestResult(
            statistic=stat,
            pvalue=pval,
            hazard_ratio=hr,
            hr_ci_low=hr_ci_low,
            hr_ci_high=hr_ci_high,
            method=" ".join(method_parts),
            n_features=[len(dur_a), len(dur_b)],
            clustered=use_clustered,
            n_clusters=[n_clusters_a, n_clusters_b],
            variance_ratio=v_ratio,
            permutation_pvalue=perm_pval,
            n_permutations=self.n_permutations,
        )
        
        return self.result_
    
    def multi_sample(
        self,
        diagram_groups,
        pairwise=True,
        correction="bonferroni",
    ):
        """
        Multi-sample comparison.
        
        Parameters
        ----------
        diagram_groups : list of lists
            K groups of diagrams.
        pairwise : bool, default=True
            Whether to compute pairwise comparisons.
        correction : str, default='bonferroni'
            Multiple testing correction.
        
        Returns
        -------
        omnibus : TestResult
            Overall test.
        pairwise_results : list of (i, j, TestResult), optional
            Pairwise results if pairwise=True.
        """
        k = len(diagram_groups)
        
        group_data: list = []
        for dg in diagram_groups:
            births, deaths, cids = self._extract_birth_death(dg)
            if self.entry == "zero":
                dur = deaths - births
                entry = None
            else:
                dur = deaths
                entry = births
            group_data.append((dur, entry, cids))
        
        all_dur = np.concatenate([d[0] for d in group_data])
        labels = np.concatenate([np.full(len(d[0]), i) for i, d in enumerate(group_data)])
        
        lr = multivariate_logrank_test(all_dur, labels)
        
        self.kmf_per_group_ = []
        for i, (dur, entry, _) in enumerate(group_data):
            kmf = KaplanMeierFitter()
            if entry is not None:
                kmf.fit(durations=dur, entry=entry, label=f"Group {i}")
            else:
                kmf.fit(durations=dur, label=f"Group {i}")
            self.kmf_per_group_.append(kmf)
        
        omnibus = TestResult(
            statistic=lr.test_statistic,
            pvalue=lr.p_value,
            hazard_ratio=np.nan,
            hr_ci_low=np.nan,
            hr_ci_high=np.nan,
            method="log-rank (omnibus)",
            n_features=[len(d[0]) for d in group_data],
        )
        self.result_ = omnibus
        
        if not pairwise:
            return omnibus
        
        n_comp = k * (k - 1) // 2
        pairs: list = []
        
        for i in range(k):
            for j in range(i + 1, k):
                temp = STRANDTest(
                    homology_dim=self.homology_dim,
                    entry=self.entry,
                    input_format=self.input_format,
                    clustered=self.clustered,
                    n_permutations=self.n_permutations,
                    seed=self.seed,
                )
                res = temp.two_sample(diagram_groups[i], diagram_groups[j])
                
                if correction == "bonferroni":
                    res.pvalue = min(1.0, res.pvalue * n_comp)
                    if not np.isnan(res.permutation_pvalue):
                        res.permutation_pvalue = min(1.0, res.permutation_pvalue * n_comp)
                
                pairs.append((i, j, res))
        
        return omnibus, pairs
    
    def _extract_birth_death(
        self, diagrams: list
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract birth/death times with cluster (diagram) IDs."""
        births: list = []
        deaths: list = []
        cluster_ids: list = []
        
        for diag_idx, diag in enumerate(diagrams):
            parsed = parse_diagram(diag, format=self.input_format)
            if self.homology_dim in parsed and len(parsed[self.homology_dim]) > 0:
                pts = parsed[self.homology_dim]
                mask = np.isfinite(pts[:, 1])
                n_pts = mask.sum()
                births.extend(pts[mask, 0].tolist())
                deaths.extend(pts[mask, 1].tolist())
                cluster_ids.extend([diag_idx] * n_pts)
        
        return np.array(births), np.array(deaths), np.array(cluster_ids, dtype=int)
    
    def _cox_hazard_ratio(
        self,
        dur_a: np.ndarray,
        dur_b: np.ndarray,
        entry_a: object,
        entry_b: object,
        cids_a: Optional[np.ndarray] = None,
        cids_b: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """Estimate HR via Cox regression (robust SEs if clustered)."""
        n_a, n_b = len(dur_a), len(dur_b)
        
        df = pd.DataFrame({
            "duration": np.concatenate([dur_a, dur_b]),
            "event": np.ones(n_a + n_b),
            "group": np.array([0] * n_a + [1] * n_b),
        })
        
        if entry_a is not None and entry_b is not None:
            df["entry"] = np.concatenate([entry_a, entry_b])
        
        use_cluster = (
            self.clustered
            and cids_a is not None
            and cids_b is not None
            and len(np.unique(cids_a)) > 1
            and len(np.unique(cids_b)) > 1
        )
        if use_cluster:
            max_id_a = cids_a.max() + 1 if len(cids_a) > 0 else 0
            df["cluster"] = np.concatenate([cids_a, cids_b + max_id_a]).astype(int)
        
        try:
            cph = CoxPHFitter()
            
            fit_kwargs = {
                "duration_col": "duration",
                "event_col": "event",
            }
            if entry_a is not None:
                fit_kwargs["entry_col"] = "entry"
            if use_cluster and "cluster" in df.columns:
                fit_kwargs["cluster_col"] = "cluster"
            
            cph.fit(df, **fit_kwargs)
            
            hr = float(np.exp(cph.params_["group"]))
            ci = np.exp(cph.confidence_intervals_.loc["group"].values)
            return hr, float(ci[0]), float(ci[1])
        
        except Exception:
            med_a = np.median(dur_a)
            med_b = np.median(dur_b)
            hr = float(med_a / med_b) if med_b > 0 else 1.0
            se = np.sqrt(1 / n_a + 1 / n_b)
            return hr, hr * np.exp(-1.96 * se), hr * np.exp(1.96 * se)
    
    def plot(
        self,
        ax=None,
        labels: object = None,
        show_ci: bool = True,
        show_result: bool = True,
        **kwargs,
    ):
        """Plot survival curves."""
        from .plotting import plot_survival_comparison
        
        if not hasattr(self, "kmf_per_group_") or not hasattr(self, "result_"):
            raise ValueError("Must run two_sample or multi_sample before plotting")
        
        return plot_survival_comparison(
            self.kmf_per_group_,
            result=self.result_ if show_result else None,
            ax=ax,
            labels=labels,
            show_ci=show_ci,
            **kwargs,
        )