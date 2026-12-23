"""Diagram-level inference: the diagram, not the feature, is the sampling unit.

Every function takes pooled feature-level arrays, which `pool_groups` builds
from two lists of diagrams:

    t : (N,) float  -- persistence values (fully observed, no censoring)
    z : (N,) int    -- group indicator, 1 for group A, 0 for group B
    c : (N,) int    -- diagram id of each feature (the cluster)

Provided here:

- `clustered_logrank`: the classical log-rank statistic (variance of Eq. 6)
  and the clustered one (Eq. 7, Jung & Jeong 2003), with the design effect.
- `diagram_permutation_test`: permutes group labels across whole diagrams and
  recomputes the clustered log-rank statistic.
- `cox_hr`: the pooled Cox hazard ratio with a cluster-robust Wald CI.
- `weighted_hr`: the Williamson, Datta & Satten (2003) inverse-cluster-size
  weighted hazard ratio, in which each diagram carries a total weight of one.
- `bootstrap_hr_ci`: a percentile CI for the hazard ratio from resampling
  diagrams, for either the pooled or the weighted estimator.
- `icc_log_persistence`: ICC(1) of log persistence within diagrams.
- `wilson_ci`: Wilson score interval for a rejection rate.

All of these work on persistence (`entry='zero'`). None supports left truncation.

Hazard ratios are for group B against group A, as in `STRANDTest`: a value above
1 means that features in group B die sooner.
"""

# No `math.comb` or postponed annotations in this module: `import strand` has to
# keep working on the Python 3.6 environment that runs the benchmarks.
from dataclasses import dataclass, field
from itertools import combinations
from typing import Optional, Tuple

import numpy as np
from scipy.special import comb
from scipy.stats import chi2 as _chi2_dist

from ._parsers import parse_diagram


# ---------------------------------------------------------------------------
# validation / preparation
# ---------------------------------------------------------------------------

def _prepare(t, z, c) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.asarray(t, dtype=np.float64).ravel()
    z = np.asarray(z).ravel().astype(np.int64)
    c = np.asarray(c).ravel()
    if not (len(t) == len(z) == len(c)):
        raise ValueError("t, z, c must have equal length")
    if len(t) == 0:
        raise ValueError("empty input")
    if not np.all((z == 0) | (z == 1)):
        raise ValueError("z must be 0/1 (1 = group A)")
    # compact diagram ids to 0..n_diag-1
    _, c_compact = np.unique(c, return_inverse=True)
    # every diagram must be wholly in one group
    zsum = np.bincount(c_compact, weights=z.astype(np.float64))
    csize = np.bincount(c_compact).astype(np.float64)
    mixed = (zsum > 0) & (zsum < csize)
    if mixed.any():
        raise ValueError("a diagram has features in both groups")
    return t, z, c_compact.astype(np.int64)


def pool_groups(diagrams_a, diagrams_b, dim: int, input_format: str = "auto"):
    """Pool the finite features of homology `dim` from two lists of diagrams.

    Parameters
    ----------
    diagrams_a, diagrams_b : lists of diagrams
        The two groups, in any format `parse_diagram` accepts.
    dim : int
        Homology dimension.
    input_format : str, default='auto'
        Input diagram format.

    Returns
    -------
    t, z, c : arrays
        Persistence values, group indicator (1 for A, 0 for B) and diagram ids,
        with group A's diagrams first. Features with an infinite death are
        dropped, so a diagram with no finite feature in `dim` contributes nothing
        and does not count as a diagram in the functions below.
    """
    t, z, c = [], [], []
    next_id = 0
    for group, diags in ((1, diagrams_a), (0, diagrams_b)):
        for d in diags:
            parsed = parse_diagram(d, format=input_format)
            pts = np.asarray(parsed.get(dim, np.empty((0, 2))), dtype=np.float64)
            if pts.size == 0:
                next_id += 1
                continue
            fin = np.isfinite(pts[:, 1])
            pers = pts[fin, 1] - pts[fin, 0]
            t.extend(pers.tolist())
            z.extend([group] * int(fin.sum()))
            c.extend([next_id] * int(fin.sum()))
            next_id += 1
    return (np.asarray(t, dtype=np.float64), np.asarray(z, dtype=np.int64),
            np.asarray(c, dtype=np.int64))


class _LogrankTables:
    """Precomputed unique-time structures; chi2_cl for any diagram->group map.

    Notation at each distinct time t_j: Y_j at risk, Y_Aj at risk in A, d_j
    events, d_Aj events in A, zbar_j = Y_Aj / Y_j, dL_j = d_j / Y_j. The
    clustered variance is V_cl = sum_i U_i^2 with per-diagram residuals

        U_i = sum_{features k of diagram i} [(z_i - zbar(p_ik)) - (z_i A(p_ik) - B(p_ik))]
        A(t) = sum_{t_j<=t} dL_j,  B(t) = sum_{t_j<=t} zbar_j dL_j

    identical to Jung & Jeong (2003, Appendix A.3) up to the sign of group-B
    terms. Cumulative sums over the unique-time grid, O(N log N).
    """

    def __init__(self, t: np.ndarray, c: np.ndarray):
        self.t = t
        self.c = c
        self.n = len(t)
        self.unique_times, self.tidx = np.unique(t, return_inverse=True)
        self.T = len(self.unique_times)
        self.n_diag = int(c.max()) + 1
        # total events per unique time, total at risk (no entry: risk = t >= t_j)
        self.d = np.bincount(self.tidx, minlength=self.T).astype(np.float64)
        cum_prev = np.concatenate([[0.0], np.cumsum(self.d)[:-1]])
        self.Y = float(self.n) - cum_prev

    def stats_for(self, z_feat: np.ndarray) -> Tuple[float, float, float, np.ndarray]:
        """Return (U, V_cl0, V_cl, U_i) for a 0/1 feature-level group vector."""
        zf = z_feat.astype(np.float64)
        d_A = np.bincount(self.tidx, weights=zf, minlength=self.T)
        cum_prev_A = np.concatenate([[0.0], np.cumsum(d_A)[:-1]])
        n_A = float(zf.sum())
        Y_A = n_A - cum_prev_A

        Y, d = self.Y, self.d
        zbar = Y_A / Y
        dL = d / Y

        U = float((d_A - Y_A * d / Y).sum())

        Y_B = Y - Y_A
        with np.errstate(divide="ignore", invalid="ignore"):
            v = Y_A * Y_B * d * (Y - d) / (Y ** 2 * (Y - 1.0))
        V_cl0 = float(v[Y > 1].sum())

        A_cum = np.cumsum(dL)
        B_cum = np.cumsum(zbar * dL)
        j = self.tidx
        s = (zf - zbar[j]) - (zf * A_cum[j] - B_cum[j])
        U_i = np.bincount(self.c, weights=s, minlength=self.n_diag)
        V_cl = float((U_i ** 2).sum())
        return U, V_cl0, V_cl, U_i


# ---------------------------------------------------------------------------
# classical and clustered log-rank
# ---------------------------------------------------------------------------

@dataclass
class ClusteredLogrankResult:
    """
    Result of `clustered_logrank`.

    Attributes
    ----------
    U : float
        Log-rank numerator, observed minus expected events in group A.
    V_classical, V_clustered : float
        The variance of Eq. (6) and the clustered variance of Eq. (7).
    chi2_classical, chi2_clustered : float
        U^2 over each variance.
    pvalue_classical, pvalue_clustered : float
        Chi-squared(1) p-values.
    design_effect : float
        V_clustered / V_classical.
    n_features, n_diagrams : (int, int)
        Counts for groups A and B.
    cluster_scores : array
        The per-diagram residuals U_i, in compact diagram order.
    """
    U: float
    V_classical: float
    V_clustered: float
    chi2_classical: float
    chi2_clustered: float
    pvalue_classical: float
    pvalue_clustered: float
    design_effect: float
    n_features: Tuple[int, int]
    n_diagrams: Tuple[int, int]
    cluster_scores: np.ndarray = field(repr=False)


def clustered_logrank(t, z, c) -> ClusteredLogrankResult:
    """Classical and clustered (Jung & Jeong 2003) two-sample log-rank test on
    pooled persistence values; `pool_groups` builds `t, z, c` from diagrams."""
    t, z, c = _prepare(t, z, c)
    tab = _LogrankTables(t, c)
    U, V_cl0, V_cl, U_i = tab.stats_for(z)
    chi2_classical = U * U / V_cl0 if V_cl0 > 0 else 0.0
    chi2_cl = U * U / V_cl if V_cl > 0 else 0.0
    diag_in_A = np.bincount(c, weights=z.astype(float), minlength=tab.n_diag) > 0
    return ClusteredLogrankResult(
        U=U,
        V_classical=V_cl0,
        V_clustered=V_cl,
        chi2_classical=float(chi2_classical),
        chi2_clustered=float(chi2_cl),
        pvalue_classical=float(_chi2_dist.sf(chi2_classical, 1)),
        pvalue_clustered=float(_chi2_dist.sf(chi2_cl, 1)),
        design_effect=float(V_cl / V_cl0) if V_cl0 > 0 else float("nan"),
        n_features=(int(z.sum()), int((1 - z).sum())),
        n_diagrams=(int(diag_in_A.sum()), int((~diag_in_A).sum())),
        cluster_scores=U_i,
    )


# ---------------------------------------------------------------------------
# diagram-level permutation test (statistic: chi2_cl)
# ---------------------------------------------------------------------------

@dataclass
class PermutationResult:
    """
    Result of `diagram_permutation_test`.

    Attributes
    ----------
    pvalue : float
        Permutation p-value.
    statistic : float
        Observed clustered log-rank chi-squared statistic.
    exact : bool
        True if every assignment was enumerated, False for Monte Carlo.
    n_assignments : int
        Distinct assignments (exact) or number of permutations (Monte Carlo).
    min_attainable_p : float
        Smallest p-value this design can return.
    n_diag_a, n_diag_b : int
        Number of diagrams with at least one feature in each group.
    """
    pvalue: float
    statistic: float
    exact: bool
    n_assignments: int
    min_attainable_p: float
    n_diag_a: int
    n_diag_b: int


def diagram_permutation_test(
    t, z, c,
    n_permutations: int = 1000,
    exact_limit: int = 20_000,
    seed: int = 42,
) -> PermutationResult:
    """Permute group labels across whole diagrams (group sizes fixed), recompute
    chi2_cl. Exact enumeration of all C(n_A+n_B, n_A) assignments when that count
    is <= `exact_limit`; otherwise `n_permutations` random relabelings with the
    Phipson–Smyth (+1/+1) correction. Near-ties of the statistic (relative 1e-9)
    count as ties, so complement-symmetric assignments are not dropped by
    floating-point rounding.

    This is the test to use with few diagrams per group, and it is not what
    `STRANDTest(n_permutations=...)` computes: that option shuffles individual
    features across diagrams.
    """
    t, z, c = _prepare(t, z, c)
    tab = _LogrankTables(t, c)
    n_diag = tab.n_diag
    diag_in_A = np.bincount(c, weights=z.astype(float), minlength=n_diag) > 0
    n_a = int(diag_in_A.sum())
    n_b = n_diag - n_a
    if n_a == 0 or n_b == 0:
        raise ValueError("both groups need at least one diagram")

    def chi2_for(diag_bool: np.ndarray) -> float:
        zf = diag_bool[c].astype(np.float64)
        U, _, V_cl, _ = tab.stats_for(zf)
        return U * U / V_cl if V_cl > 0 else 0.0

    observed = chi2_for(diag_in_A)
    tol = 1e-9 * abs(observed) + 1e-12

    n_patterns = int(comb(n_diag, n_a, exact=True))
    if n_patterns <= exact_limit:
        count_ge = 0
        g = np.zeros(n_diag, dtype=bool)
        for picks in combinations(range(n_diag), n_a):
            g[:] = False
            g[list(picks)] = True
            if chi2_for(g) >= observed - tol:
                count_ge += 1
        p = count_ge / n_patterns
        # two-sided floor: equal groups -> complement always ties (2/C), else 1/C
        floor = (2.0 if n_a == n_b else 1.0) / n_patterns
        return PermutationResult(
            pvalue=float(p), statistic=float(observed), exact=True,
            n_assignments=n_patterns, min_attainable_p=float(floor),
            n_diag_a=n_a, n_diag_b=n_b,
        )

    rng = np.random.default_rng(seed)
    idx = np.arange(n_diag)
    count_ge = 0
    for _ in range(n_permutations):
        rng.shuffle(idx)
        g = np.zeros(n_diag, dtype=bool)
        g[idx[:n_a]] = True
        if chi2_for(g) >= observed - tol:
            count_ge += 1
    p = (count_ge + 1) / (n_permutations + 1)
    return PermutationResult(
        pvalue=float(p), statistic=float(observed), exact=False,
        n_assignments=n_permutations,
        min_attainable_p=1.0 / (n_permutations + 1),
        n_diag_a=n_a, n_diag_b=n_b,
    )


# ---------------------------------------------------------------------------
# hazard ratio: bootstrap over diagrams + inverse-size weighting
# ---------------------------------------------------------------------------

def _cox_fit(t, z, c=None, weights=None, robust=False) -> Tuple[float, float, float]:
    """HR for group B vs A (exp(beta) of the 0/1 'group' column where group=1 is B),
    matching STRANDTest._cox_hazard_ratio (group A coded 0). Returns (hr, lo, hi)."""
    import pandas as pd
    from lifelines import CoxPHFitter

    df = pd.DataFrame({
        "duration": t,
        "event": np.ones(len(t)),
        "group": 1 - np.asarray(z, dtype=int),  # A -> 0, B -> 1
    })
    kwargs = {"duration_col": "duration", "event_col": "event"}
    if c is not None:
        df["cluster"] = np.asarray(c, dtype=int)
        kwargs["cluster_col"] = "cluster"
    if weights is not None:
        df["w"] = np.asarray(weights, dtype=float)
        kwargs["weights_col"] = "w"
        robust = True
    if robust:
        kwargs["robust"] = True
    cph = CoxPHFitter()
    cph.fit(df, **kwargs)
    hr = float(np.exp(cph.params_["group"]))
    ci = np.exp(cph.confidence_intervals_.loc["group"].values)
    return hr, float(ci[0]), float(ci[1])


def cox_hr(t, z, c) -> dict:
    """Pooled Cox hazard ratio (group B against A) with the cluster-robust
    Wald 95% CI, the diagram being the cluster. Returns a dict with `hr`,
    `hr_robust_ci_low` and `hr_robust_ci_high`."""
    t, z, c = _prepare(t, z, c)
    hr, lo, hi = _cox_fit(t, z, c=c)
    return {"hr": hr, "hr_robust_ci_low": lo, "hr_robust_ci_high": hi}


def bootstrap_hr_ci(t, z, c, n_boot: int = 1000, seed: int = 42,
                    n_jobs: int = 1, weighted: bool = False) -> dict:
    """95% percentile CI for the HR from `n_boot` resamples of diagrams, drawn
    with replacement within each group.

    With `weighted=False` each resample is a plain Cox refit, giving a CI for the
    pooled hazard ratio (`STRANDTest`'s `hazard_ratio`). With `weighted=True` each
    resample keeps the 1/m feature weights, giving a CI for the inverse-size-
    weighted hazard ratio (`weighted_hr`).

    Returns a dict with `hr_boot_ci_low`, `hr_boot_ci_high` and `n_boot_valid`.
    """
    t, z, c = _prepare(t, z, c)
    w = 1.0 / np.bincount(c).astype(float)[c] if weighted else None
    diag_in_A = np.bincount(c, weights=z.astype(float)) > 0
    diags_a = np.flatnonzero(diag_in_A)
    diags_b = np.flatnonzero(~diag_in_A)
    order = np.argsort(c, kind="stable")
    cs = c[order]
    uniq, starts = np.unique(cs, return_index=True)
    bounds = list(starts) + [len(cs)]
    feat_of = {int(uniq[i]): order[bounds[i]:bounds[i + 1]] for i in range(len(uniq))}

    def one(b: int) -> Optional[float]:
        rng = np.random.default_rng(seed + 1 + b)
        pick = np.concatenate([
            rng.choice(diags_a, size=len(diags_a), replace=True),
            rng.choice(diags_b, size=len(diags_b), replace=True),
        ])
        fidx = np.concatenate([feat_of[int(i)] for i in pick])
        try:
            hr, _, _ = _cox_fit(t[fidx], z[fidx],
                                weights=None if w is None else w[fidx])
            return hr if np.isfinite(hr) else None
        except Exception:
            return None

    if n_jobs != 1:
        from joblib import Parallel, delayed
        hrs = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(one)(b) for b in range(n_boot))
    else:
        hrs = [one(b) for b in range(n_boot)]
    hrs = np.array([h for h in hrs if h is not None])
    if len(hrs) < max(20, n_boot // 10):
        lo = hi = float("nan")
    else:
        lo, hi = np.percentile(hrs, [2.5, 97.5])
    return {"hr_boot_ci_low": float(lo), "hr_boot_ci_high": float(hi),
            "n_boot_valid": int(len(hrs))}


def weighted_hr(t, z, c) -> dict:
    """Williamson, Datta & Satten (2003): the Cox HR with each feature weighted
    by 1 / (size of its diagram), via lifelines CoxPHFitter with `weights_col`
    and `robust=True`.

    Returns a dict with `hr_weighted` and its cluster-robust Wald CI,
    `hr_weighted_ci_low` and `hr_weighted_ci_high`. For a CI over diagrams use
    `bootstrap_hr_ci(..., weighted=True)`.
    """
    t, z, c = _prepare(t, z, c)
    m = np.bincount(c).astype(float)
    w = 1.0 / m[c]
    hr, lo, hi = _cox_fit(t, z, c=c, weights=w)
    return {"hr_weighted": hr, "hr_weighted_ci_low": lo, "hr_weighted_ci_high": hi}


# ---------------------------------------------------------------------------
# within-diagram dependence and rejection-rate intervals
# ---------------------------------------------------------------------------

def icc_log_persistence(t, c) -> dict:
    """ICC(1) from a one-way random-effects ANOVA on log persistence with the
    diagram as the group, using the unequal-size formula
        n0  = (N - sum n_i^2 / N) / (k - 1)
        ICC = (MSB - MSW) / (MSB + (n0 - 1) MSW).
    If any persistence value is <= 0, log(p + 1e-12) is used and flagged.
    """
    t = np.asarray(t, dtype=np.float64).ravel()
    _, c = np.unique(np.asarray(c).ravel(), return_inverse=True)
    used_offset = bool((t <= 0).any())
    y = np.log(t + 1e-12) if used_offset else np.log(t)
    n_i = np.bincount(c).astype(np.float64)
    keep = n_i > 0
    k = int(keep.sum())
    N = float(len(y))
    if k < 2 or N <= k:
        return {"icc": float("nan"), "n_clusters": k, "log_offset_used": used_offset}
    sums = np.bincount(c, weights=y)
    means = sums / n_i
    grand = float(y.mean())
    ssb = float((n_i * (means - grand) ** 2).sum())
    ssw = float(((y - means[c]) ** 2).sum())
    msb = ssb / (k - 1)
    msw = ssw / (N - k)
    n0 = (N - float((n_i ** 2).sum()) / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1.0) * msw)
    return {"icc": float(icc), "n_clusters": k, "n0": float(n0),
            "msb": msb, "msw": msw, "log_offset_used": used_offset}


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """Wilson score interval for k rejections in n; returns (p_hat, lo, hi)."""
    if n == 0:
        return 0.0, 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    margin = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - margin), min(1.0, centre + margin)
