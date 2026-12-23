"""Kaplan-Meier estimation shared by the STRAND vectorisers.

Lifetimes are fully observed (no censoring). With ``entry`` (STRAND-B, entry at
birth) the estimator is left-truncated, and ``risk_set`` fixes who is at risk
at a death time t:

- ``'open'``   : entry < t <= duration, the at-risk count
                 n_j = #{i : b_i < t_j <= d_i} of Section 3.1 of the paper;
- ``'closed'`` : entry <= t <= duration, the convention of the paper's
                 classification benchmark (Tables 3, 4 and 14-21).

This module keeps to Python 3.6 syntax.
"""
import numpy as np

# Two-sided 95% normal quantile, as in lifelines' Kaplan-Meier bands.
_Z_95 = 1.959963984540054
# Tolerance for "S(t) <= 1/2": a cumulative product that should equal 0.5 can
# land a few ulps above it.
_TOL = 1e-10


def check_choice(name, value, allowed):
    if value not in allowed:
        raise ValueError("%s must be one of %s, got %r" % (name, allowed, value))


def km_table(durations, entry=None, risk_set="open"):
    """Kaplan-Meier estimate at the distinct event times.

    Returns ``(times, survival, greenwood)``: ``survival[j]`` is S(t) for
    ``times[j] <= t < times[j + 1]`` and ``greenwood[j]`` is the cumulative
    Greenwood sum, sum over i <= j of d_i / (n_i (n_i - d_i)), infinite once S
    reaches 0.

    With ``entry`` this is the left-truncated estimator. It is always computed,
    including when an early death with a single feature at risk sends S to 0
    (where lifelines refuses the fit). Under ``risk_set='open'`` features with
    entry == duration are never at risk and are left out.
    """
    check_choice("risk_set", risk_set, ("open", "closed"))
    durations = np.asarray(durations, dtype=np.float64).ravel()
    if entry is not None:
        entry = np.asarray(entry, dtype=np.float64).ravel()
        if len(entry) != len(durations):
            raise ValueError("entry and durations must have the same length")
        if np.any(entry > durations):
            raise ValueError("every entry time must be <= its duration")
        if risk_set == "open":
            observable = entry < durations
            entry, durations = entry[observable], durations[observable]
    times, deaths = np.unique(durations, return_counts=True)
    if entry is None:
        at_risk = len(durations) - np.concatenate(([0], np.cumsum(deaths)[:-1]))
    else:
        side = "left" if risk_set == "open" else "right"  # entry < t, entry <= t
        entered = np.searchsorted(np.sort(entry), times, side=side)
        exited = np.searchsorted(np.sort(durations), times, side="left")  # duration < t
        at_risk = entered - exited
    at_risk = at_risk.astype(np.float64)
    deaths = deaths.astype(np.float64)
    survival = np.cumprod((at_risk - deaths) / np.maximum(at_risk, 1.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        greenwood = np.cumsum(deaths / (at_risk * (at_risk - deaths)))
    return times, survival, greenwood


def km_at(times, survival, grid):
    """Evaluate the step function S on ``grid``, with S = 1 before ``times[0]``."""
    grid = np.asarray(grid, dtype=np.float64)
    idx = np.searchsorted(times, grid, side="right") - 1
    out = np.ones(len(grid))
    valid = idx >= 0
    out[valid] = survival[idx[valid]]
    return out


def _first_at_or_below(times, curve, q):
    hit = np.flatnonzero(curve <= q + _TOL)
    return float(times[hit[0]]) if len(hit) else float(times[-1])


def km_median_ci(times, survival, greenwood):
    """Median m = inf{t : S(t) <= 1/2} and its 95% confidence interval.

    The interval runs from the first time the lower exponential-Greenwood band
    falls to 0.5 to the first time the upper band does. Without truncation the
    bands are monotone and this equals
    ``lifelines.utils.median_survival_times(kmf.confidence_interval_)``. With
    truncation the lower band need not be monotone, and lifelines' binary search
    can then miss the first crossing. Returns NaNs when the table is empty.
    """
    if len(times) == 0:
        return float("nan"), float("nan"), float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        log_s = np.log(survival)
        half_width = _Z_95 * np.sqrt(greenwood) / log_s
        lower = np.exp(-np.exp(np.log(-log_s) - half_width))
        upper = np.exp(-np.exp(np.log(-log_s) + half_width))
    # Where S = 0 the bands are undefined; lifelines sets them to 0 there.
    lower = np.where(survival > 0, lower, 0.0)
    upper = np.where(survival > 0, upper, 0.0)
    return (
        _first_at_or_below(times, survival, 0.5),
        _first_at_or_below(times, lower, 0.5),
        _first_at_or_below(times, upper, 0.5),
    )


def grid_median(grid, survival_on_grid):
    """First grid point with S <= 1/2, or the last grid point if S stays above."""
    below = np.flatnonzero(survival_on_grid <= 0.5)
    return float(grid[below[0]]) if len(below) else float(grid[-1])


def local_grid(values, n_grid):
    """``n_grid`` equally spaced points from min to max of ``values`` (Eq. 8)."""
    values = np.asarray(values, dtype=np.float64)
    return np.linspace(values.min(), values.max(), n_grid)


# ---------------------------------------------------------------------------
# per-dimension blocks shared by STRANDVectorizer and STRANDVectorizerFast
# ---------------------------------------------------------------------------

def durations_and_entry(births, deaths, entry_mode):
    """Durations and entry times for ``entry_mode`` 'zero' (persistence) or
    'birth' (death times, left-truncated at birth; no truncation if all births
    are 0)."""
    if entry_mode == "zero":
        return deaths - births, None
    if np.allclose(births, 0, atol=1e-10):
        return deaths, None
    return deaths, births


def survival_block(durations, entry, grid, risk_set="open", summary="km"):
    """S on ``grid`` and three scalars.

    ``summary='km'``: the median of the Kaplan-Meier estimate and the two ends
    of its 95% confidence interval (Section 3.3). ``summary='grid'``: the
    median read off the grid (``grid_median``), then the first and the last
    grid point; the setting of the classification benchmark.
    """
    check_choice("summary", summary, ("km", "grid"))
    times, survival, greenwood = km_table(durations, entry, risk_set)
    if len(times) == 0:  # truncated, and every feature has zero length
        return np.ones(len(grid)), [0.0, 0.0, 0.0]
    on_grid = km_at(times, survival, grid)
    if summary == "grid":
        return on_grid, [grid_median(grid, on_grid), float(grid[0]), float(grid[-1])]
    return on_grid, list(km_median_ci(times, survival, greenwood))


def birth_block(births, birth_grid):
    """Empirical CDF of births on ``birth_grid``, then median and mean birth."""
    cdf = np.mean(births[None, :] <= birth_grid[:, None], axis=1)
    return list(cdf) + [float(np.median(births)), float(np.mean(births))]
