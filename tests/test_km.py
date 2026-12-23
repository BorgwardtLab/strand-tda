"""Tests for the shared Kaplan-Meier core and the vectoriser options built on it."""

import numpy as np
import pytest
from lifelines import KaplanMeierFitter
from lifelines.utils import median_survival_times

from strand import STRANDVectorizer, STRANDVectorizerFast
from strand._km import km_at, km_median_ci, km_table


def _sample(rng, n, truncated, ties):
    births = rng.uniform(0.0, 0.5, n)
    lifetimes = rng.exponential(0.5, n)
    if ties:
        births, lifetimes = np.round(births, 1), np.round(lifetimes, 1) + 0.1
    deaths = births + lifetimes
    return (deaths, births) if truncated else (lifetimes, None)


@pytest.mark.parametrize("truncated", [False, True])
@pytest.mark.parametrize("ties", [False, True])
def test_survival_matches_lifelines(truncated, ties):
    rng = np.random.default_rng(0)
    for _ in range(30):
        durations, entry = _sample(rng, int(rng.integers(5, 150)), truncated, ties)
        try:
            kmf = KaplanMeierFitter().fit(durations, entry=entry)
        except Exception:  # lifelines refuses some truncated samples
            continue
        times, surv, _ = km_table(durations, entry)
        grid = np.linspace(0, durations.max(), 50)
        ref = kmf.survival_function_at_times(grid).to_numpy().ravel()
        ok = ~np.isnan(ref)  # lifelines: NaN before the first entry
        np.testing.assert_allclose(km_at(times, surv, grid)[ok], ref[ok], atol=1e-12)
        assert np.all(km_at(times, surv, grid)[~ok] == 1.0)


def test_median_ci_matches_lifelines_without_truncation():
    rng = np.random.default_rng(1)
    for _ in range(50):
        durations, _ = _sample(rng, int(rng.integers(5, 150)), False, False)
        kmf = KaplanMeierFitter().fit(durations)
        median, lo, hi = km_median_ci(*km_table(durations))
        ci = median_survival_times(kmf.confidence_interval_).to_numpy().ravel()
        assert lo <= median <= hi
        np.testing.assert_allclose([lo, hi], ci, atol=1e-12)


@pytest.mark.parametrize("n", [7, 8, 51, 100])
def test_median_is_paper_definition(n):
    """m = inf{t : S(t) <= 1/2}: the ceil(n/2)-th smallest lifetime."""
    lifetimes = np.random.default_rng(n).exponential(1.0, n)
    median, _, _ = km_median_ci(*km_table(lifetimes))
    assert median == np.sort(lifetimes)[int(np.ceil(n / 2)) - 1]


def test_truncated_risk_set_is_strict_at_entry():
    """n_j = #{b_i < t_j <= d_i}: a feature born at t_j is not at risk at t_j."""
    births = np.array([0.0, 0.0, 1.0])
    deaths = np.array([1.0, 2.0, 3.0])
    times, surv, _ = km_table(deaths, births)
    # t=1: 2 at risk (the feature born at 1 is not), t=2: 2 at risk, t=3: 1.
    np.testing.assert_allclose(surv, [1 / 2, 1 / 4, 0.0])


def test_closed_risk_set_counts_entry_at_t():
    """risk_set='closed': a feature born at t_j is at risk at t_j."""
    births = np.array([0.0, 0.0, 1.0])
    deaths = np.array([1.0, 2.0, 3.0])
    times, surv, _ = km_table(deaths, births, risk_set="closed")
    # t=1: 3 at risk, t=2: 2 at risk, t=3: 1.
    np.testing.assert_allclose(surv, [2 / 3, 1 / 3, 0.0])


def test_grid_summary_reads_the_median_off_the_grid():
    diagrams = _diagrams()
    vec = STRANDVectorizerFast(n_grid=10, normalization="global", summary="grid",
                               homology_dims=[0]).fit(diagrams)
    x = vec.transform(diagrams)
    survival, median, lo, hi = x[:, :10], x[:, 10], x[:, 11], x[:, 12]
    for i in range(len(diagrams)):
        first = np.flatnonzero(survival[i] <= 0.5)[0]
        assert median[i] == vec.grid_[first]
    assert np.all(lo == vec.grid_[0]) and np.all(hi == vec.grid_[-1])


def test_unknown_summary_or_risk_set_raises():
    with pytest.raises(ValueError):
        STRANDVectorizerFast(summary="mean").fit(_diagrams())
    with pytest.raises(ValueError):
        STRANDVectorizer(risk_set="half-open").fit(_diagrams())


def test_truncated_degenerate_case_is_computed():
    """An early death with one feature at risk sends S to 0. lifelines refuses
    this fit; STRAND computes the truncated estimate in both vectorisers."""
    births = np.array([0.0, 0.5, 0.6, 0.7])
    deaths = np.array([0.2, 1.0, 1.1, 1.2])
    diagrams = [{1: np.column_stack([births + 0.1, deaths + 0.1])}]
    with pytest.raises(Exception):
        KaplanMeierFitter().fit(deaths + 0.1, entry=births + 0.1)
    for cls in (STRANDVectorizer, STRANDVectorizerFast):
        x = cls(n_grid=10, entry="birth").fit_transform(diagrams)[0]
        assert np.all(np.isfinite(x))
        assert x[9] == 0.0  # S at the last death


def _diagrams(seed=2, n=6):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        b0 = np.zeros(20)
        b1 = rng.uniform(0.1, 0.6, 15)
        out.append({
            0: np.column_stack([b0, rng.exponential(0.4, 20)]),
            1: np.column_stack([b1, b1 + 0.05 + rng.exponential(0.2, 15)]),
        })
    return out


@pytest.mark.parametrize("normalization", ["local", "global"])
@pytest.mark.parametrize("entry", ["zero", "birth"])
@pytest.mark.parametrize("birth", [False, True])
@pytest.mark.parametrize("summary,risk_set", [("km", "open"), ("grid", "closed")])
def test_fast_equals_reference(normalization, entry, birth, summary, risk_set):
    diagrams = _diagrams()
    kwargs = dict(n_grid=12, normalization=normalization, entry=entry,
                  include_birth_features=birth, summary=summary, risk_set=risk_set)
    ref = STRANDVectorizer(**kwargs).fit(diagrams)
    fast = STRANDVectorizerFast(**kwargs).fit(diagrams)
    np.testing.assert_allclose(ref.transform(diagrams), fast.transform(diagrams), atol=1e-12)
    assert list(ref.get_feature_names_out()) == list(fast.get_feature_names_out())


def test_local_grid_spans_each_diagram_and_is_scale_free():
    diagrams = _diagrams()
    vec = STRANDVectorizerFast(n_grid=10, normalization="local", homology_dims=[1]).fit(diagrams)
    assert vec.grid_ is None
    x = vec.transform(diagrams)
    p = diagrams[0][1][:, 1] - diagrams[0][1][:, 0]
    assert x[0, 0] == pytest.approx(np.mean(p > p.min()))  # first point: smallest lifetime
    assert x[0, 9] == 0.0  # last point: largest lifetime
    scaled = [{1: d[1] * 3.0} for d in diagrams]
    np.testing.assert_allclose(vec.transform(scaled)[:, :10], x[:, :10])


def test_global_grid_is_fixed_in_fit():
    diagrams = _diagrams()
    vec = STRANDVectorizerFast(n_grid=10, normalization="global", homology_dims=[1]).fit(diagrams)
    lifetimes = np.concatenate([d[1][:, 1] - d[1][:, 0] for d in diagrams])
    np.testing.assert_allclose(vec.grid_, np.linspace(0, lifetimes.max(), 10))


def test_median_ci_columns_are_ordered():
    x = STRANDVectorizer(n_grid=10, homology_dims=[0]).fit_transform(_diagrams())
    median, lo, hi = x[:, 10], x[:, 11], x[:, 12]
    assert np.all(lo <= median) and np.all(median <= hi) and np.all(lo < hi)


def test_unknown_normalization_raises():
    with pytest.raises(ValueError):
        STRANDVectorizer(normalization="per-dataset").fit(_diagrams())
