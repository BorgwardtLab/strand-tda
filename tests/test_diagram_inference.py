"""Tests for diagram-level inference (strand/diagram_inference.py)."""

import numpy as np
import pytest

from strand import (
    STRANDTest,
    bootstrap_hr_ci,
    diagram_permutation_test,
    pool_groups,
    weighted_hr,
)


def _diagrams(rng, n_diagrams, scale, n_features=40, vary_size=False):
    """Synthetic H1 diagrams with exponential lifetimes."""
    out = []
    for _ in range(n_diagrams):
        m = int(rng.integers(20, 60)) if vary_size else n_features
        birth = rng.uniform(0.0, 0.5, m)
        out.append({1: np.column_stack([birth, birth + rng.exponential(scale, m)])})
    return out


class TestPoolGroups:

    def test_group_labels_and_diagram_ids(self):
        rng = np.random.default_rng(0)
        t, z, c = pool_groups(_diagrams(rng, 3, 1.0), _diagrams(rng, 2, 1.0), dim=1)
        assert len(t) == len(z) == len(c) == 5 * 40
        assert z[:120].tolist() == [1] * 120  # group A comes first
        assert z[120:].tolist() == [0] * 80
        assert len(np.unique(c)) == 5
        assert set(c[z == 1]).isdisjoint(c[z == 0])

    def test_persistence_values(self):
        diagram = {1: np.array([[0.1, 0.4], [0.2, 1.2]])}
        t, _, _ = pool_groups([diagram], [diagram], dim=1)
        assert t[:2].tolist() == pytest.approx([0.3, 1.0])

    def test_infinite_deaths_are_dropped(self, sample_ripser_diagram):
        t, _, _ = pool_groups([sample_ripser_diagram], [sample_ripser_diagram], dim=0)
        assert np.isfinite(t).all()
        assert len(t) == 4  # two finite H0 features per diagram

    def test_formats_agree(self, sample_gudhi_diagram, sample_ripser_diagram):
        pooled_gudhi = pool_groups([sample_gudhi_diagram], [sample_gudhi_diagram], dim=1)
        pooled_ripser = pool_groups([sample_ripser_diagram], [sample_ripser_diagram], dim=1)
        for a, b in zip(pooled_gudhi, pooled_ripser):
            assert a == pytest.approx(b)

    def test_missing_dimension_contributes_nothing(self):
        rng = np.random.default_rng(1)
        full = _diagrams(rng, 2, 1.0)
        t, _, c = pool_groups(full + [{0: np.array([[0.0, 1.0]])}], full, dim=1)
        assert len(t) == 4 * 40
        assert len(np.unique(c)) == 4


class TestDiagramPermutation:

    @pytest.mark.parametrize("n,floor", [(2, 2 / 6), (3, 2 / 20), (4, 2 / 70)])
    def test_exact_floor(self, n, floor):
        # strong separation, so the observed assignment is the most extreme
        rng = np.random.default_rng(100 + n)
        t, z, c = [], [], []
        for cid in range(2 * n):
            group = 1 if cid < n else 0
            t.extend(rng.exponential(0.2 if group else 5.0, 40).tolist())
            z.extend([group] * 40)
            c.extend([cid] * 40)
        res = diagram_permutation_test(np.array(t), np.array(z), np.array(c))
        assert res.exact
        assert res.n_assignments == round(2 / floor)
        assert res.min_attainable_p == pytest.approx(floor, rel=1e-12)
        assert res.pvalue == pytest.approx(floor, rel=1e-9)

    def test_statistic_matches_strand_test(self):
        rng = np.random.default_rng(2)
        group_a = _diagrams(rng, 4, 0.3, vary_size=True)
        group_b = _diagrams(rng, 5, 0.5, vary_size=True)
        res = diagram_permutation_test(*pool_groups(group_a, group_b, dim=1))
        expected = STRANDTest(homology_dim=1).two_sample(group_a, group_b).statistic
        assert res.statistic == pytest.approx(expected, rel=1e-8)

    def test_monte_carlo_above_exact_limit(self):
        rng = np.random.default_rng(3)
        t, z, c = pool_groups(_diagrams(rng, 10, 0.3), _diagrams(rng, 10, 0.3), dim=1)
        res = diagram_permutation_test(t, z, c, n_permutations=99)
        assert not res.exact  # C(20, 10) = 184,756 > 20,000
        assert res.n_assignments == 99
        assert res.min_attainable_p == pytest.approx(1 / 100)
        assert 1 / 100 <= res.pvalue <= 1.0

    def test_seed_is_reproducible(self):
        rng = np.random.default_rng(4)
        t, z, c = pool_groups(_diagrams(rng, 8, 0.3), _diagrams(rng, 8, 0.4), dim=1)
        first = diagram_permutation_test(t, z, c, n_permutations=99, exact_limit=0, seed=7)
        second = diagram_permutation_test(t, z, c, n_permutations=99, exact_limit=0, seed=7)
        assert first.pvalue == second.pvalue

    def test_diagram_in_both_groups_raises(self):
        with pytest.raises(ValueError, match="both groups"):
            diagram_permutation_test([0.1, 0.2], [1, 0], [0, 0])

    def test_single_group_raises(self):
        with pytest.raises(ValueError, match="at least one diagram"):
            diagram_permutation_test([0.1, 0.2], [1, 1], [0, 1])


class TestWeightedHR:

    def test_equal_sizes_match_the_pooled_hazard_ratio(self):
        # With equal diagram sizes the 1/m weights are constant.
        rng = np.random.default_rng(5)
        group_a = _diagrams(rng, 6, 0.3)
        group_b = _diagrams(rng, 6, 0.5)
        pooled = STRANDTest(homology_dim=1).two_sample(group_a, group_b).hazard_ratio
        res = weighted_hr(*pool_groups(group_a, group_b, dim=1))
        assert res["hr_weighted"] == pytest.approx(pooled, rel=1e-3)

    def test_direction_is_b_against_a(self):
        # Group B has shorter lifetimes, so it has the higher hazard.
        rng = np.random.default_rng(6)
        t, z, c = pool_groups(_diagrams(rng, 8, 0.6, vary_size=True),
                              _diagrams(rng, 8, 0.2, vary_size=True), dim=1)
        res = weighted_hr(t, z, c)
        assert res["hr_weighted"] > 1
        assert res["hr_weighted_ci_low"] < res["hr_weighted"] < res["hr_weighted_ci_high"]


class TestBootstrapCI:

    def test_seed_is_reproducible_and_all_resamples_fit(self):
        rng = np.random.default_rng(7)
        t, z, c = pool_groups(_diagrams(rng, 6, 0.3), _diagrams(rng, 6, 0.5), dim=1)
        first = bootstrap_hr_ci(t, z, c, n_boot=40, seed=1)
        second = bootstrap_hr_ci(t, z, c, n_boot=40, seed=1)
        assert first == second
        assert first["n_boot_valid"] == 40

    def test_interval_covers_the_point_estimates(self):
        rng = np.random.default_rng(8)
        group_a = _diagrams(rng, 8, 0.3, vary_size=True)
        group_b = _diagrams(rng, 8, 0.5, vary_size=True)
        t, z, c = pool_groups(group_a, group_b, dim=1)
        pooled = STRANDTest(homology_dim=1).two_sample(group_a, group_b).hazard_ratio
        ci = bootstrap_hr_ci(t, z, c, n_boot=100)
        assert ci["hr_boot_ci_low"] < pooled < ci["hr_boot_ci_high"]
        hr_w = weighted_hr(t, z, c)["hr_weighted"]
        ci_w = bootstrap_hr_ci(t, z, c, n_boot=100, weighted=True)
        assert ci_w["hr_boot_ci_low"] < hr_w < ci_w["hr_boot_ci_high"]

    def test_weighting_changes_the_interval_only_with_unequal_sizes(self):
        rng = np.random.default_rng(9)
        unequal = pool_groups(_diagrams(rng, 6, 0.3, vary_size=True),
                              _diagrams(rng, 6, 0.5, vary_size=True), dim=1)
        assert (bootstrap_hr_ci(*unequal, n_boot=30)
                != bootstrap_hr_ci(*unequal, n_boot=30, weighted=True))
        equal = pool_groups(_diagrams(rng, 6, 0.3), _diagrams(rng, 6, 0.5), dim=1)
        plain = bootstrap_hr_ci(*equal, n_boot=30)
        weighted = bootstrap_hr_ci(*equal, n_boot=30, weighted=True)
        assert weighted["hr_boot_ci_low"] == pytest.approx(plain["hr_boot_ci_low"], rel=1e-3)
        assert weighted["hr_boot_ci_high"] == pytest.approx(plain["hr_boot_ci_high"], rel=1e-3)
