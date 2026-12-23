"""Tests for STRANDTest."""

import numpy as np
import pytest

from strand import STRANDTest, TestResult


class TestTestResult:
    """Tests for TestResult dataclass."""
    
    def test_repr(self):
        result = TestResult(
            statistic=10.5,
            pvalue=0.0001,  # p < 0.001 for ***
            hazard_ratio=1.5,
            hr_ci_low=1.2,
            hr_ci_high=1.9,
            n_features=[100, 100],
        )
        
        repr_str = repr(result)
        assert "10.5" in repr_str
        assert "0.0001" in repr_str
        assert "1.5" in repr_str
        assert "***" in repr_str  # p < 0.001
    
    def test_significant_property(self):
        result_sig = TestResult(
            statistic=10.0, pvalue=0.01,
            hazard_ratio=1.5, hr_ci_low=1.2, hr_ci_high=1.9,
        )
        result_ns = TestResult(
            statistic=1.0, pvalue=0.3,
            hazard_ratio=1.1, hr_ci_low=0.9, hr_ci_high=1.3,
        )
        
        assert result_sig.significant
        assert not result_ns.significant
    
    def test_summary(self):
        result = TestResult(
            statistic=10.0, pvalue=0.001,
            hazard_ratio=1.5, hr_ci_low=1.2, hr_ci_high=1.9,
        )
        
        summary = result.summary()
        assert "HR=1.50" in summary
        assert "significant" in summary


class TestSTRANDTestTwoSample:
    """Tests for two-sample testing."""
    
    def test_two_sample_basic(self, synthetic_diagrams_two_classes):
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        result = test.two_sample(diagrams_0, diagrams_1)
        
        assert isinstance(result, TestResult)
        assert result.statistic > 0
        assert 0 <= result.pvalue <= 1
        assert result.hazard_ratio > 0
        assert result.n_features[0] > 0
        assert result.n_features[1] > 0
    
    def test_two_sample_detects_difference(self, synthetic_diagrams_two_classes):
        """Classes have different persistence, should be significant."""
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        result = test.two_sample(diagrams_0, diagrams_1)
        
        # Should detect the difference (class 1 has longer persistence)
        assert result.pvalue < 0.05
        assert result.hazard_ratio != 1.0
    
    def test_two_sample_no_difference(self, synthetic_diagrams_two_classes):
        """Same diagrams should not be significantly different."""
        diagrams_0, _ = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        result = test.two_sample(diagrams_0[:15], diagrams_0[15:])
        
        # Should not be significant (p > 0.05)
        assert result.pvalue > 0.01  # Use 0.01 to account for random variation
    
    def test_two_sample_stores_kmf(self, synthetic_diagrams_two_classes):
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        test.two_sample(diagrams_0, diagrams_1)
        
        assert hasattr(test, "kmf_per_group_")
        assert len(test.kmf_per_group_) == 2
    
    def test_two_sample_entry_birth(self, synthetic_diagrams_two_classes):
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1, entry="birth")
        result = test.two_sample(diagrams_0, diagrams_1)
        
        assert "truncated" in result.method
        assert result.pvalue < 0.05  # Should still detect difference


class TestSTRANDTestMultiSample:
    """Tests for multi-sample testing."""
    
    def test_multi_sample_omnibus(self, synthetic_diagrams_two_classes):
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        result = test.multi_sample([diagrams_0, diagrams_1], pairwise=False)
        
        assert isinstance(result, TestResult)
        assert result.method == "log-rank (omnibus)"
        assert np.isnan(result.hazard_ratio)  # Not defined for K > 2
    
    def test_multi_sample_pairwise(self, synthetic_diagrams_two_classes):
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        # Split into 3 groups
        groups = [
            diagrams_0[:15],
            diagrams_0[15:],
            diagrams_1[:15],
        ]
        
        test = STRANDTest(homology_dim=1)
        omnibus, pairwise = test.multi_sample(groups, pairwise=True)
        
        assert isinstance(omnibus, TestResult)
        assert len(pairwise) == 3  # 3 choose 2 = 3 pairs
        
        for i, j, result in pairwise:
            assert isinstance(result, TestResult)
            assert i < j
    
    def test_multi_sample_bonferroni(self, synthetic_diagrams_two_classes):
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        groups = [diagrams_0[:15], diagrams_0[15:], diagrams_1]
        
        test = STRANDTest(homology_dim=1)
        _, pairwise = test.multi_sample(groups, correction="bonferroni")
        
        # Bonferroni should multiply p-values by number of comparisons
        _, pairwise_none = test.multi_sample(groups, correction="none")
        
        # Check that Bonferroni p-values are larger (or capped at 1)
        for (i1, j1, r1), (i2, j2, r2) in zip(pairwise, pairwise_none):
            assert r1.pvalue >= r2.pvalue or r1.pvalue == 1.0


class TestSTRANDTestPlot:
    """Tests for plotting."""
    
    def test_plot_after_two_sample(self, synthetic_diagrams_two_classes):
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        test.two_sample(diagrams_0, diagrams_1)
        
        # Should not raise
        ax = test.plot(labels=["Class 0", "Class 1"])
        
        assert ax is not None
        plt.close('all')
    
    def test_plot_before_test_raises(self):
        test = STRANDTest(homology_dim=1)
        
        with pytest.raises(ValueError):
            test.plot()


class TestSTRANDTestEdgeCases:
    """Tests for edge cases."""
    
    def test_empty_group_raises(self, synthetic_diagrams_two_classes):
        diagrams_0, _ = synthetic_diagrams_two_classes
        
        test = STRANDTest(homology_dim=1)
        
        # Empty list should raise
        with pytest.raises(ValueError):
            test.two_sample(diagrams_0, [])
    
    def test_missing_dimension(self):
        # Diagrams with only H0
        diagrams_a = [{0: np.array([[0, 0.5], [0, 0.8]])}] * 10
        diagrams_b = [{0: np.array([[0, 0.3], [0, 0.6]])}] * 10
        
        test = STRANDTest(homology_dim=1)  # H1 doesn't exist
        
        with pytest.raises(ValueError):
            test.two_sample(diagrams_a, diagrams_b)
