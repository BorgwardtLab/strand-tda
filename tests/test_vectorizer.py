"""Tests for STRANDVectorizer."""

import numpy as np
import pytest
from sklearn.utils.estimator_checks import check_estimator

from strand import STRANDVectorizer


class TestSTRANDVectorizerBasic:
    """Basic functionality tests."""
    
    def test_fit_transform_gudhi(self, sample_gudhi_diagram):
        vec = STRANDVectorizer(n_grid=10)
        X = vec.fit_transform([sample_gudhi_diagram])
        
        assert X.shape[0] == 1
        assert X.shape[1] == vec.n_features_out_
    
    def test_fit_transform_ripser(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=10)
        X = vec.fit_transform([sample_ripser_diagram])
        
        assert X.shape[0] == 1
        assert X.shape[1] == vec.n_features_out_
    
    def test_fit_transform_giotto(self, sample_giotto_diagram):
        vec = STRANDVectorizer(n_grid=10, input_format="giotto")
        X = vec.fit_transform([sample_giotto_diagram])
        
        assert X.shape[0] == 1
        assert X.shape[1] == vec.n_features_out_
    
    def test_multiple_diagrams(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=10)
        diagrams = [sample_ripser_diagram] * 5
        X = vec.fit_transform(diagrams)
        
        assert X.shape[0] == 5
        assert X.shape[1] == vec.n_features_out_


class TestSTRANDVectorizerFeatures:
    """Tests for feature computation."""
    
    def test_feature_count_basic(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=20, homology_dims=[0, 1])
        vec.fit([sample_ripser_diagram])
        
        # Per dim: n_grid (survival) + 4 (median, ci_low, ci_high, count)
        expected = 2 * (20 + 4)
        assert vec.n_features_out_ == expected
    
    def test_feature_count_with_birth(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=20, include_birth_features=True)
        vec.fit([sample_ripser_diagram])
        
        # Per dim: n_grid + 4 + n_grid + 2 (birth CDF + median/mean)
        n_dims = len(vec.homology_dims_)
        expected = n_dims * (20 + 4 + 20 + 2)
        assert vec.n_features_out_ == expected
    
    def test_feature_names(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=10, homology_dims=[0, 1])
        vec.fit([sample_ripser_diagram])
        
        names = vec.get_feature_names_out()
        assert len(names) == vec.n_features_out_
        
        # Check naming pattern
        assert names[0] == "H0_pers_S_000"
        assert "H0_pers_median" in names
        assert "H1_pers_S_000" in names
    
    def test_survival_values_in_range(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=20)
        X = vec.fit_transform([sample_ripser_diagram])
        
        # Survival values should be in [0, 1]
        surv_cols = [i for i, n in enumerate(vec.feature_names_out_) if "_S_" in n]
        surv_values = X[0, surv_cols]
        
        assert np.all(surv_values >= 0)
        assert np.all(surv_values <= 1)
    
    def test_survival_monotone_decreasing(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=50)
        X = vec.fit_transform([sample_ripser_diagram])
        
        # Survival should be monotone non-increasing
        for dim in vec.homology_dims_:
            prefix = f"H{dim}_pers_S_"
            cols = [i for i, n in enumerate(vec.feature_names_out_) if n.startswith(prefix)]
            surv = X[0, cols]
            
            # Check monotonicity (allowing for floating point)
            diffs = np.diff(surv)
            assert np.all(diffs <= 1e-10)


class TestSTRANDVectorizerEntry:
    """Tests for entry='zero' vs entry='birth'."""
    
    def test_entry_zero_vs_birth_h0(self, sample_ripser_diagram):
        """For H0 (birth=0), both entries should give same result."""
        vec_zero = STRANDVectorizer(n_grid=20, entry="zero", homology_dims=[0])
        vec_birth = STRANDVectorizer(n_grid=20, entry="birth", homology_dims=[0])
        
        X_zero = vec_zero.fit_transform([sample_ripser_diagram])
        X_birth = vec_birth.fit_transform([sample_ripser_diagram])
        
        # Should be nearly identical for H0
        np.testing.assert_array_almost_equal(X_zero, X_birth, decimal=5)
    
    def test_entry_zero_vs_birth_h1(self, sample_ripser_diagram):
        """For H1 (birth>0), entries should give different results."""
        vec_zero = STRANDVectorizer(n_grid=20, entry="zero", homology_dims=[1])
        vec_birth = STRANDVectorizer(n_grid=20, entry="birth", homology_dims=[1])
        
        X_zero = vec_zero.fit_transform([sample_ripser_diagram])
        X_birth = vec_birth.fit_transform([sample_ripser_diagram])
        
        # Should be different for H1 where birth > 0
        assert np.all(np.isfinite(X_birth))
        assert not np.allclose(X_zero, X_birth)

    def test_birth_entry_global_grid_before_first_birth(self):
        """With a global grid starting at 0 and every birth after it, S = 1 on
        the grid points before the first birth (no NaN)."""
        rng = np.random.default_rng(1)
        diagrams = []
        for _ in range(5):
            births = rng.uniform(0.2, 0.6, 30)
            deaths = births + 0.3 + rng.exponential(0.3, 30)
            diagrams.append({1: np.column_stack([births, deaths])})
        vec = STRANDVectorizer(n_grid=25, entry="birth", normalization="global")
        X = vec.fit_transform(diagrams)

        assert np.all(np.isfinite(X))
        survival = X[:, :25]  # H1 block: 25 grid values, then 4 summaries
        assert np.all(survival[:, vec.grid_ < 0.2] == 1.0)

    def test_death_feature_names(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=10, entry="birth")
        vec.fit([sample_ripser_diagram])
        
        names = vec.get_feature_names_out()
        # Should use "death" instead of "pers" in names
        assert names[0] == "H0_death_S_000"


class TestSTRANDVectorizerSKLearn:
    """Tests for sklearn compatibility."""
    
    def test_clone(self, sample_ripser_diagram):
        from sklearn.base import clone
        
        vec = STRANDVectorizer(n_grid=20)
        vec.fit([sample_ripser_diagram])
        
        vec_clone = clone(vec)
        assert vec_clone.n_grid == 20
        assert not hasattr(vec_clone, "grid_")  # Clone should be unfitted
    
    def test_get_params(self):
        vec = STRANDVectorizer(n_grid=30, entry="birth")
        params = vec.get_params()
        
        assert params["n_grid"] == 30
        assert params["entry"] == "birth"
    
    def test_set_params(self):
        vec = STRANDVectorizer()
        vec.set_params(n_grid=100)
        
        assert vec.n_grid == 100
    
    def test_pipeline(self, synthetic_diagrams_two_classes):
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC
        
        diagrams_0, diagrams_1 = synthetic_diagrams_two_classes
        diagrams = diagrams_0 + diagrams_1
        y = [0] * len(diagrams_0) + [1] * len(diagrams_1)
        
        pipe = make_pipeline(
            STRANDVectorizer(n_grid=20),
            StandardScaler(),
            SVC(kernel="linear"),
        )
        
        pipe.fit(diagrams, y)
        accuracy = pipe.score(diagrams, y)
        
        # Should achieve reasonable accuracy on this separable task
        assert accuracy > 0.7


class TestSTRANDVectorizerKaplanMeier:
    """Tests for get_kaplan_meier method."""
    
    def test_get_kaplan_meier(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=20)
        vec.fit([sample_ripser_diagram])
        
        kmf = vec.get_kaplan_meier(sample_ripser_diagram, dim=1)
        
        assert hasattr(kmf, "survival_function_")
        assert hasattr(kmf, "median_survival_time_")
    
    def test_get_kaplan_meier_missing_dim(self, sample_ripser_diagram):
        vec = STRANDVectorizer(n_grid=20)
        vec.fit([sample_ripser_diagram])
        
        with pytest.raises(ValueError, match="No H2 features"):
            vec.get_kaplan_meier(sample_ripser_diagram, dim=2)


class TestSTRANDVectorizerBirthStratification:
    """Tests for birth-stratified survival curves."""
    
    @pytest.fixture
    def sample_dict_diagrams(self):
        """Create sample diagrams in dict format with varied birth times."""
        np.random.seed(42)
        diagrams = []
        for _ in range(20):
            # H0: births = 0
            h0 = np.column_stack([np.zeros(10), np.random.exponential(1, 10)])
            # H1: births > 0 (varied birth times for stratification)
            h1_births = np.random.uniform(0.1, 0.8, 8)
            h1_deaths = h1_births + np.random.exponential(0.5, 8)
            h1 = np.column_stack([h1_births, h1_deaths])
            diagrams.append({0: h0, 1: h1})
        return diagrams
    
    def test_stratified_feature_count(self, sample_dict_diagrams):
        """Test that birth stratification increases feature count correctly.

        Only dimensions whose birth times vary are stratified (auto). In this
        fixture H0 births are all 0, so only H1 is stratified.
        """
        n_grid = 20
        # Non-stratified (n_birth_bins=1): each dim -> n_grid + 4 summary
        vec1 = STRANDVectorizer(n_grid=n_grid, n_birth_bins=1, homology_dims=[0, 1])
        X1 = vec1.fit_transform(sample_dict_diagrams)
        assert X1.shape[1] == 2 * (n_grid + 4)  # H0 + H1, neither stratified

        # Stratified (n_birth_bins=10): only H1 is stratified (H0 births == 0)
        vec2 = STRANDVectorizer(n_grid=n_grid, n_birth_bins=10, homology_dims=[0, 1])
        X2 = vec2.fit_transform(sample_dict_diagrams)
        assert vec2.stratify_dims_ == [1]
        n_bins_h1 = len(vec2.birth_bins_[1]) - 1
        expected = (n_grid + 4) + (n_grid * n_bins_h1 + 4)  # H0 + stratified H1
        assert X2.shape[1] == expected
        assert X2.shape[1] > X1.shape[1]

    def test_stratified_bins_learned(self, sample_dict_diagrams):
        """Test that birth bins are learned from data.

        birth_bins_ is a dict keyed by the stratified dimension; each value is
        the array of bin edges (n_birth_bins + 1 edges before de-duplication).
        """
        vec = STRANDVectorizer(n_grid=10, n_birth_bins=5, homology_dims=[0, 1])
        vec.fit(sample_dict_diagrams)

        assert hasattr(vec, 'birth_bins_')
        assert isinstance(vec.birth_bins_, dict)
        assert 1 in vec.birth_bins_       # H1 is stratified
        assert 0 not in vec.birth_bins_   # H0 births are all 0 -> not stratified
        assert 2 <= len(vec.birth_bins_[1]) <= 6  # up to n_birth_bins + 1 edges

    def test_stratified_survival_values_valid(self, sample_dict_diagrams):
        """Test that stratified survival values are in [0, 1].

        Per-dimension layout is [survival curve] + [median, ci_low, ci_high,
        count]. The survival block is n_grid long when unstratified and
        n_grid * n_bins when stratified. Summary stats can exceed 1.
        """
        n_grid = 10
        vec = STRANDVectorizer(n_grid=n_grid, n_birth_bins=5, homology_dims=[0, 1])
        X = vec.fit_transform(sample_dict_diagrams)

        offset = 0
        for dim in vec.homology_dims_:
            if dim in vec.stratify_dims_ and dim in vec.birth_bins_:
                surv_len = n_grid * (len(vec.birth_bins_[dim]) - 1)
            else:
                surv_len = n_grid
            surv_values = X[:, offset:offset + surv_len]
            assert np.all(surv_values >= 0), "Survival values should be >= 0"
            assert np.all(surv_values <= 1.01), "Survival values should be <= 1"
            offset += surv_len + 4  # advance past the 4 summary stats
    
    def test_stratified_preserves_sklearn_api(self, sample_dict_diagrams):
        """Test that stratified vectorizer works in sklearn pipeline."""
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        
        vec = STRANDVectorizer(n_grid=10, n_birth_bins=5)
        pipe = Pipeline([
            ('vec', vec),
            ('scaler', StandardScaler())
        ])
        
        X = pipe.fit_transform(sample_dict_diagrams)
        assert X.shape[0] == len(sample_dict_diagrams)
