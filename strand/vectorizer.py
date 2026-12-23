"""STRAND vectoriser (reference implementation, with optional birth stratification)."""

import sys
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted
from lifelines import KaplanMeierFitter

# Python 3.8+ compatibility
if sys.version_info >= (3, 8):
    from typing import Literal
else:
    try:
        from typing_extensions import Literal
    except ImportError:
        Literal = str

from ._km import (birth_block, check_choice, durations_and_entry, local_grid,
                  survival_block)
from ._parsers import parse_diagram, DiagramLike


class STRANDVectorizer(BaseEstimator, TransformerMixin):
    """
    Vectorize persistence diagrams using survival analysis.

    For each homology dimension the vector holds the Kaplan-Meier survival
    function evaluated on ``n_grid`` points, then four scalars: three
    summaries of the estimate (see ``summary``) and the number of finite
    features (Section 3.3 of the paper). With ``include_birth_features=True``
    (STRAND-F) the empirical CDF of births on ``n_grid`` points, the median and
    the mean birth follow.

    Parameters
    ----------
    n_grid : int, default=50
        Number of grid points for survival curve evaluation.

    normalization : {'local', 'global'}, default='local'
        Grid placement (Eq. 8 and Appendix G.2 of the paper).

        - 'local': each diagram's grid spans its own range of lifetimes (of
          death times with ``entry='birth'``), from its smallest to its largest
          value. The same holds for the birth grid of STRAND-F.
        - 'global': one grid from 0 to the largest value seen in ``fit``, shared
          by all diagrams, so that ``grid_`` and ``birth_grid_`` are fixed in
          advance (the setting of the stability results in Section 3.1).

    summary : {'km', 'grid'}, default='km'
        The three scalars after the survival values. 'km': the median of the
        Kaplan-Meier estimate, m = inf{t : S(t) <= 1/2}, and the two ends of
        its 95% confidence interval (exponential Greenwood). 'grid': the median
        read off the grid (first grid point with S <= 1/2), then the first and
        the last grid point.

    risk_set : {'open', 'closed'}, default='open'
        Who is at risk at a death time t under ``entry='birth'``: 'open' for
        birth < t <= death (the at-risk set of Section 3.1), 'closed' for
        birth <= t <= death.

    n_birth_bins : int, default=1
        Number of birth-time bins for stratified survival analysis.
        Only applied to dimensions where birth times vary (not H0).
        Recommended: 10-15 bins for good balance.

    stratify_dims : 'auto' or list of int, default='auto'
        Which dimensions to apply birth stratification.
        - 'auto': Only stratify dims where std(birth) > 0.01 * range
        - list: Explicitly specify dimensions (e.g., [1] for H1 only)

    entry : {'zero', 'birth'}, default='zero'
        - 'zero': Analyze persistence (death - birth)
        - 'birth': Left-truncated survival of death times, entry at birth
          (STRAND-B)

    include_birth_features : bool, default=False
        Include birth distribution features (STRAND-F).

    homology_dims : list or 'all', default='all'
        Homology dimensions to include.

    input_format : str, default='auto'
        Input diagram format.

    Notes
    -----
    The defaults are the estimator of the paper's text. The classification
    benchmark (Tables 3, 4 and 14-21) was run with ``normalization='global',
    summary='grid', risk_set='closed'`` on ``STRANDVectorizerFast``.
    """

    def __init__(
        self,
        n_grid=50,
        normalization="local",
        summary="km",
        risk_set="open",
        n_birth_bins=1,
        stratify_dims="auto",
        entry="zero",
        include_birth_features=False,
        homology_dims="all",
        input_format="auto",
    ):
        self.n_grid = n_grid
        self.normalization = normalization
        self.summary = summary
        self.risk_set = risk_set
        self.n_birth_bins = n_birth_bins
        self.stratify_dims = stratify_dims
        self.entry = entry
        self.include_birth_features = include_birth_features
        self.homology_dims = homology_dims
        self.input_format = input_format

    def fit(self, X, y=None):
        """Fit the vectoriser: homology dimensions, global grids, birth bins."""
        check_choice("normalization", self.normalization, ("local", "global"))
        check_choice("summary", self.summary, ("km", "grid"))
        check_choice("risk_set", self.risk_set, ("open", "closed"))
        check_choice("entry", self.entry, ("zero", "birth"))
        parsed = [parse_diagram(d, format=self.input_format) for d in X]

        # Determine homology dimensions
        if self.homology_dims == "all":
            all_dims = set()
            for d in parsed:
                all_dims.update(d.keys())
            self.homology_dims_ = sorted(all_dims)
        else:
            self.homology_dims_ = list(self.homology_dims)

        if len(self.homology_dims_) == 0:
            raise ValueError("No homology dimensions found")

        # Collect values per dimension
        dim_births = {dim: [] for dim in self.homology_dims_}
        all_stop_values = []

        for diag_dict in parsed:
            for dim in self.homology_dims_:
                if dim in diag_dict and len(diag_dict[dim]) > 0:
                    pts = diag_dict[dim]
                    finite_mask = np.isfinite(pts[:, 1])
                    births = pts[finite_mask, 0]
                    deaths = pts[finite_mask, 1]

                    dim_births[dim].extend(births.tolist())
                    if self.entry == "zero":
                        all_stop_values.extend((deaths - births).tolist())
                    else:
                        all_stop_values.extend(deaths.tolist())

        if len(all_stop_values) == 0:
            raise ValueError("No finite values found")

        all_births = [b for dim in self.homology_dims_ for b in dim_births[dim]]
        if self.normalization == "global":
            self.grid_ = np.linspace(0, float(np.max(all_stop_values)), self.n_grid)
            if self.include_birth_features and len(all_births) > 0:
                max_birth = float(np.max(all_births))
                self.birth_grid_ = (np.linspace(0, max_birth, self.n_grid)
                                    if max_birth > 0 else np.zeros(self.n_grid))
            else:
                self.birth_grid_ = None
        else:
            self.grid_ = None  # one grid per diagram, built in transform
            self.birth_grid_ = None

        # Determine which dimensions to stratify
        self._determine_stratify_dims(dim_births)

        # Compute birth bins per stratified dimension
        self.birth_bins_ = {}
        for dim in list(self.stratify_dims_):
            births = np.array(dim_births[dim])
            if len(births) > 0:
                # Quantile-based bins, with unique edges
                percentiles = np.linspace(0, 100, self.n_birth_bins + 1)
                edges = np.unique(np.percentile(births, percentiles))
                if len(edges) < 2:
                    # Not enough unique values, remove from stratification
                    self.stratify_dims_.remove(dim)
                else:
                    self.birth_bins_[dim] = edges

        self._setup_features()
        return self

    def _determine_stratify_dims(self, dim_births):
        """Determine which dimensions should be stratified."""
        if self.stratify_dims == "auto":
            self.stratify_dims_ = []
            for dim in self.homology_dims_:
                births = np.array(dim_births[dim])
                if len(births) > 10:  # Need enough points
                    birth_std = np.std(births)
                    birth_range = np.ptp(births)
                    # Only stratify if birth times vary meaningfully
                    if birth_range > 0 and birth_std > 0.01 * birth_range:
                        self.stratify_dims_.append(dim)
        elif isinstance(self.stratify_dims, (list, tuple)):
            self.stratify_dims_ = [d for d in self.stratify_dims if d in self.homology_dims_]
        else:
            self.stratify_dims_ = []

        # Only stratify if n_birth_bins > 1
        if self.n_birth_bins <= 1:
            self.stratify_dims_ = []

    def transform(self, X):
        """Transform diagrams to feature vectors."""
        check_is_fitted(self, ["grid_", "homology_dims_"])
        return np.array([self._transform_single(d) for d in X], dtype=np.float64)

    def _transform_single(self, diagram):
        """Transform a single diagram."""
        parsed = parse_diagram(diagram, format=self.input_format)
        features = []
        for dim in self.homology_dims_:
            features.extend(self._extract_dim_features(parsed, dim))
        return np.array(features)

    def _extract_dim_features(self, parsed, dim):
        """Extract features for one dimension."""
        if dim not in parsed or len(parsed[dim]) == 0:
            return self._empty_features(dim)

        pts = parsed[dim]
        finite_mask = np.isfinite(pts[:, 1])
        births = pts[finite_mask, 0]
        deaths = pts[finite_mask, 1]
        if len(deaths) == 0:
            return self._empty_features(dim)

        durations, entry = durations_and_entry(births, deaths, self.entry)
        grid = self.grid_ if self.normalization == "global" else local_grid(durations, self.n_grid)

        # Survival curve(s), then summaries of the whole dimension
        survival, summary = survival_block(durations, entry, grid,
                                           self.risk_set, self.summary)
        if dim in self.stratify_dims_ and dim in self.birth_bins_:
            features = self._stratified_survival(births, durations, entry, grid, dim)
        else:
            features = list(survival)
        features.extend(summary)
        features.append(float(len(deaths)))

        if self.include_birth_features:
            birth_grid = (self.birth_grid_ if self.normalization == "global"
                          else local_grid(births, self.n_grid))
            if birth_grid is None:
                features.extend([0.0] * (self.n_grid + 2))
            else:
                features.extend(birth_block(births, birth_grid))

        return features

    def _stratified_survival(self, births, durations, entry, grid, dim):
        """Birth-stratified survival curves using quantile bins."""
        bins = self.birth_bins_[dim]
        n_bins = len(bins) - 1
        surface = []
        for i in range(n_bins):
            b_lo, b_hi = bins[i], bins[i + 1]
            # Include right edge for last bin
            if i == n_bins - 1:
                mask = (births >= b_lo) & (births <= b_hi)
            else:
                mask = (births >= b_lo) & (births < b_hi)

            if mask.sum() >= 2:  # Need at least 2 points for KM
                entry_bin = None if entry is None else entry[mask]
                surv, _ = survival_block(durations[mask], entry_bin, grid,
                                         self.risk_set, self.summary)
                surface.extend(surv.tolist())
            else:
                # Too few points: use 1s (no information)
                surface.extend([1.0] * self.n_grid)
        return surface

    def _empty_features(self, dim):
        """Return zeros for empty dimension."""
        if dim in self.stratify_dims_ and dim in self.birth_bins_:
            n_bins = len(self.birth_bins_[dim]) - 1
            n_surv = self.n_grid * n_bins
        else:
            n_surv = self.n_grid

        n_summary = 4
        n_birth = (self.n_grid + 2) if self.include_birth_features else 0

        return [0.0] * (n_surv + n_summary + n_birth)

    def _setup_features(self):
        """Compute feature count and names."""
        n_features = 0
        names = []
        stop_label = "pers" if self.entry == "zero" else "death"

        for dim in self.homology_dims_:
            # Survival features
            if dim in self.stratify_dims_ and dim in self.birth_bins_:
                n_bins = len(self.birth_bins_[dim]) - 1
                for b_idx in range(n_bins):
                    for t_idx in range(self.n_grid):
                        names.append(f"H{dim}_{stop_label}_S_b{b_idx:02d}_t{t_idx:03d}")
                n_features += self.n_grid * n_bins
            else:
                for i in range(self.n_grid):
                    names.append(f"H{dim}_{stop_label}_S_{i:03d}")
                n_features += self.n_grid

            # Summary stats
            names.extend([
                f"H{dim}_{stop_label}_median",
                f"H{dim}_{stop_label}_median_ci_low",
                f"H{dim}_{stop_label}_median_ci_high",
                f"H{dim}_count",
            ])
            n_features += 4

            # Birth features
            if self.include_birth_features:
                for i in range(self.n_grid):
                    names.append(f"H{dim}_birth_F_{i:03d}")
                names.extend([f"H{dim}_birth_median", f"H{dim}_birth_mean"])
                n_features += self.n_grid + 2

        self.n_features_out_ = n_features
        self.feature_names_out_ = np.array(names)

    def get_feature_names_out(self, input_features=None):
        """Get output feature names."""
        check_is_fitted(self, ["feature_names_out_"])
        return self.feature_names_out_

    def get_kaplan_meier(self, diagram, dim=0):
        """Fitted ``lifelines.KaplanMeierFitter`` for one diagram and dimension.

        Uses ``entry`` but not the grid, so the vectoriser need not be fitted.
        With ``entry='birth'`` lifelines applies the open risk set and refuses
        truncated fits whose estimate drops to 0 after an early death with a
        single feature at risk; the error is raised rather than replaced by
        another estimator.
        """
        parsed = parse_diagram(diagram, format=self.input_format)

        if dim not in parsed or len(parsed[dim]) == 0:
            raise ValueError(f"No H{dim} features found")

        pts = parsed[dim]
        finite_mask = np.isfinite(pts[:, 1])
        births = pts[finite_mask, 0]
        deaths = pts[finite_mask, 1]

        durations, entry = durations_and_entry(births, deaths, self.entry)
        kmf = KaplanMeierFitter()
        if entry is None:
            kmf.fit(durations=durations)
        else:
            kmf.fit(durations=durations, entry=entry)
        return kmf
