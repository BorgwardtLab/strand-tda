"""STRAND vectoriser without birth stratification (the benchmark class)."""

import sys
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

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


class STRANDVectorizerFast(BaseEstimator, TransformerMixin):
    """
    STRAND vectoriser without birth stratification.

    Gives the same features as ``STRANDVectorizer`` with ``n_birth_bins=1``:
    per homology dimension, the Kaplan-Meier survival function on ``n_grid``
    points, three scalar summaries (see ``summary``) and the feature count,
    then (``include_birth_features=True``, STRAND-F) the birth CDF on
    ``n_grid`` points, the median and the mean birth. This is the class the
    paper's classification benchmark uses.

    Parameters
    ----------
    n_grid : int, default=50
        Number of grid points for survival curve evaluation.

    normalization : {'local', 'global'}, default='local'
        'local': each diagram's grid spans its own range of values (Eq. 8,
        Appendix G.2). 'global': one grid from 0 to the largest value seen in
        ``fit``, shared by all diagrams.

    summary : {'km', 'grid'}, default='km'
        The three scalars after the survival values. 'km': the median of the
        Kaplan-Meier estimate and the two ends of its 95% confidence interval
        (Section 3.3). 'grid': the median read off the grid, then the first and
        the last grid point.

    risk_set : {'open', 'closed'}, default='open'
        Who is at risk at a death time t under ``entry='birth'``: 'open' for
        birth < t <= death (Section 3.1), 'closed' for birth <= t <= death.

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
    summary='grid', risk_set='closed'``, which ``benchmark/run_benchmark.py``
    and ``benchmark/run_benchmark_flooder.py`` set.
    """

    def __init__(
        self,
        n_grid=50,
        normalization="local",
        summary="km",
        risk_set="open",
        entry="zero",
        include_birth_features=False,
        homology_dims="all",
        input_format="auto",
    ):
        self.n_grid = n_grid
        self.normalization = normalization
        self.summary = summary
        self.risk_set = risk_set
        self.entry = entry
        self.include_birth_features = include_birth_features
        self.homology_dims = homology_dims
        self.input_format = input_format

    def fit(self, X, y=None):
        """Fit the vectoriser: homology dimensions and, if global, the grids."""
        check_choice("normalization", self.normalization, ("local", "global"))
        check_choice("summary", self.summary, ("km", "grid"))
        check_choice("risk_set", self.risk_set, ("open", "closed"))
        check_choice("entry", self.entry, ("zero", "birth"))
        parsed = [parse_diagram(d, format=self.input_format) for d in X]

        if self.homology_dims == "all":
            all_dims = set()
            for d in parsed:
                all_dims.update(d.keys())
            self.homology_dims_ = sorted(all_dims)
        else:
            self.homology_dims_ = list(self.homology_dims)

        if len(self.homology_dims_) == 0:
            raise ValueError("No homology dimensions found")

        all_stop_values = []
        all_births = []
        for diag_dict in parsed:
            for dim in self.homology_dims_:
                if dim in diag_dict and len(diag_dict[dim]) > 0:
                    pts = diag_dict[dim]
                    finite_mask = np.isfinite(pts[:, 1])
                    births = pts[finite_mask, 0]
                    deaths = pts[finite_mask, 1]
                    all_births.extend(births.tolist())
                    if self.entry == "zero":
                        all_stop_values.extend((deaths - births).tolist())
                    else:
                        all_stop_values.extend(deaths.tolist())

        if len(all_stop_values) == 0:
            raise ValueError("No finite values found")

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

        self._setup_features()
        return self

    def transform(self, X):
        """Transform diagrams to feature vectors."""
        check_is_fitted(self, ["grid_", "homology_dims_"])
        features = np.zeros((len(X), self.n_features_out_), dtype=np.float64)
        for i, diagram in enumerate(X):
            features[i] = self._transform_single(diagram)
        return features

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
            return self._empty_features()

        pts = parsed[dim]
        finite_mask = np.isfinite(pts[:, 1])
        births = pts[finite_mask, 0]
        deaths = pts[finite_mask, 1]
        if len(deaths) == 0:
            return self._empty_features()

        durations, entry = durations_and_entry(births, deaths, self.entry)
        grid = self.grid_ if self.normalization == "global" else local_grid(durations, self.n_grid)
        survival, summary = survival_block(durations, entry, grid,
                                           self.risk_set, self.summary)
        features = list(survival) + summary + [float(len(deaths))]

        if self.include_birth_features:
            birth_grid = (self.birth_grid_ if self.normalization == "global"
                          else local_grid(births, self.n_grid))
            if birth_grid is None:
                features.extend([0.0] * (self.n_grid + 2))
            else:
                features.extend(birth_block(births, birth_grid))

        return features

    def _empty_features(self):
        """Return zeros for empty dimension."""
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
            for i in range(self.n_grid):
                names.append(f"H{dim}_{stop_label}_S_{i:03d}")
            n_features += self.n_grid

            names.extend([
                f"H{dim}_{stop_label}_median",
                f"H{dim}_{stop_label}_median_ci_low",
                f"H{dim}_{stop_label}_median_ci_high",
                f"H{dim}_count",
            ])
            n_features += 4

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
