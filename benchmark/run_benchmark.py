#!/usr/bin/env python3
"""
STRAND Benchmark: Compare STRAND vs Persistence Images vs Persistence Landscapes.

This script runs classification experiments on TU Dortmund graph datasets.

Usage:
    # Single dataset
    python run_benchmark.py --dataset PROTEINS --output results/
    
    # All datasets
    python run_benchmark.py --dataset all --output results/
    
    # Specific methods
    python run_benchmark.py --dataset PROTEINS --methods strand pi pl
"""

import os
import sys
import json
import time
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import make_scorer, matthews_corrcoef, f1_score, balanced_accuracy_score

warnings.filterwarnings("ignore")

# Add parent directory for strand imports (fallback if not pip installed)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from strand import STRANDVectorizerFast
from data_utils import load_tu_dataset, graphs_to_diagrams
from gudhi_baselines import (
    get_gudhi_vector_methods, get_gudhi_kernel_methods, get_gudhi_learned_methods,
    ALL_GUDHI_KEYS, GUDHI_VECTOR_KEYS, GUDHI_KERNEL_KEYS, GUDHI_LEARNED_KEYS,
)


# ============================================================================
# Baseline Vectorizers
# ============================================================================

class PersistenceImageVectorizer(BaseEstimator, TransformerMixin):
    """
    Persistence Image vectorizer using giotto-tda.
    
    Wraps gtda.diagrams.PersistenceImage for compatibility.
    
    Parameters
    ----------
    n_bins : int
        Resolution of the image (n_bins x n_bins per dimension)
    sigma : float
        Bandwidth of Gaussian kernel
    weight_function : callable or None
        Weighting function w(birth, death). Default uses persistence: d - b.
        Pass None for uniform weighting.
    homology_dims : tuple
        Homology dimensions to include
    """
    
    def __init__(self, n_bins=50, sigma=0.1, weight_function="persistence", homology_dims=(0, 1)):
        self.n_bins = n_bins
        self.sigma = sigma
        self.weight_function = weight_function
        self.homology_dims = homology_dims
    
    def fit(self, X, y=None):
        # Convert to giotto format and fit
        X_giotto = self._to_giotto(X)
        
        from gtda.diagrams import PersistenceImage
        
        # Set up weight function
        if self.weight_function == "persistence":
            # Default: linear persistence weighting
            weight_fn = None  # giotto default
        elif self.weight_function is None:
            # Uniform weighting
            weight_fn = lambda x: np.ones(x.shape[0])
        else:
            weight_fn = self.weight_function
        
        self.pi_ = PersistenceImage(
            n_bins=self.n_bins,
            sigma=self.sigma,
            weight_function=weight_fn,
        )
        self.pi_.fit(X_giotto)
        return self
    
    def transform(self, X):
        X_giotto = self._to_giotto(X)
        result = self.pi_.transform(X_giotto)
        # Flatten to 2D: (n_samples, n_features)
        return result.reshape(result.shape[0], -1)
    
    def _to_giotto(self, diagrams):
        """Convert dict diagrams to giotto-tda 3D array format."""
        # Find max points PER DIMENSION (giotto-tda requires this)
        max_pts_per_dim = {dim: 1 for dim in self.homology_dims}  # at least 1
        
        for diag in diagrams:
            for dim in self.homology_dims:
                if dim in diag and len(diag[dim]) > 0:
                    pts = diag[dim]
                    finite = pts[np.isfinite(pts[:, 1])]
                    max_pts_per_dim[dim] = max(max_pts_per_dim[dim], len(finite))
        
        # Total points needed
        total_pts = sum(max_pts_per_dim.values())
        n_samples = len(diagrams)
        
        # Build 3D array: (n_samples, total_pts, 3)
        # Initialize with diagonal points (birth=death) as padding for each dim
        result = np.zeros((n_samples, total_pts, 3))
        
        # Set dimension column for padding points
        offset = 0
        for dim in self.homology_dims:
            n_pts = max_pts_per_dim[dim]
            result[:, offset:offset + n_pts, 2] = dim  # dimension for all padding
            offset += n_pts
        
        # Fill actual points
        for i, diag in enumerate(diagrams):
            offset = 0
            for dim in self.homology_dims:
                n_pts = max_pts_per_dim[dim]
                
                if dim in diag and len(diag[dim]) > 0:
                    pts = diag[dim]
                    finite_mask = np.isfinite(pts[:, 1])
                    finite_pts = pts[finite_mask]
                    
                    n = len(finite_pts)
                    if n > 0:
                        result[i, offset:offset + n, 0] = finite_pts[:, 0]  # birth
                        result[i, offset:offset + n, 1] = finite_pts[:, 1]  # death
                        # dimension already set above
                
                offset += n_pts
        
        return result


class PersistenceLandscapeVectorizer(BaseEstimator, TransformerMixin):
    """
    Persistence Landscape vectorizer using giotto-tda.
    """
    
    def __init__(self, n_bins=50, n_layers=5, homology_dims=(0, 1)):
        self.n_bins = n_bins
        self.n_layers = n_layers
        self.homology_dims = homology_dims
    
    def fit(self, X, y=None):
        X_giotto = self._to_giotto(X)
        
        from gtda.diagrams import PersistenceLandscape
        self.pl_ = PersistenceLandscape(
            n_bins=self.n_bins,
            n_layers=self.n_layers,
        )
        self.pl_.fit(X_giotto)
        return self
    
    def transform(self, X):
        X_giotto = self._to_giotto(X)
        result = self.pl_.transform(X_giotto)
        # Flatten to 2D: (n_samples, n_features)
        return result.reshape(result.shape[0], -1)
    
    def _to_giotto(self, diagrams):
        """Convert dict diagrams to giotto-tda 3D array format."""
        # Find max points PER DIMENSION (giotto-tda requires this)
        max_pts_per_dim = {dim: 1 for dim in self.homology_dims}  # at least 1
        
        for diag in diagrams:
            for dim in self.homology_dims:
                if dim in diag and len(diag[dim]) > 0:
                    pts = diag[dim]
                    finite = pts[np.isfinite(pts[:, 1])]
                    max_pts_per_dim[dim] = max(max_pts_per_dim[dim], len(finite))
        
        # Total points needed
        total_pts = sum(max_pts_per_dim.values())
        n_samples = len(diagrams)
        
        # Build 3D array: (n_samples, total_pts, 3)
        result = np.zeros((n_samples, total_pts, 3))
        
        # Set dimension column for padding points
        offset = 0
        for dim in self.homology_dims:
            n_pts = max_pts_per_dim[dim]
            result[:, offset:offset + n_pts, 2] = dim
            offset += n_pts
        
        # Fill actual points
        for i, diag in enumerate(diagrams):
            offset = 0
            for dim in self.homology_dims:
                n_pts = max_pts_per_dim[dim]
                
                if dim in diag and len(diag[dim]) > 0:
                    pts = diag[dim]
                    finite_mask = np.isfinite(pts[:, 1])
                    finite_pts = pts[finite_mask]
                    
                    n = len(finite_pts)
                    if n > 0:
                        result[i, offset:offset + n, 0] = finite_pts[:, 0]
                        result[i, offset:offset + n, 1] = finite_pts[:, 1]
                
                offset += n_pts
        
        return result


class BettiCurveVectorizer(BaseEstimator, TransformerMixin):
    """
    Betti Curve vectorizer using giotto-tda.
    
    Betti curves count the number of features alive at each filtration value.
    This is conceptually similar to STRAND's survival curve (both track "alive" features),
    but Betti curves use raw counts while STRAND uses survival probabilities.
    """
    
    def __init__(self, n_bins=50, homology_dims=(0, 1)):
        self.n_bins = n_bins
        self.homology_dims = homology_dims
    
    def fit(self, X, y=None):
        X_giotto = self._to_giotto(X)
        
        from gtda.diagrams import BettiCurve
        self.bc_ = BettiCurve(n_bins=self.n_bins)
        self.bc_.fit(X_giotto)
        return self
    
    def transform(self, X):
        X_giotto = self._to_giotto(X)
        result = self.bc_.transform(X_giotto)
        # Flatten to 2D: (n_samples, n_features)
        return result.reshape(result.shape[0], -1)
    
    def _to_giotto(self, diagrams):
        """Convert dict diagrams to giotto-tda 3D array format."""
        max_pts_per_dim = {dim: 1 for dim in self.homology_dims}
        
        for diag in diagrams:
            for dim in self.homology_dims:
                if dim in diag and len(diag[dim]) > 0:
                    pts = diag[dim]
                    finite = pts[np.isfinite(pts[:, 1])]
                    max_pts_per_dim[dim] = max(max_pts_per_dim[dim], len(finite))
        
        total_pts = sum(max_pts_per_dim.values())
        n_samples = len(diagrams)
        
        result = np.zeros((n_samples, total_pts, 3))
        
        offset = 0
        for dim in self.homology_dims:
            n_pts = max_pts_per_dim[dim]
            result[:, offset:offset + n_pts, 2] = dim
            offset += n_pts
        
        for i, diag in enumerate(diagrams):
            offset = 0
            for dim in self.homology_dims:
                n_pts = max_pts_per_dim[dim]
                
                if dim in diag and len(diag[dim]) > 0:
                    pts = diag[dim]
                    finite_mask = np.isfinite(pts[:, 1])
                    finite_pts = pts[finite_mask]
                    
                    n = len(finite_pts)
                    if n > 0:
                        result[i, offset:offset + n, 0] = finite_pts[:, 0]
                        result[i, offset:offset + n, 1] = finite_pts[:, 1]
                
                offset += n_pts
        
        return result


# ============================================================================
# Benchmark Configuration
# ============================================================================

DATASETS = [
    "PROTEINS",
    "IMDB-BINARY", 
    "IMDB-MULTI",
    "MUTAG",
    "NCI1",
    "PTC_MR",
    "ENZYMES",
    "DD",
    "DHFR",
    "COX2",
]

# The setting of the paper's classification benchmark (Tables 3, 4 and 14-21):
# one grid from 0 to the largest value in the training folds, the median read
# off the grid with the grid ends as the two bound columns, and the closed risk
# set for STRAND-B. The package defaults are the estimator described in the
# paper's text; see the STRANDVectorizerFast docstring.
STRAND_SETTING = dict(normalization="global", summary="grid", risk_set="closed")


def _strand(**kwargs):
    return lambda: STRANDVectorizerFast(homology_dims=[0, 1], **STRAND_SETTING, **kwargs)


METHODS = {
    # STRAND variants - n_grid exploration
    "strand_25": {
        "name": "STRAND (g=25)",
        "vectorizer": _strand(n_grid=25),
    },
    "strand_50": {
        "name": "STRAND (g=50)",
        "vectorizer": _strand(n_grid=50),
    },
    "strand_100": {
        "name": "STRAND (g=100)",
        "vectorizer": _strand(n_grid=100),
    },
    # STRAND with entry=birth (left-truncated survival)
    "strand_birth_25": {
        "name": "STRAND-B (g=25)",
        "vectorizer": _strand(n_grid=25, entry="birth"),
    },
    "strand_birth_50": {
        "name": "STRAND-B (g=50)",
        "vectorizer": _strand(n_grid=50, entry="birth"),
    },
    "strand_birth_100": {
        "name": "STRAND-B (g=100)",
        "vectorizer": _strand(n_grid=100, entry="birth"),
    },
    # STRAND with birth features
    "strand_full_25": {
        "name": "STRAND-F (g=25)",
        "vectorizer": _strand(n_grid=25, include_birth_features=True),
    },
    "strand_full_50": {
        "name": "STRAND-F (g=50)",
        "vectorizer": _strand(n_grid=50, include_birth_features=True),
    },
    "strand_full_100": {
        "name": "STRAND-F (g=100)",
        "vectorizer": _strand(n_grid=100, include_birth_features=True),
    },
    # Standard baselines - Persistence Images
    "pi": {
        "name": "PI",
        "vectorizer": lambda: PersistenceImageVectorizer(n_bins=50, homology_dims=(0, 1)),
    },
    "pi_uniform": {
        "name": "PI (uniform)",
        "vectorizer": lambda: PersistenceImageVectorizer(n_bins=50, weight_function=None, homology_dims=(0, 1)),
    },
    # Persistence Landscape
    "pl": {
        "name": "PL",
        "vectorizer": lambda: PersistenceLandscapeVectorizer(
            n_bins=50, n_layers=5, homology_dims=(0, 1)
        ),
    },
    # Betti Curve
    "bc": {
        "name": "BC",
        "vectorizer": lambda: BettiCurveVectorizer(n_bins=50, homology_dims=(0, 1)),
    },
}

# Add GUDHI vectorization and kernel baselines (H0, H1 for graph datasets)
METHODS.update(get_gudhi_vector_methods(homology_dims=[0, 1]))
METHODS.update(get_gudhi_kernel_methods(homology_dims=[0, 1]))
METHODS.update(get_gudhi_learned_methods(homology_dims=[0, 1]))

# Default methods for quick comparison
DEFAULT_METHODS = [
    "strand_50", "strand_birth_50",
    "pi", "pl", "bc",
    "silhouette", "entropy", "swk", "pssk", "perslay",
]

# All STRAND variants for thorough evaluation  
STRAND_VARIANTS = [
    "strand_25", "strand_50", "strand_100",
    "strand_birth_25", "strand_birth_50", "strand_birth_100",
    "strand_full_25", "strand_full_50", "strand_full_100",
]

CLASSIFIERS = {
    "svm": {
        "name": "SVM (RBF)",
        "clf": lambda: SVC(kernel="rbf", C=1.0, gamma="scale"),
    },
    "rf": {
        "name": "Random Forest",
        "clf": lambda: RandomForestClassifier(n_estimators=100, random_state=42),
    },
}


# ============================================================================
# Benchmark Functions
# ============================================================================

def run_single_experiment(
    diagrams: list,
    labels: np.ndarray,
    method_key: str,
    clf_key: str = "svm",
    n_splits: int = 10,
    n_repeats: int = 1,
    seed: int = 42,
) -> dict:
    """
    Run a single classification experiment.
    
    Returns
    -------
    result : dict
        Metrics: accuracy, f1, balanced_accuracy, mcc (mean and std for each)
        Plus: n_features, time_seconds
    """
    method = METHODS[method_key]
    clf_config = CLASSIFIERS[clf_key]
    
    # Convert diagrams to numpy array of objects for sklearn compatibility
    X = np.array(diagrams, dtype=object)
    y = np.array(labels)
    
    # Determine if multiclass
    n_classes = len(np.unique(y))
    
    # Define scoring metrics
    scoring = {
        'accuracy': 'accuracy',
        'balanced_accuracy': 'balanced_accuracy',
        'mcc': make_scorer(matthews_corrcoef),
    }
    
    # F1: use weighted average for all cases (handles multiclass and arbitrary binary labels)
    scoring['f1'] = make_scorer(f1_score, average='weighted', zero_division=0)
    
    # Collect scores across repeats
    all_scores = {metric: [] for metric in scoring.keys()}
    elapsed = 0
    
    method_type = method.get("type", "vector")
    
    for repeat in range(n_repeats):
        cv = StratifiedKFold(
            n_splits=n_splits, 
            shuffle=True, 
            random_state=seed + repeat
        )
        
        if method_type == "learned":
            # Learned methods have built-in classifiers; do manual CV
            start = time.time()
            for train_idx, test_idx in cv.split(X, y):
                X_train, X_test = X[train_idx], X[test_idx]
                y_train, y_test = y[train_idx], y[test_idx]
                
                model = method["vectorizer"]()
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                
                all_scores['accuracy'].append(float((y_pred == y_test).mean()))
                all_scores['balanced_accuracy'].append(
                    float(balanced_accuracy_score(y_test, y_pred)))
                all_scores['f1'].append(
                    float(f1_score(y_test, y_pred, average='weighted', zero_division=0)))
                all_scores['mcc'].append(float(matthews_corrcoef(y_test, y_pred)))
            elapsed += time.time() - start
        else:
            pipe = Pipeline([
                ("vec", method["vectorizer"]()),
                ("scaler", StandardScaler()),
                ("clf", clf_config["clf"]()),
            ]) if method_type != "kernel" else Pipeline([
                ("vec", method["vectorizer"]()),
                ("clf", SVC(kernel="precomputed", C=1.0)),
            ])
            
            start = time.time()
            cv_results = cross_validate(pipe, X, y, cv=cv, scoring=scoring, error_score='raise')
            elapsed += time.time() - start
            
            for metric in scoring.keys():
                scores = cv_results[f'test_{metric}']
                all_scores[metric].extend(scores.tolist())
    
    # Convert to arrays
    for metric in all_scores:
        all_scores[metric] = np.array(all_scores[metric])
    
    # Get feature count
    if method_type == "kernel":
        n_features = len(X)
    elif method_type == "learned":
        # Get feature dim from a quick transform on first sample
        model = method["vectorizer"]()
        model.fit(X[:2], y[:2])
        n_features = model.transform(X[:1]).shape[1]
    else:
        vec = method["vectorizer"]()
        vec.fit(X)
        if hasattr(vec, "n_features_out_"):
            n_features = vec.n_features_out_
        else:
            n_features = vec.transform(X[:1]).shape[1]
    
    result = {
        "method": method["name"],
        "classifier": clf_config["name"],
        "n_features": int(n_features),
        "time_seconds": float(elapsed),
    }
    
    # Add mean and std for each metric
    for metric in all_scores:
        result[f"{metric}_mean"] = float(all_scores[metric].mean())
        result[f"{metric}_std"] = float(all_scores[metric].std())
    
    return result


def run_dataset_benchmark(
    dataset: str,
    data_dir: str,
    methods: list,
    classifiers: list = ["svm"],
    n_splits: int = 10,
    n_repeats: int = 1,
    n_jobs: int = 1,
    seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run benchmark on a single dataset.
    """
    if verbose:
        print(f"\n{'='*60}")
        print(f"Dataset: {dataset}")
        print(f"{'='*60}")
    
    # Load data
    if verbose:
        print("Loading graphs...")
    graphs, labels = load_tu_dataset(dataset, data_dir)
    
    if verbose:
        print(f"  Graphs: {len(graphs)}")
        print(f"  Classes: {len(np.unique(labels))}")
    
    # Compute persistence diagrams
    if verbose:
        print("Computing persistence diagrams...")
    diagrams = graphs_to_diagrams(graphs, n_jobs=n_jobs, verbose=verbose)
    
    # Run experiments
    results = []
    
    for method_key in methods:
        if method_key not in METHODS:
            print(f"  Warning: Unknown method '{method_key}', skipping")
            continue
        
        for clf_key in classifiers:
            if clf_key not in CLASSIFIERS:
                print(f"  Warning: Unknown classifier '{clf_key}', skipping")
                continue
            
            # Kernel methods only work with precomputed SVC, skip other classifiers
            # Learned methods have built-in classifiers, only run once (under "svm" key)
            method_type = METHODS[method_key].get("type", "vector")
            if method_type in ("kernel", "learned") and clf_key != "svm":
                if verbose:
                    label = "kernel → precomputed SVC only" if method_type == "kernel" \
                        else "learned → end-to-end, no external classifier"
                    print(f"  Skipping {METHODS[method_key]['name']} + "
                          f"{CLASSIFIERS[clf_key]['name']} ({label})")
                continue
            
            if verbose:
                print(f"  Running {METHODS[method_key]['name']} + {CLASSIFIERS[clf_key]['name']}...")
            
            try:
                result = run_single_experiment(
                    diagrams=diagrams,
                    labels=labels,
                    method_key=method_key,
                    clf_key=clf_key,
                    n_splits=n_splits,
                    n_repeats=n_repeats,
                    seed=seed,
                )
                result["dataset"] = dataset
                result["n_graphs"] = len(graphs)
                result["n_classes"] = len(np.unique(labels))
                results.append(result)
                
                if verbose:
                    print(f"    Acc: {result['accuracy_mean']:.1%} | "
                          f"F1: {result['f1_mean']:.1%} | "
                          f"BalAcc: {result['balanced_accuracy_mean']:.1%} | "
                          f"MCC: {result['mcc_mean']:.3f}")
            
            except Exception as e:
                print(f"    ERROR: {e}")
                results.append({
                    "dataset": dataset,
                    "method": METHODS[method_key]["name"],
                    "classifier": CLASSIFIERS[clf_key]["name"],
                    "accuracy_mean": np.nan,
                    "accuracy_std": np.nan,
                    "f1_mean": np.nan,
                    "f1_std": np.nan,
                    "balanced_accuracy_mean": np.nan,
                    "balanced_accuracy_std": np.nan,
                    "mcc_mean": np.nan,
                    "mcc_std": np.nan,
                    "error": str(e),
                })
    
    return pd.DataFrame(results)


def run_full_benchmark(
    datasets: list,
    data_dir: str,
    methods: list,
    classifiers: list = ["svm"],
    output_dir: str = "./results",
    n_splits: int = 10,
    n_repeats: int = 1,
    n_jobs: int = 1,
    seed: int = 42,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Run benchmark on multiple datasets.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    all_results = []
    
    for dataset in datasets:
        try:
            df = run_dataset_benchmark(
                dataset=dataset,
                data_dir=data_dir,
                methods=methods,
                classifiers=classifiers,
                n_splits=n_splits,
                n_repeats=n_repeats,
                n_jobs=n_jobs,
                seed=seed,
                verbose=verbose,
            )
            all_results.append(df)
            
            # Save intermediate results
            df.to_csv(output_path / f"{dataset}_results.csv", index=False)
        
        except Exception as e:
            print(f"ERROR on {dataset}: {e}")
    
    # Combine all results
    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        
        # Save combined results
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        combined.to_csv(output_path / f"benchmark_results_{timestamp}.csv", index=False)
        combined.to_csv(output_path / "benchmark_results_latest.csv", index=False)
        
        return combined
    
    return pd.DataFrame()


def print_summary_table(df: pd.DataFrame):
    """Print formatted summary table."""
    if df.empty:
        print("No results to display")
        return
    
    metrics = ['accuracy', 'f1', 'balanced_accuracy', 'mcc']
    
    for metric in metrics:
        col = f"{metric}_mean"
        if col not in df.columns:
            continue
            
        # Pivot table: datasets as rows, methods as columns
        pivot = df.pivot_table(
            index="dataset",
            columns="method",
            values=col,
            aggfunc="first"
        )
        
        metric_name = metric.upper().replace('_', ' ')
        print("\n" + "="*80)
        print(f"BENCHMARK RESULTS ({metric_name} %)")
        print("="*80)
        
        # Format as percentage
        formatted = pivot.applymap(lambda x: f"{x*100:.1f}" if pd.notna(x) else "-")
        print(formatted.to_string())
        
        # Print averages
        print("-"*80)
        means = pivot.mean()
        print("Average:", end="  ")
        for method, val in means.items():
            print(f"{method}: {val*100:.1f}%", end="  ")
        print()


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="STRAND Benchmark: Compare TDA vectorization methods"
    )
    parser.add_argument(
        "--dataset", type=str, default="PROTEINS",
        help="Dataset name or 'all' for all datasets"
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data",
        help="Directory containing datasets"
    )
    parser.add_argument(
        "--methods", type=str, nargs="+", 
        default=DEFAULT_METHODS,
        help=f"Methods to compare. Available: {list(METHODS.keys())}"
    )
    parser.add_argument(
        "--classifiers", type=str, nargs="+",
        default=["svm"],
        help="Classifiers to use (svm, rf)"
    )
    parser.add_argument(
        "--output", type=str, default="./results",
        help="Output directory for results"
    )
    parser.add_argument(
        "--n-splits", type=int, default=10,
        help="Number of CV folds"
    )
    parser.add_argument(
        "--n-repeats", type=int, default=1,
        help="Number of CV repeats"
    )
    parser.add_argument(
        "--n-jobs", type=int, default=1,
        help="Number of parallel jobs for persistence computation"
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed"
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress verbose output"
    )
    parser.add_argument(
        "--all-strand", action="store_true",
        help="Run all STRAND variants + all baselines"
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run all methods on all datasets with both classifiers"
    )
    
    args = parser.parse_args()
    
    # Determine datasets
    if args.dataset.lower() == "all" or args.all:
        datasets = DATASETS
    else:
        datasets = [args.dataset]
    
    # Determine methods
    if args.all or args.all_strand:
        methods = STRAND_VARIANTS + ["pi", "pi_uniform", "pl", "bc"] + ALL_GUDHI_KEYS
    else:
        methods = args.methods
    
    # Determine classifiers
    if args.all:
        classifiers = ["svm", "rf"]
    else:
        classifiers = args.classifiers
    
    # Run benchmark
    results = run_full_benchmark(
        datasets=datasets,
        data_dir=args.data_dir,
        methods=methods,
        classifiers=classifiers,
        output_dir=args.output,
        n_splits=args.n_splits,
        n_repeats=args.n_repeats,
        n_jobs=args.n_jobs,
        seed=args.seed,
        verbose=not args.quiet,
    )
    
    # Print summary
    print_summary_table(results)
    
    print(f"\nResults saved to {args.output}/")


if __name__ == "__main__":
    main()