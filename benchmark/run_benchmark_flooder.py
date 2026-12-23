#!/usr/bin/env python3
"""
STRAND Benchmark on Flood Complex Datasets.

Extends the STRAND benchmark from TU Dortmund graph datasets to 3D point cloud
classification using the flood complex (Graf et al., NeurIPS 2025) for computing
persistent homology.

Datasets: swisscheese, rocks, modelnet10, mcb, corals

Usage:
    # Single dataset
    python run_benchmark_flooder.py --dataset corals --output results_flooder/

    # All datasets
    python run_benchmark_flooder.py --dataset all --output results_flooder/

    # Compute diagrams only (no classification)
    python run_benchmark_flooder.py --dataset rocks --diagrams-only

    # Use pre-cached diagrams
    python run_benchmark_flooder.py --dataset rocks --diagrams-dir ./diagrams/rocks

Requirements:
    pip install flooder gudhi torch numpy scikit-learn pandas
    (flooder requires CUDA-capable GPU for flood complex computation)
"""

import os
import sys
import json
import time
import hashlib
import argparse
import warnings
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    make_scorer,
    matthews_corrcoef,
    f1_score,
    balanced_accuracy_score,
)

warnings.filterwarnings("ignore")

# Add parent directory for strand imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from strand import STRANDVectorizerFast
from gudhi_baselines import (
    get_gudhi_vector_methods, get_gudhi_kernel_methods, get_gudhi_learned_methods,
    ALL_GUDHI_KEYS, GUDHI_VECTOR_KEYS, GUDHI_KERNEL_KEYS, GUDHI_LEARNED_KEYS,
)


# ============================================================================
# Flooder Dataset Loading
# ============================================================================

FLOODER_DATASETS = {
    "swisscheese": {
        "name": "SwissCheese",
        "class": "SwisscheeseDataset",
        "n_landmarks": 2000,
        "points_per_edge": 20,
        "max_dimension": 3,      # H0, H1, H2 (voids are the signal)
        "description": "Synthetic point clouds with spherical voids (k=10 vs k=20)",
    },
    "rocks": {
        "name": "Rocks",
        "class": "RocksDataset",
        "n_landmarks": 2000,
        "points_per_edge": 20,
        "max_dimension": 3,
        "description": "Synthetic porous rock samples (fractal noise vs blobs)",
    },
    "modelnet10": {
        "name": "ModelNet10",
        "class": "ModelNet10Dataset",
        "n_landmarks": 2000,
        "points_per_edge": 20,
        "max_dimension": 3,
        "description": "3D CAD objects (10 classes, 250k pts)",
    },
    "mcb": {
        "name": "MCB",
        "class": "MCBDataset",
        "n_landmarks": 2000,
        "points_per_edge": 20,
        "max_dimension": 3,
        "description": "Mechanical components (21 classes, 1M pts)",
    },
    "corals": {
        "name": "Corals",
        "class": "CoralDataset",
        "n_landmarks": 2000,
        "points_per_edge": 20,
        "max_dimension": 3,
        "description": "Coral surface scans (2 genera, 81 samples, 1M pts)",
    },
}


def load_flooder_dataset(dataset_key, data_dir="./data_flooder"):
    """
    Load a flooder dataset, returning the dataset object.

    Parameters
    ----------
    dataset_key : str
        One of: swisscheese, rocks, modelnet10, mcb, corals
    data_dir : str
        Root directory for dataset storage (auto-downloads if needed)

    Returns
    -------
    dataset : flooder dataset object
        Iterable dataset with .x (point cloud tensor) and .y (label)
    """
    from flooder.datasets import (
        CoralDataset,
        MCBDataset,
        RocksDataset,
        ModelNet10Dataset,
        SwisscheeseDataset,
    )

    dataset_dir = os.path.join(data_dir, dataset_key)
    os.makedirs(dataset_dir, exist_ok=True)

    dataset_classes = {
        "swisscheese": SwisscheeseDataset,
        "rocks": RocksDataset,
        "modelnet10": ModelNet10Dataset,
        "mcb": MCBDataset,
        "corals": CoralDataset,
    }

    cls = dataset_classes[dataset_key]

    if dataset_key == "swisscheese":
        # SwisscheeseDataset has extra generation params
        dataset = cls(
            root=dataset_dir,
            ks=[10, 20],
            num_per_class=500,
            num_points=1_000_000,
        )
    else:
        dataset = cls(root=dataset_dir)

    return dataset


# ============================================================================
# Persistence Diagram Computation via Flood Complex
# ============================================================================

def compute_flood_diagram(
    point_cloud,
    n_landmarks=2000,
    points_per_edge=20,
    max_dimension=3,
    device="cuda",
):
    """
    Compute persistence diagram for a single point cloud using the flood complex.

    Parameters
    ----------
    point_cloud : torch.Tensor
        (N, 3) point cloud tensor
    n_landmarks : int
        Number of landmarks for FPS
    points_per_edge : int
        Resolution for filtration value computation
    max_dimension : int
        Max simplicial dimension (3 -> computes H0, H1, H2)
    device : str
        torch device for computation

    Returns
    -------
    diagram : dict
        {0: np.array of (birth, death), 1: ..., 2: ...}
    """
    from flooder import flood_complex

    pts = point_cloud.to(device)

    stree = flood_complex(
        points=pts,
        landmarks=n_landmarks,
        max_dimension=max_dimension,
        points_per_edge=points_per_edge,
        return_simplex_tree=True,
        start_idx=0,
    )
    stree.compute_persistence()

    diagram = {}
    for dim in range(max_dimension):  # 0, 1, 2
        intervals = stree.persistence_intervals_in_dimension(dim)
        if len(intervals) > 0:
            arr = np.array(intervals, dtype=np.float64)
            # Remove infinite death times for vectorization
            finite_mask = np.isfinite(arr[:, 1])
            diagram[dim] = arr[finite_mask]
        else:
            diagram[dim] = np.empty((0, 2), dtype=np.float64)

    return diagram


def _load_cached_metadata(diagrams_dir, max_dimension):
    """
    Try to load labels, splits, and diagrams from cache.
    Returns (diagrams, labels, splits) or None if cache is incomplete.
    """
    cache_dir = Path(diagrams_dir)
    meta_path = cache_dir / "metadata.json"

    if not meta_path.exists():
        return None

    with open(meta_path) as f:
        meta = json.load(f)

    labels = np.array(meta["labels"], dtype=int)
    splits = meta["splits"]
    sample_names = meta["sample_names"]
    n_samples = len(labels)

    # Load all cached diagrams
    print(f"  Loading {n_samples} cached diagrams...", flush=True)
    diagrams = [None] * n_samples
    for i, name in enumerate(sample_names):
        cache_file = cache_dir / f"{name}.npz"
        if not cache_file.exists():
            print(f"  Cache incomplete at sample {i}/{n_samples}, falling back to dataset")
            return None  # incomplete cache
        cached = np.load(cache_file, allow_pickle=True)
        diagram = {}
        for dim in range(max_dimension):
            key = f"dim_{dim}"
            if key in cached:
                diagram[dim] = cached[key]
            else:
                diagram[dim] = np.empty((0, 2), dtype=np.float64)
        diagrams[i] = diagram
        if (i + 1) % 500 == 0 or i == n_samples - 1:
            print(f"    [{i+1}/{n_samples}]", flush=True)

    return diagrams, labels, splits


def compute_all_diagrams(
    dataset,
    dataset_key,
    diagrams_dir=None,
    n_landmarks=2000,
    points_per_edge=20,
    max_dimension=3,
    device="cuda",
    verbose=True,
):
    """
    Compute or load cached persistence diagrams for all samples in a dataset.

    Parameters
    ----------
    dataset : flooder dataset object
    dataset_key : str
        Dataset identifier for cache directory naming
    diagrams_dir : str or None
        Directory for caching diagrams. If None, uses ./diagrams/<dataset_key>/
    n_landmarks, points_per_edge, max_dimension : int
        Flood complex parameters
    device : str
        torch device
    verbose : bool

    Returns
    -------
    diagrams : list of dict
        Each dict maps dimension -> np.array of (birth, death) pairs
    labels : np.array
        Integer class labels
    """
    if diagrams_dir is None:
        diagrams_dir = f"./diagrams/{dataset_key}"
    cache_dir = Path(diagrams_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Try loading everything from cache (no dataset loading needed)
    cached = _load_cached_metadata(diagrams_dir, max_dimension)
    if cached is not None:
        diagrams, labels, splits_meta = cached
        if verbose:
            print(f"  Loaded {len(diagrams)} diagrams from cache (no dataset loading)")
            for dim in range(max_dimension):
                counts = [len(d[dim]) for d in diagrams]
                print(f"  H{dim}: {np.mean(counts):.0f} features/sample "
                      f"(range: {np.min(counts)}-{np.max(counts)})")
        return diagrams, labels, splits_meta

    # Save computation config for reproducibility
    config = {
        "dataset": dataset_key,
        "n_landmarks": n_landmarks,
        "points_per_edge": points_per_edge,
        "max_dimension": max_dimension,
    }
    config_path = cache_dir / "config.json"
    if not config_path.exists():
        with open(config_path, "w") as f:
            json.dump(config, f, indent=2)

    n_samples = len(dataset)
    diagrams = [None] * n_samples
    labels = np.zeros(n_samples, dtype=int)
    sample_names = []

    n_cached = 0
    n_computed = 0
    total_time = 0.0

    for i in range(n_samples):
        data = dataset[i]
        labels[i] = int(data.y)

        # Use sample name for cache key if available, else index
        sample_name = getattr(data, "name", f"sample_{i:05d}")
        sample_names.append(sample_name)
        cache_file = cache_dir / f"{sample_name}.npz"

        if cache_file.exists():
            # Load cached diagram
            cached = np.load(cache_file, allow_pickle=True)
            diagram = {}
            for dim in range(max_dimension):
                key = f"dim_{dim}"
                if key in cached:
                    diagram[dim] = cached[key]
                else:
                    diagram[dim] = np.empty((0, 2), dtype=np.float64)
            diagrams[i] = diagram
            n_cached += 1
        else:
            # Compute diagram
            start = time.time()
            diagram = compute_flood_diagram(
                point_cloud=data.x,
                n_landmarks=n_landmarks,
                points_per_edge=points_per_edge,
                max_dimension=max_dimension,
                device=device,
            )
            elapsed = time.time() - start
            total_time += elapsed
            n_computed += 1

            # Cache to disk
            save_dict = {f"dim_{dim}": diagram[dim] for dim in diagram}
            np.savez_compressed(cache_file, **save_dict)

            diagrams[i] = diagram

            if verbose and n_computed % 10 == 0:
                n_features = sum(len(diagram[d]) for d in diagram)
                print(
                    f"  [{n_cached + n_computed}/{n_samples}] "
                    f"{sample_name}: {n_features} features, {elapsed:.1f}s"
                )

    if verbose:
        print(f"  Diagrams: {n_cached} cached, {n_computed} computed")
        if n_computed > 0:
            print(f"  Avg compute time: {total_time / n_computed:.1f}s")

        # Print diagram statistics
        all_counts = {dim: [] for dim in range(max_dimension)}
        for diag in diagrams:
            for dim in range(max_dimension):
                all_counts[dim].append(len(diag[dim]))
        for dim in range(max_dimension):
            counts = all_counts[dim]
            print(
                f"  H{dim}: {np.mean(counts):.0f} features/sample "
                f"(range: {np.min(counts)}-{np.max(counts)})"
            )

    # Save metadata cache for future runs (skip full dataset loading)
    meta_path = cache_dir / "metadata.json"
    print(f"  Saving metadata to {meta_path.resolve()}...")
    try:
        splits_data = {}
        if hasattr(dataset, 'splits'):
            for k, v in dataset.splits.items():
                split_entry = {}
                for sk, sv in v.items():
                    if hasattr(sv, 'tolist'):
                        split_entry[sk] = sv.tolist()
                    elif isinstance(sv, (list, tuple)):
                        split_entry[sk] = [int(x) for x in sv]
                    else:
                        split_entry[sk] = sv
                splits_data[str(k)] = split_entry
        meta = {
            "labels": labels.tolist(),
            "sample_names": sample_names,
            "splits": splits_data,
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f)
        print(f"  Saved metadata cache ({meta_path.stat().st_size} bytes)")
    except Exception as e:
        print(f"  ERROR saving metadata: {e}")
        import traceback
        traceback.print_exc()

    # Return splits from the dataset
    ret_splits = {}
    if hasattr(dataset, 'splits'):
        for k, v in dataset.splits.items():
            split_entry = {}
            for sk, sv in v.items():
                if hasattr(sv, 'tolist'):
                    split_entry[sk] = sv.tolist()
                elif isinstance(sv, (list, tuple)):
                    split_entry[sk] = [int(x) for x in sv]
                else:
                    split_entry[sk] = sv
            ret_splits[str(k)] = split_entry

    return diagrams, labels, ret_splits


# ============================================================================
# Baseline Vectorizers (same as run_benchmark.py but with H2 support)
# ============================================================================

class PersistenceImageVectorizer(BaseEstimator, TransformerMixin):
    """Persistence Image vectorizer using giotto-tda."""

    def __init__(self, n_bins=50, sigma=0.1, weight_function="persistence",
                 homology_dims=(0, 1, 2)):
        self.n_bins = n_bins
        self.sigma = sigma
        self.weight_function = weight_function
        self.homology_dims = homology_dims

    def fit(self, X, y=None):
        X_giotto = self._to_giotto(X)
        from gtda.diagrams import PersistenceImage

        weight_fn = None if self.weight_function == "persistence" else (
            (lambda x: np.ones(x.shape[0])) if self.weight_function is None
            else self.weight_function
        )
        self.pi_ = PersistenceImage(n_bins=self.n_bins, sigma=self.sigma,
                                     weight_function=weight_fn)
        self.pi_.fit(X_giotto)
        return self

    def transform(self, X):
        X_giotto = self._to_giotto(X)
        result = self.pi_.transform(X_giotto)
        return result.reshape(result.shape[0], -1)

    def _to_giotto(self, diagrams):
        max_pts_per_dim = {dim: 1 for dim in self.homology_dims}
        for diag in diagrams:
            for dim in self.homology_dims:
                if dim in diag and len(diag[dim]) > 0:
                    max_pts_per_dim[dim] = max(max_pts_per_dim[dim], len(diag[dim]))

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
                    n = len(pts)
                    if n > 0:
                        result[i, offset:offset + n, 0] = pts[:, 0]
                        result[i, offset:offset + n, 1] = pts[:, 1]
                offset += n_pts
        return result


class PersistenceLandscapeVectorizer(BaseEstimator, TransformerMixin):
    """Persistence Landscape vectorizer using giotto-tda."""

    def __init__(self, n_bins=50, n_layers=5, homology_dims=(0, 1, 2)):
        self.n_bins = n_bins
        self.n_layers = n_layers
        self.homology_dims = homology_dims

    def fit(self, X, y=None):
        X_giotto = self._to_giotto(X)
        from gtda.diagrams import PersistenceLandscape
        self.pl_ = PersistenceLandscape(n_bins=self.n_bins, n_layers=self.n_layers)
        self.pl_.fit(X_giotto)
        return self

    def transform(self, X):
        X_giotto = self._to_giotto(X)
        result = self.pl_.transform(X_giotto)
        return result.reshape(result.shape[0], -1)

    def _to_giotto(self, diagrams):
        max_pts_per_dim = {dim: 1 for dim in self.homology_dims}
        for diag in diagrams:
            for dim in self.homology_dims:
                if dim in diag and len(diag[dim]) > 0:
                    max_pts_per_dim[dim] = max(max_pts_per_dim[dim], len(diag[dim]))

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
                    n = len(pts)
                    if n > 0:
                        result[i, offset:offset + n, 0] = pts[:, 0]
                        result[i, offset:offset + n, 1] = pts[:, 1]
                offset += n_pts
        return result


class BettiCurveVectorizer(BaseEstimator, TransformerMixin):
    """Betti Curve vectorizer using giotto-tda."""

    def __init__(self, n_bins=50, homology_dims=(0, 1, 2)):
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
        return result.reshape(result.shape[0], -1)

    def _to_giotto(self, diagrams):
        max_pts_per_dim = {dim: 1 for dim in self.homology_dims}
        for diag in diagrams:
            for dim in self.homology_dims:
                if dim in diag and len(diag[dim]) > 0:
                    max_pts_per_dim[dim] = max(max_pts_per_dim[dim], len(diag[dim]))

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
                    n = len(pts)
                    if n > 0:
                        result[i, offset:offset + n, 0] = pts[:, 0]
                        result[i, offset:offset + n, 1] = pts[:, 1]
                offset += n_pts
        return result


# ============================================================================
# Method & Classifier Configuration
# ============================================================================

HOMOLOGY_DIMS_3D = [0, 1, 2]

# The setting of the paper's classification benchmark (Tables 3, 4 and 14-21):
# one grid from 0 to the largest value in the training folds, the median read
# off the grid with the grid ends as the two bound columns, and the closed risk
# set for STRAND-B. The package defaults are the estimator described in the
# paper's text; see the STRANDVectorizerFast docstring.
STRAND_SETTING = dict(normalization="global", summary="grid", risk_set="closed")


def _strand(**kwargs):
    return lambda: STRANDVectorizerFast(homology_dims=HOMOLOGY_DIMS_3D, **STRAND_SETTING, **kwargs)


METHODS = {
    # STRAND variants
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
    # Baselines
    "pi": {
        "name": "PI",
        "vectorizer": lambda: PersistenceImageVectorizer(
            n_bins=50, homology_dims=(0, 1, 2)
        ),
    },
    "pi_uniform": {
        "name": "PI (uniform)",
        "vectorizer": lambda: PersistenceImageVectorizer(
            n_bins=50, weight_function=None, homology_dims=(0, 1, 2)
        ),
    },
    "pl": {
        "name": "PL",
        "vectorizer": lambda: PersistenceLandscapeVectorizer(
            n_bins=50, n_layers=5, homology_dims=(0, 1, 2)
        ),
    },
    "bc": {
        "name": "BC",
        "vectorizer": lambda: BettiCurveVectorizer(n_bins=50, homology_dims=(0, 1, 2)),
    },
}

# Add GUDHI vectorization and kernel baselines (H0, H1, H2 for 3D point clouds)
METHODS.update(get_gudhi_vector_methods(homology_dims=HOMOLOGY_DIMS_3D))
METHODS.update(get_gudhi_kernel_methods(homology_dims=HOMOLOGY_DIMS_3D))
METHODS.update(get_gudhi_learned_methods(homology_dims=HOMOLOGY_DIMS_3D))

DEFAULT_METHODS = [
    "strand_50", "strand_birth_50",
    "pi", "pl", "bc",
    "silhouette", "entropy", "swk", "pssk", "perslay",
]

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
# Benchmark Functions — Using Flooder's Own Train/Test Splits
# ============================================================================

def run_single_experiment_split(
    train_diagrams,
    train_labels,
    test_diagrams,
    test_labels,
    method_key,
    clf_key="svm",
):
    """
    Run a single classification experiment on a given train/test split.

    Returns
    -------
    result : dict
        accuracy, balanced_accuracy, f1, mcc, n_features, time_seconds
    """
    method = METHODS[method_key]
    clf_config = CLASSIFIERS[clf_key]

    X_train = np.array(train_diagrams, dtype=object)
    y_train = np.array(train_labels)
    X_test = np.array(test_diagrams, dtype=object)
    y_test = np.array(test_labels)

    # Build pipeline: kernel methods skip scaler and use precomputed SVC
    # Learned methods (e.g. PersLay learned) have their own classifier built-in
    method_type = method.get("type", "vector")

    if method_type == "learned":
        # Learned methods handle fit+predict internally
        model = method["vectorizer"]()
        start = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        elapsed = time.time() - start

        # Feature count from the learned embedding
        n_features = model.transform(X_test[:1]).shape[1]

        n_classes = len(np.unique(np.concatenate([y_train, y_test])))
        f1_avg = "weighted"

        return {
            "method": method["name"],
            "classifier": "end-to-end",
            "accuracy": float((y_pred == y_test).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            "f1": float(f1_score(y_test, y_pred, average=f1_avg, zero_division=0)),
            "mcc": float(matthews_corrcoef(y_test, y_pred)),
            "n_features": int(n_features),
            "time_seconds": float(elapsed),
        }

    if method_type == "kernel":
        pipe = Pipeline([
            ("vec", method["vectorizer"]()),
            ("clf", SVC(kernel="precomputed", C=1.0)),
        ])
    else:
        pipe = Pipeline([
            ("vec", method["vectorizer"]()),
            ("scaler", StandardScaler()),
            ("clf", clf_config["clf"]()),
        ])

    start = time.time()
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    elapsed = time.time() - start

    # Get feature count
    if method_type == "kernel":
        n_features = len(train_diagrams)  # kernel matrix dimension
    else:
        n_features = pipe.named_steps["scaler"].n_features_in_

    n_classes = len(np.unique(np.concatenate([y_train, y_test])))
    f1_avg = "weighted"

    return {
        "method": method["name"],
        "classifier": clf_config["name"],
        "accuracy": float((y_pred == y_test).mean()),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred, average=f1_avg, zero_division=0)),
        "mcc": float(matthews_corrcoef(y_test, y_pred)),
        "n_features": int(n_features),
        "time_seconds": float(elapsed),
    }


def run_dataset_benchmark(
    dataset_key,
    data_dir="./data_flooder",
    diagrams_dir=None,
    methods=None,
    classifiers=None,
    n_splits=10,
    device="cuda",
    seed=42,
    verbose=True,
):
    """
    Run benchmark on a single flooder dataset using the paper's train/test splits.

    The flooder datasets provide 10 pre-defined 80/20 train/test splits.
    We use train+val as training data, test as held-out evaluation.
    """
    if methods is None:
        methods = DEFAULT_METHODS
    if classifiers is None:
        classifiers = ["svm"]

    ds_config = FLOODER_DATASETS[dataset_key]

    if verbose:
        print(f"\n{'=' * 60}", flush=True)
        print(f"Dataset: {ds_config['name']} ({ds_config['description']})", flush=True)
        print(f"{'=' * 60}", flush=True)

    # Try loading diagrams + labels + splits from cache (skip full dataset loading)
    if diagrams_dir is None:
        _diagrams_dir = os.path.join("./diagrams", dataset_key)
    else:
        _diagrams_dir = diagrams_dir

    if verbose:
        print("Checking diagram cache...", flush=True)

    cached = _load_cached_metadata(
        _diagrams_dir, ds_config["max_dimension"]
    )

    if cached is not None:
        diagrams, labels, splits = cached
        if verbose:
            print(f"  Loaded {len(diagrams)} diagrams + metadata from cache")
            print(f"  Samples: {len(diagrams)}")
            print(f"  Classes: {len(set(labels.tolist()))}")
            for dim in range(ds_config["max_dimension"]):
                counts = [len(d[dim]) for d in diagrams]
                print(f"  H{dim}: {np.mean(counts):.0f} features/sample "
                      f"(range: {np.min(counts)}-{np.max(counts)})")
    else:
        # Full dataset loading required (first run or incomplete cache)
        if verbose:
            print("Loading dataset (no metadata cache found)...")
        dataset = load_flooder_dataset(dataset_key, data_dir)
        if verbose:
            print(f"  Samples: {len(dataset)}")
            labels_all = [int(dataset[i].y) for i in range(len(dataset))]
            print(f"  Classes: {len(set(labels_all))}")

        if verbose:
            print("Computing persistence diagrams via flood complex...")
        diagrams, labels, splits = compute_all_diagrams(
            dataset=dataset,
            dataset_key=dataset_key,
            diagrams_dir=_diagrams_dir,
            n_landmarks=ds_config["n_landmarks"],
            points_per_edge=ds_config["points_per_edge"],
            max_dimension=ds_config["max_dimension"],
            device=device,
            verbose=verbose,
        )

    # Get splits
    available_splits = sorted(splits.keys(), key=lambda x: int(x))
    n_use = min(n_splits, len(available_splits))

    if verbose:
        print(f"  Using {n_use} / {len(available_splits)} pre-defined splits")

    # Run experiments across splits and methods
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
                print(f"  Running {METHODS[method_key]['name']} + "
                      f"{CLASSIFIERS[clf_key]['name']}...")

            split_results = []

            for split_id in available_splits[:n_use]:
                split = splits[split_id]

                # Combine train + val for training
                train_idx = split["trn"] + split.get("val", [])
                test_idx = split["tst"]

                train_diags = [diagrams[i] for i in train_idx]
                train_labs = labels[train_idx]
                test_diags = [diagrams[i] for i in test_idx]
                test_labs = labels[test_idx]

                try:
                    res = run_single_experiment_split(
                        train_diagrams=train_diags,
                        train_labels=train_labs,
                        test_diagrams=test_diags,
                        test_labels=test_labs,
                        method_key=method_key,
                        clf_key=clf_key,
                    )
                    split_results.append(res)
                except Exception as e:
                    print(f"    Split {split_id} ERROR: {e}")

            if split_results:
                # Aggregate across splits
                agg = {
                    "dataset": ds_config["name"],
                    "method": METHODS[method_key]["name"],
                    "classifier": CLASSIFIERS[clf_key]["name"],
                    "n_splits": len(split_results),
                    "n_samples": len(diagrams),
                    "n_classes": len(set(labels.tolist())),
                    "n_features": split_results[0]["n_features"],
                }

                for metric in ["accuracy", "balanced_accuracy", "f1", "mcc"]:
                    vals = [r[metric] for r in split_results]
                    agg[f"{metric}_mean"] = float(np.mean(vals))
                    agg[f"{metric}_std"] = float(np.std(vals))

                agg["time_seconds"] = float(
                    np.sum([r["time_seconds"] for r in split_results])
                )

                results.append(agg)

                if verbose:
                    print(
                        f"    BalAcc: {agg['balanced_accuracy_mean']:.1%} "
                        f"(±{agg['balanced_accuracy_std']:.1%}) | "
                        f"Acc: {agg['accuracy_mean']:.1%} | "
                        f"F1: {agg['f1_mean']:.1%} | "
                        f"MCC: {agg['mcc_mean']:.3f} | "
                        f"Features: {agg['n_features']}"
                    )
            else:
                results.append({
                    "dataset": ds_config["name"],
                    "method": METHODS[method_key]["name"],
                    "classifier": CLASSIFIERS[clf_key]["name"],
                    "error": "All splits failed",
                })

    return pd.DataFrame(results)


def run_full_benchmark(
    datasets,
    data_dir="./data_flooder",
    diagrams_base_dir="./diagrams",
    methods=None,
    classifiers=None,
    n_splits=10,
    output_dir="./results_flooder",
    device="cuda",
    seed=42,
    verbose=True,
):
    """Run benchmark across multiple flooder datasets."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    all_results = []

    for dataset_key in datasets:
        try:
            diagrams_dir = os.path.join(diagrams_base_dir, dataset_key)

            df = run_dataset_benchmark(
                dataset_key=dataset_key,
                data_dir=data_dir,
                diagrams_dir=diagrams_dir,
                methods=methods,
                classifiers=classifiers,
                n_splits=n_splits,
                device=device,
                seed=seed,
                verbose=verbose,
            )
            all_results.append(df)

            # Save intermediate results
            df.to_csv(output_path / f"{dataset_key}_results.csv", index=False)

        except Exception as e:
            print(f"ERROR on {dataset_key}: {e}")
            import traceback
            traceback.print_exc()

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        combined.to_csv(output_path / f"benchmark_results_{timestamp}.csv", index=False)
        combined.to_csv(output_path / "benchmark_results_latest.csv", index=False)
        return combined

    return pd.DataFrame()


def print_summary_table(df):
    """Print formatted summary table with balanced accuracy as primary metric."""
    if df.empty:
        print("No results to display")
        return

    for metric in ["balanced_accuracy", "accuracy", "f1", "mcc"]:
        col = f"{metric}_mean"
        if col not in df.columns:
            continue

        pivot = df.pivot_table(
            index="dataset", columns="method", values=col, aggfunc="first"
        )

        metric_name = metric.upper().replace("_", " ")
        print(f"\n{'=' * 80}")
        print(f"BENCHMARK RESULTS ({metric_name} %)")
        print(f"{'=' * 80}")

        formatted = pivot.map(
            lambda x: f"{x * 100:.1f}" if pd.notna(x) else "-"
        )
        print(formatted.to_string())

        print("-" * 80)
        means = pivot.mean()
        print("Average:", end="  ")
        for method, val in means.items():
            print(f"{method}: {val * 100:.1f}%", end="  ")
        print()


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="STRAND Benchmark on Flood Complex Datasets"
    )
    parser.add_argument(
        "--dataset", type=str, default="corals",
        help="Dataset name or 'all'. Options: " + ", ".join(FLOODER_DATASETS.keys()),
    )
    parser.add_argument(
        "--data-dir", type=str, default="./data_flooder",
        help="Root directory for dataset storage",
    )
    parser.add_argument(
        "--diagrams-dir", type=str, default=None,
        help="Directory for cached diagrams (default: ./diagrams/<dataset>/)",
    )
    parser.add_argument(
        "--diagrams-base-dir", type=str, default="./diagrams",
        help="Base directory for all diagram caches",
    )
    parser.add_argument(
        "--methods", type=str, nargs="+", default=DEFAULT_METHODS,
        help=f"Methods to compare. Available: {list(METHODS.keys())}",
    )
    parser.add_argument(
        "--classifiers", type=str, nargs="+", default=["svm"],
        help="Classifiers to use (svm, rf)",
    )
    parser.add_argument(
        "--output", type=str, default="./results_flooder",
        help="Output directory for results",
    )
    parser.add_argument(
        "--n-splits", type=int, default=10,
        help="Number of train/test splits to use (max 10)",
    )
    parser.add_argument(
        "--device", type=str, default="cuda",
        help="torch device for flood complex computation",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress verbose output",
    )
    parser.add_argument(
        "--diagrams-only", action="store_true",
        help="Only compute and cache diagrams, skip classification",
    )
    parser.add_argument(
        "--all-strand", action="store_true",
        help="Run all STRAND variants + all baselines",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Run all methods on all datasets with both classifiers",
    )

    args = parser.parse_args()

    # Determine datasets
    if args.dataset.lower() == "all" or args.all:
        datasets = list(FLOODER_DATASETS.keys())
    else:
        datasets = [args.dataset]

    # Validate dataset names
    for d in datasets:
        if d not in FLOODER_DATASETS:
            print(f"ERROR: Unknown dataset '{d}'. Available: {list(FLOODER_DATASETS.keys())}")
            sys.exit(1)

    # Determine methods
    if args.all or args.all_strand:
        methods = STRAND_VARIANTS + ["pi", "pi_uniform", "pl", "bc"] + ALL_GUDHI_KEYS
    else:
        methods = args.methods

    # Determine classifiers
    classifiers = ["svm", "rf"] if args.all else args.classifiers

    # Diagrams-only mode
    if args.diagrams_only:
        print("Computing diagrams only (no classification)...")
        for dataset_key in datasets:
            ds_config = FLOODER_DATASETS[dataset_key]
            print(f"\nDataset: {ds_config['name']}")

            dataset = load_flooder_dataset(dataset_key, args.data_dir)
            diag_dir = (
                args.diagrams_dir if args.diagrams_dir
                else os.path.join(args.diagrams_base_dir, dataset_key)
            )
            compute_all_diagrams(
                dataset=dataset,
                dataset_key=dataset_key,
                diagrams_dir=diag_dir,
                n_landmarks=ds_config["n_landmarks"],
                points_per_edge=ds_config["points_per_edge"],
                max_dimension=ds_config["max_dimension"],
                device=args.device,
                verbose=not args.quiet,
            )
        print("\nDone. Diagrams cached for classification runs.")
        return

    # Full benchmark
    results = run_full_benchmark(
        datasets=datasets,
        data_dir=args.data_dir,
        diagrams_base_dir=args.diagrams_base_dir,
        methods=methods,
        classifiers=classifiers,
        n_splits=args.n_splits,
        output_dir=args.output,
        device=args.device,
        seed=args.seed,
        verbose=not args.quiet,
    )

    print_summary_table(results)
    print(f"\nResults saved to {args.output}/")


if __name__ == "__main__":
    main()