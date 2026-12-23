"""
GUDHI-based baselines for persistence diagram vectorization and kernel methods.

Provides sklearn-compatible wrappers around gudhi.representations that handle
our multi-dimension diagram format: dict {dim: np.array of (birth, death)}.

Vectorization methods produce feature vectors → use with any classifier.
Kernel methods produce Gram matrices → use with SVC(kernel='precomputed').

Usage:
    from gudhi_baselines import (
        GUDHISilhouette, GUDHIEntropy, GUDHITopologicalVector,
        GUDHIComplexPolynomial, GUDHIAtol,
        GUDHISlicedWassersteinKernel, GUDHIPersistenceScaleSpaceKernel,
        GUDHIPersistenceWeightedGaussianKernel, GUDHIPersistenceFisherKernel,
        GUDHI_VECTOR_METHODS, GUDHI_KERNEL_METHODS,
    )
"""

import os
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans

# Suppress TensorFlow warnings (only relevant for PersLay methods)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


# ============================================================================
# Helpers
# ============================================================================

def _extract_per_dim(diagrams, homology_dims):
    """
    Convert list of {dim: (n,2) array} dicts to per-dimension lists of (n,2) arrays.

    Empty diagrams get a single point on the diagonal (birth=death=0),
    which is the standard TDA convention — a zero-persistence point
    that contributes nothing to any vectorization or kernel.

    Returns
    -------
    per_dim : dict of {dim: list of (n,2) arrays}
        Ready for GUDHI representations input.
    """
    per_dim = {d: [] for d in homology_dims}
    for diag in diagrams:
        for d in homology_dims:
            pts = None
            if d in diag and len(diag[d]) > 0:
                raw = diag[d]
                if raw.ndim == 2 and raw.shape[1] == 2:
                    finite = raw[np.isfinite(raw[:, 1])]
                    if len(finite) > 0:
                        pts = finite.astype(np.float64)
            # Fallback: dummy diagonal point for empty diagrams
            if pts is None:
                pts = np.array([[0.0, 0.0]], dtype=np.float64)
            per_dim[d].append(pts)
    return per_dim


# ============================================================================
# Base classes for multi-dimension handling
# ============================================================================

class _MultiDimVectorizer(BaseEstimator, TransformerMixin):
    """
    Base class for GUDHI vectorization methods applied per homology dimension.
    Subclasses must implement _make_gudhi_instance(self) -> GUDHI transformer.
    """

    def __init__(self, homology_dims=(0, 1)):
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        raise NotImplementedError

    def fit(self, X, y=None):
        per_dim = _extract_per_dim(X, self.homology_dims)
        self.transformers_ = {}
        for d in self.homology_dims:
            t = self._make_gudhi_instance()
            t.fit(per_dim[d])
            self.transformers_[d] = t
        return self

    def transform(self, X):
        per_dim = _extract_per_dim(X, self.homology_dims)
        parts = []
        for d in self.homology_dims:
            result = self.transformers_[d].transform(per_dim[d])
            if np.iscomplexobj(result):
                result = np.column_stack([result.real, result.imag])
            parts.append(result)
        return np.hstack(parts)


class _MultiDimKernel(BaseEstimator, TransformerMixin):
    """
    Base class for GUDHI kernel methods applied per homology dimension.
    Kernel matrices are summed across dimensions.
    Subclasses must implement _make_gudhi_instance(self) -> GUDHI kernel.
    """

    def __init__(self, homology_dims=(0, 1)):
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        raise NotImplementedError

    def fit(self, X, y=None):
        per_dim = _extract_per_dim(X, self.homology_dims)
        self.kernels_ = {}
        for d in self.homology_dims:
            k = self._make_gudhi_instance()
            k.fit(per_dim[d])
            self.kernels_[d] = k
        return self

    def transform(self, X):
        per_dim = _extract_per_dim(X, self.homology_dims)
        K = None
        for d in self.homology_dims:
            Kd = self.kernels_[d].transform(per_dim[d])
            K = Kd if K is None else K + Kd
        # Normalize by number of dimensions to keep scale reasonable
        K /= len(self.homology_dims)
        return K


# ============================================================================
# Vectorization Methods
# ============================================================================

class GUDHISilhouette(_MultiDimVectorizer):
    """
    Persistence Silhouette (Chazal et al., 2014).
    Weighted variant of persistence landscapes.
    """

    def __init__(self, resolution=100, homology_dims=(0, 1)):
        self.resolution = resolution
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import Silhouette
        return Silhouette(resolution=self.resolution)


class GUDHIEntropy(_MultiDimVectorizer):
    """
    Persistence Entropy (Atienza et al., 2019).
    In "vector" mode produces an entropy summary function;
    in "scalar" mode produces a single entropy value per dimension.
    """

    def __init__(self, mode="vector", resolution=100, normalized=True,
                 homology_dims=(0, 1)):
        self.mode = mode
        self.resolution = resolution
        self.normalized = normalized
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import Entropy
        return Entropy(mode=self.mode, resolution=self.resolution,
                       normalized=self.normalized)

    def transform(self, X):
        # Entropy returns NaN for diagrams with zero total persistence
        # (e.g. only diagonal points). Replace NaN with 0.
        result = super().transform(X)
        np.nan_to_num(result, copy=False, nan=0.0)
        return result


class GUDHITopologicalVector(_MultiDimVectorizer):
    """
    Topological Vector (Bonis et al., 2016).
    Sorted pairwise distances between persistence diagram points.
    Very compact representation.
    """

    def __init__(self, threshold=10, homology_dims=(0, 1)):
        self.threshold = threshold
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import TopologicalVector
        return TopologicalVector(threshold=self.threshold)


class GUDHIComplexPolynomial(_MultiDimVectorizer):
    """
    Complex Polynomial (Di Fabio & Ferri, 2015).
    Maps persistence diagram to polynomial roots, producing complex coefficients.
    Output is split into real and imaginary parts.
    """

    def __init__(self, polynomial_type="R", threshold=10, homology_dims=(0, 1)):
        self.polynomial_type = polynomial_type
        self.threshold = threshold
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import ComplexPolynomial
        return ComplexPolynomial(polynomial_type=self.polynomial_type,
                                threshold=self.threshold)


class GUDHIAtol(_MultiDimVectorizer):
    """
    ATOL: Automatic Topologically-Oriented Learning (Royer et al., 2021).
    Quantization-based vectorization using k-means centers.
    """

    def __init__(self, n_clusters=10, homology_dims=(0, 1)):
        self.n_clusters = n_clusters
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import Atol
        return Atol(quantiser=KMeans(
            n_clusters=self.n_clusters, random_state=42, n_init=10
        ))


# ============================================================================
# Kernel Methods
# ============================================================================

class GUDHISlicedWassersteinKernel(_MultiDimKernel):
    """
    Sliced Wasserstein Kernel (Carrière, Cuturi & Oudot, ICML 2017).
    Provably stable and discriminative. Fast to compute.
    """

    def __init__(self, num_directions=10, bandwidth=1.0, homology_dims=(0, 1)):
        self.num_directions = num_directions
        self.bandwidth = bandwidth
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import SlicedWassersteinKernel
        return SlicedWassersteinKernel(
            num_directions=self.num_directions, bandwidth=self.bandwidth
        )


class GUDHIPersistenceScaleSpaceKernel(_MultiDimKernel):
    """
    Persistence Scale Space Kernel (Reininghaus et al., CVPR 2015).
    Multi-scale kernel based on heat diffusion on persistence diagrams.
    """

    def __init__(self, bandwidth=1.0, homology_dims=(0, 1)):
        self.bandwidth = bandwidth
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import PersistenceScaleSpaceKernel
        return PersistenceScaleSpaceKernel(bandwidth=self.bandwidth)


class GUDHIPersistenceWeightedGaussianKernel(_MultiDimKernel):
    """
    Persistence Weighted Gaussian Kernel (Kusano, Fukumizu & Hiraoka, JMLR 2017).
    WARNING: O(n^2) in diagram size — very slow on large diagrams (>500 points).
    """

    def __init__(self, bandwidth=1.0, weight=lambda x: np.arctan(x[1] - x[0]),
                 kernel_approx=None, homology_dims=(0, 1)):
        self.bandwidth = bandwidth
        self.weight = weight
        self.kernel_approx = kernel_approx
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import PersistenceWeightedGaussianKernel
        return PersistenceWeightedGaussianKernel(
            bandwidth=self.bandwidth,
            weight=self.weight,
            kernel_approx=self.kernel_approx,
        )


class GUDHIPersistenceFisherKernel(_MultiDimKernel):
    """
    Persistence Fisher Kernel (Le & Yamada, NeurIPS 2018).
    Based on Fisher information distance on persistence diagrams.
    """

    def __init__(self, bandwidth_fisher=1.0, bandwidth=1.0,
                 kernel_approx=None, homology_dims=(0, 1)):
        self.bandwidth_fisher = bandwidth_fisher
        self.bandwidth = bandwidth
        self.kernel_approx = kernel_approx
        self.homology_dims = homology_dims

    def _make_gudhi_instance(self):
        from gudhi.representations import PersistenceFisherKernel
        return PersistenceFisherKernel(
            bandwidth_fisher=self.bandwidth_fisher,
            bandwidth=self.bandwidth,
            kernel_approx=self.kernel_approx,
        )


# ============================================================================
# PersLay Vectorizer (TensorFlow-based, learned or fixed parameters)
# ============================================================================

class GUDHIPerslay(BaseEstimator, TransformerMixin):
    """
    PersLay vectorizer (Carrière et al., AISTATS 2020) via GUDHI's TensorFlow layer.

    Uses PersLay with fixed (non-trainable) parameters as a vectorizer,
    producing a fixed-length feature vector per diagram per homology dimension.
    With GaussianPerslayPhi this is equivalent to a differentiable persistence image.

    Requires: pip install tensorflow (or tensorflow-cpu)

    Parameters
    ----------
    grid_size : tuple of (int, int)
        Resolution of the Gaussian grid phi function (default (10, 10)).
    sigma : float
        Bandwidth of the Gaussian phi function (default 0.1).
    weight_power : float
        Power for the persistence-based weight (default 1.0).
        Points are weighted by (death - birth)^weight_power.
    homology_dims : tuple
        Homology dimensions to include.
    """

    def __init__(self, grid_size=(10, 10), sigma=0.1, weight_power=1.0,
                 homology_dims=(0, 1)):
        self.grid_size = grid_size
        self.sigma = sigma
        self.weight_power = weight_power
        self.homology_dims = homology_dims

    def _diagrams_to_ragged(self, scaled):
        """Convert list of (n_i, 2) arrays to a RaggedTensor of shape (N, None, 2)."""
        import tensorflow as tf

        processed = []
        row_lengths = []
        for diag in scaled:
            if len(diag) == 0:
                processed.append(np.array([[0.0, 0.0]], dtype=np.float32))
                row_lengths.append(1)
            else:
                processed.append(diag.astype(np.float32))
                row_lengths.append(len(diag))

        flat_values = np.concatenate(processed, axis=0)  # (total_points, 2)
        return tf.RaggedTensor.from_row_lengths(
            tf.constant(flat_values, dtype=tf.float32),
            row_lengths,
        )

    def fit(self, X, y=None):
        import tensorflow as tf
        import gudhi.tensorflow.perslay as prsl
        from gudhi.representations import DiagramScaler
        from sklearn.preprocessing import MinMaxScaler

        per_dim = _extract_per_dim(X, self.homology_dims)
        self.scalers_ = {}
        for d in self.homology_dims:
            scaler = DiagramScaler(use=True, scalers=[([0, 1], MinMaxScaler())])
            scaler.fit(per_dim[d])
            self.scalers_[d] = scaler

        self.perslays_ = {}
        for d in self.homology_dims:
            # Build on CPU — ragged tensor ops not supported by XLA GPU JIT
            with tf.device('/CPU:0'):
                phi = prsl.GaussianPerslayPhi(
                    self.grid_size,
                    ((-0.1, 1.1), (-0.1, 1.1)),
                    self.sigma,
                )
                weight = prsl.PowerPerslayWeight(1.0, self.weight_power)
                perm_op = tf.math.reduce_sum
                rho = tf.identity
                perslay = prsl.Perslay(phi=phi, weight=weight, perm_op=perm_op, rho=rho)
            self.perslays_[d] = perslay

        return self

    def transform(self, X):
        import tensorflow as tf

        per_dim = _extract_per_dim(X, self.homology_dims)
        parts = []

        for d in self.homology_dims:
            scaled = self.scalers_[d].transform(per_dim[d])
            ragged = self._diagrams_to_ragged(scaled)

            # Force CPU — ragged tensor ops not supported by XLA GPU JIT
            with tf.device('/CPU:0'):
                output = self.perslays_[d](ragged)
            flat = tf.reshape(output, (len(scaled), -1)).numpy()
            parts.append(flat)

        return np.hstack(parts)


class GUDHIPerslayLearned(BaseEstimator, TransformerMixin):
    """
    End-to-end learned PersLay (Carrière et al., AISTATS 2020).

    Trains a small neural network with PersLay layers (one per homology dim)
    followed by a dense classification head. After training, the PersLay output
    is used as a fixed-length feature vector — no separate classifier needed.

    This is a "classifier" type method: fit() trains the full model,
    predict() returns class predictions directly.

    Parameters
    ----------
    grid_size : tuple of (int, int)
        Resolution of the Gaussian grid phi function.
    sigma : float
        Bandwidth of the Gaussian phi function.
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate for Adam optimizer.
    homology_dims : tuple
        Homology dimensions to include.
    """

    def __init__(self, grid_size=(10, 10), sigma=0.1, epochs=100, lr=0.01,
                 homology_dims=(0, 1)):
        self.grid_size = grid_size
        self.sigma = sigma
        self.epochs = epochs
        self.lr = lr
        self.homology_dims = homology_dims

    def _diagrams_to_ragged(self, scaled):
        """Convert list of (n_i, 2) arrays to a RaggedTensor of shape (N, None, 2)."""
        import tensorflow as tf

        processed = []
        row_lengths = []
        for diag in scaled:
            if len(diag) == 0:
                processed.append(np.array([[0.0, 0.0]], dtype=np.float32))
                row_lengths.append(1)
            else:
                processed.append(diag.astype(np.float32))
                row_lengths.append(len(diag))

        flat_values = np.concatenate(processed, axis=0)
        return tf.RaggedTensor.from_row_lengths(
            tf.constant(flat_values, dtype=tf.float32),
            row_lengths,
        )

    def fit(self, X, y=None):
        import tensorflow as tf
        import gudhi.tensorflow.perslay as prsl
        from gudhi.representations import DiagramScaler
        from sklearn.preprocessing import MinMaxScaler

        if y is None:
            raise ValueError("PerslayLearned requires labels y for training")

        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        # Map labels to 0..n_classes-1
        label_map = {c: i for i, c in enumerate(self.classes_)}
        y_mapped = np.array([label_map[c] for c in y])

        per_dim = _extract_per_dim(X, self.homology_dims)

        # Fit scalers
        self.scalers_ = {}
        ragged_inputs = {}
        for d in self.homology_dims:
            scaler = DiagramScaler(use=True, scalers=[([0, 1], MinMaxScaler())])
            scaler.fit(per_dim[d])
            self.scalers_[d] = scaler
            scaled = scaler.transform(per_dim[d])
            ragged_inputs[d] = self._diagrams_to_ragged(scaled)

        # Build model on CPU — ragged tensor ops not supported by XLA GPU JIT
        with tf.device('/CPU:0'):
            inputs = {}
            perslay_outputs = []
            self.perslay_layers_ = {}

            for d in self.homology_dims:
                inp = tf.keras.Input(shape=(None, 2), ragged=True, name=f"dim_{d}")
                inputs[d] = inp

                phi = prsl.GaussianPerslayPhi(
                    self.grid_size,
                    ((-0.1, 1.1), (-0.1, 1.1)),
                    self.sigma,
                )
                weight = prsl.PowerPerslayWeight(1.0, 1.0)
                perm_op = tf.math.reduce_sum
                rho = tf.identity
                pl = prsl.Perslay(phi=phi, weight=weight, perm_op=perm_op, rho=rho)
                self.perslay_layers_[d] = pl

                out = pl(inp)
                out = tf.keras.layers.Flatten()(out)
                perslay_outputs.append(out)

            if len(perslay_outputs) > 1:
                merged = tf.keras.layers.Concatenate()(perslay_outputs)
            else:
                merged = perslay_outputs[0]

            # Classification head
            x = tf.keras.layers.Dense(64, activation="relu")(merged)
            x = tf.keras.layers.Dropout(0.3)(x)
            output = tf.keras.layers.Dense(n_classes, activation="softmax")(x)

            self.model_ = tf.keras.Model(
                inputs=[inputs[d] for d in self.homology_dims],
                outputs=output,
            )

            self.model_.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=self.lr),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"],
                jit_compile=False,
                run_eagerly=True,
            )

            # Train
            train_inputs = [ragged_inputs[d] for d in self.homology_dims]
            self.model_.fit(
                train_inputs, y_mapped,
                epochs=self.epochs,
                batch_size=min(32, len(y)),
                verbose=0,
            )

            # Build feature extractor (output of concat layer, before dense head)
            self.feature_model_ = tf.keras.Model(
                inputs=self.model_.inputs,
                outputs=merged,
            )

        return self

    def transform(self, X):
        """Extract learned PersLay features (for use with external classifier)."""
        import tensorflow as tf

        per_dim = _extract_per_dim(X, self.homology_dims)
        ragged_inputs = []
        for d in self.homology_dims:
            scaled = self.scalers_[d].transform(per_dim[d])
            ragged_inputs.append(self._diagrams_to_ragged(scaled))

        with tf.device('/CPU:0'):
            features = self.feature_model_.predict(ragged_inputs, verbose=0)
        return features

    def predict(self, X):
        """Direct classification using the full trained model."""
        import tensorflow as tf

        per_dim = _extract_per_dim(X, self.homology_dims)
        ragged_inputs = []
        for d in self.homology_dims:
            scaled = self.scalers_[d].transform(per_dim[d])
            ragged_inputs.append(self._diagrams_to_ragged(scaled))

        with tf.device('/CPU:0'):
            probs = self.model_.predict(ragged_inputs, verbose=0)
        pred_idx = np.argmax(probs, axis=1)
        return self.classes_[pred_idx]


# ============================================================================
# Method registries for benchmark scripts
# ============================================================================

def get_gudhi_vector_methods(homology_dims):
    """Return dict of GUDHI vectorization methods for given homology dims."""
    dims = tuple(homology_dims)
    return {
        "silhouette": {
            "name": "Silhouette",
            "type": "vector",
            "vectorizer": lambda: GUDHISilhouette(resolution=100, homology_dims=dims),
        },
        "entropy": {
            "name": "Entropy",
            "type": "vector",
            "vectorizer": lambda: GUDHIEntropy(
                mode="vector", resolution=100, homology_dims=dims
            ),
        },
        "topological_vector": {
            "name": "TopVec",
            "type": "vector",
            "vectorizer": lambda: GUDHITopologicalVector(threshold=10, homology_dims=dims),
        },
        "complex_poly": {
            "name": "ComplexPoly",
            "type": "vector",
            "vectorizer": lambda: GUDHIComplexPolynomial(
                polynomial_type="R", threshold=10, homology_dims=dims
            ),
        },
        "atol": {
            "name": "ATOL",
            "type": "vector",
            "vectorizer": lambda: GUDHIAtol(n_clusters=10, homology_dims=dims),
        },
        "perslay": {
            "name": "PersLay",
            "type": "vector",
            "vectorizer": lambda: GUDHIPerslay(
                grid_size=(10, 10), sigma=0.1, weight_power=1.0, homology_dims=dims
            ),
        },
    }


def get_gudhi_kernel_methods(homology_dims):
    """Return dict of GUDHI kernel methods for given homology dims."""
    dims = tuple(homology_dims)
    return {
        "swk": {
            "name": "SWK",
            "type": "kernel",
            "vectorizer": lambda: GUDHISlicedWassersteinKernel(
                num_directions=10, bandwidth=1.0, homology_dims=dims
            ),
        },
        "pssk": {
            "name": "PSSK",
            "type": "kernel",
            "vectorizer": lambda: GUDHIPersistenceScaleSpaceKernel(
                bandwidth=1.0, homology_dims=dims
            ),
        },
        "pwgk": {
            "name": "PWGK",
            "type": "kernel",
            "vectorizer": lambda: GUDHIPersistenceWeightedGaussianKernel(
                bandwidth=1.0, homology_dims=dims
            ),
        },
        "pfk": {
            "name": "PFK",
            "type": "kernel",
            "vectorizer": lambda: GUDHIPersistenceFisherKernel(
                bandwidth_fisher=1.0, bandwidth=1.0, homology_dims=dims
            ),
        },
    }


def get_gudhi_learned_methods(homology_dims):
    """Return dict of GUDHI learned methods for given homology dims."""
    dims = tuple(homology_dims)
    return {
        "perslay_learned": {
            "name": "PersLay (learned)",
            "type": "learned",
            "vectorizer": lambda: GUDHIPerslayLearned(
                grid_size=(10, 10), sigma=0.1, epochs=100, lr=0.01,
                homology_dims=dims,
            ),
        },
    }


# Combined list of all new method keys
GUDHI_VECTOR_KEYS = ["silhouette", "entropy", "topological_vector", "complex_poly", "atol", "perslay"]
GUDHI_KERNEL_KEYS = ["swk", "pssk", "pwgk", "pfk"]
GUDHI_LEARNED_KEYS = ["perslay_learned"]
ALL_GUDHI_KEYS = GUDHI_VECTOR_KEYS + GUDHI_KERNEL_KEYS  # excludes learned (XLA incompatible)