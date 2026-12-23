"""Unit tests for abide/diagrams.py."""

from __future__ import annotations

import numpy as np
import pytest

ripser = pytest.importorskip("ripser")

from abide.diagrams import corr_to_metric, vr_persistence


def test_corr_to_metric_identity():
    rho = np.eye(5)
    d = corr_to_metric(rho)
    assert d.shape == (5, 5)
    assert np.allclose(np.diag(d), 0.0)
    assert np.allclose(d, d.T)


def test_corr_to_metric_extremes():
    rho = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert np.allclose(corr_to_metric(rho), 0.0)

    rho = np.array([[1.0, -1.0], [-1.0, 1.0]])
    d = corr_to_metric(rho)
    assert np.isclose(d[0, 1], 2.0)
    assert np.isclose(d[1, 0], 2.0)


def test_corr_to_metric_is_true_metric_on_sample():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal(size=(200, 10))
    rho = np.clip(np.corrcoef(ts, rowvar=False), -1, 1)
    d = corr_to_metric(rho)
    assert np.allclose(np.diag(d), 0.0)
    # Triangle inequality (sampled)
    n = d.shape[0]
    for i, j, k in [(0, 1, 2), (2, 5, 7), (1, 4, 9)]:
        assert d[i, k] <= d[i, j] + d[j, k] + 1e-8


def test_vr_persistence_shape():
    rng = np.random.default_rng(1)
    pts = rng.standard_normal(size=(30, 2))
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    dgm = vr_persistence(d, max_dim=1)
    assert set(dgm.keys()) == {0, 1}
    assert dgm[0].shape[1] == 2
    assert dgm[1].shape[1] == 2
    assert np.isfinite(dgm[0]).all()
    assert np.isfinite(dgm[1]).all()


def test_vr_persistence_circle_has_h1():
    theta = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    pts = np.column_stack([np.cos(theta), np.sin(theta)])
    d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
    dgm = vr_persistence(d, max_dim=1)
    assert dgm[1].shape[0] >= 1, "circle should yield at least one H1 bar"
    persistence = dgm[1][:, 1] - dgm[1][:, 0]
    assert persistence.max() > 0.5


def test_vr_persistence_empty_dim():
    d = np.zeros((3, 3))
    dgm = vr_persistence(d, max_dim=1)
    assert dgm[1].shape == (0, 2)
