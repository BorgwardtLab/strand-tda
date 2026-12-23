"""Synthetic point clouds of the paper (Appendix D) and their Rips diagrams.

Each generator returns ``(points, labels)`` for ``n`` points, of which each is
a signal point with probability ``p_signal`` and a noise point otherwise;
``labels`` is 1 for signal and 0 for noise.

- ``torus_4d``: signal on the flat torus (cos a, sin a, cos b, sin b); noise
  with radii uniform in (0, 2).
- ``klein_bottle_4d``: signal on the Klein bottle with r = 3, C = 2; noise with
  r in [2, 4] and C in [1, 3].
- ``sphere_3d``: signal on the unit sphere; noise in the cube [-1, 1]^3, on the
  plane [-3, 3]^2 x {0}, on the x-axis in [-50, 50], or on the x-axis with a
  Laplace(4, 0.5) coordinate clipped to [-50, 50].

Random numbers
--------------
``rng='legacy'`` (default) seeds numpy's global generator (``np.random.seed``)
and draws from it; this is how the point clouds of Tables 1, 7 and 9, and of
the point-cloud rows of Table 2, were generated. ``rng='generator'`` draws the
same quantities, in the same order, from ``np.random.default_rng(seed)``; this
is how the torus collections of Tables 2 (collection rows), 10, 11 and 24 and
Figure 6 were generated. The two settings give different point clouds for the
same seed.
"""
import numpy as np

MANIFOLDS = ("torus", "klein", "sphere_cube", "sphere_plane", "sphere_line",
             "sphere_laplace")
DISPLAY_NAMES = {"torus": "Torus (4D)", "klein": "Klein bottle (4D)",
                 "sphere_cube": "Sphere, cube noise",
                 "sphere_plane": "Sphere, plane noise",
                 "sphere_line": "Sphere, line noise",
                 "sphere_laplace": "Sphere, Laplace noise"}


class _LegacyRNG:
    """numpy's global generator, with the Generator method names used below."""

    def __init__(self, seed):
        np.random.seed(seed)

    def random(self, size=None):
        return np.random.rand(*size) if isinstance(size, tuple) else np.random.rand(size)

    def standard_normal(self, size):
        return np.random.randn(*size)

    def uniform(self, lo, hi, size):
        return np.random.uniform(lo, hi, size)

    def laplace(self, loc, scale, size):
        return np.random.laplace(loc, scale, size)


def _rng(seed, rng):
    if rng == "legacy":
        return _LegacyRNG(seed)
    if rng == "generator":
        return np.random.default_rng(seed)
    raise ValueError("rng must be 'legacy' or 'generator', got %r" % (rng,))


def torus_4d(n, p_signal, seed, rng="legacy"):
    """Mixture of torus signal and radial noise in R^4."""
    r = _rng(seed, rng)
    points = np.zeros((n, 4))
    signal = r.random(n) <= p_signal
    n_signal, n_noise = int(signal.sum()), int(n - signal.sum())
    if n_signal > 0:
        a = 2 * np.pi * r.random((n_signal, 2))
        points[signal, 0] = np.cos(a[:, 0])
        points[signal, 1] = np.sin(a[:, 0])
        points[signal, 2] = np.cos(a[:, 1])
        points[signal, 3] = np.sin(a[:, 1])
    if n_noise > 0:
        m = ~signal
        a = 2 * np.pi * r.random((n_noise, 2))
        radii = 2 * r.random((n_noise, 2))
        points[m, 0] = radii[:, 0] * np.cos(a[:, 0])
        points[m, 1] = radii[:, 0] * np.sin(a[:, 0])
        points[m, 2] = radii[:, 1] * np.cos(a[:, 1])
        points[m, 3] = radii[:, 1] * np.sin(a[:, 1])
    return points, signal.astype(float)


def klein_bottle_4d(n, p_signal, seed, rng="legacy"):
    """Mixture of Klein-bottle signal and perturbed-parameter noise in R^4."""
    r = _rng(seed, rng)
    points = np.zeros((n, 4))
    signal = r.random(n) <= p_signal
    n_signal, n_noise = int(signal.sum()), int(n - signal.sum())
    if n_signal > 0:
        a = 2 * np.pi * r.random((n_signal, 2))
        rr, c = 3, 2
        points[signal, 0] = np.cos(a[:, 0]) * (rr * np.cos(a[:, 1]) + c)
        points[signal, 1] = np.sin(a[:, 0]) * (rr * np.cos(a[:, 1]) + c)
        points[signal, 2] = np.cos(a[:, 0] / 2) * rr * np.sin(a[:, 1])
        points[signal, 3] = np.sin(a[:, 0] / 2) * np.sin(a[:, 1])
    if n_noise > 0:
        m = ~signal
        a = 2 * np.pi * r.random((n_noise, 2))
        rr = r.uniform(2, 4, n_noise)
        c = r.uniform(1, 3, n_noise)
        points[m, 0] = np.cos(a[:, 0]) * (rr * np.cos(a[:, 1]) + c)
        points[m, 1] = np.sin(a[:, 0]) * (rr * np.cos(a[:, 1]) + c)
        points[m, 2] = np.cos(a[:, 0] / 2) * rr * np.sin(a[:, 1])
        points[m, 3] = np.sin(a[:, 0] / 2) * np.sin(a[:, 1])
    return points, signal.astype(float)


def sphere_3d(n, p_signal, seed, noise="cube", rng="legacy",
              alpha=50.0, mu=4.0, sigma=0.5):
    """Mixture of unit-sphere signal and one of four noise geometries in R^3."""
    r = _rng(seed, rng)
    points = np.zeros((n, 3))
    signal = r.random(n) <= p_signal
    n_signal, n_noise = int(signal.sum()), int(n - signal.sum())
    if n_signal > 0:
        s = r.standard_normal((n_signal, 3))
        points[signal] = s / np.linalg.norm(s, axis=1, keepdims=True)
    if n_noise > 0:
        m = ~signal
        if noise == "cube":
            points[m] = 2 * r.random((n_noise, 3)) - 1
        elif noise == "plane":
            pts = np.zeros((n_noise, 3))
            pts[:, :2] = 6 * r.random((n_noise, 2)) - 3
            points[m] = pts
        elif noise == "line":
            pts = np.zeros((n_noise, 3))
            pts[:, 0] = 2 * alpha * r.random(n_noise) - alpha
            points[m] = pts
        elif noise == "laplace":
            pts = np.zeros((n_noise, 3))
            pts[:, 0] = np.clip(r.laplace(mu, sigma, n_noise), -50, 50)
            points[m] = pts
        else:
            raise ValueError("unknown noise type: %r" % (noise,))
    return points, signal.astype(float)


def simulate(manifold, n, p_signal, seed, rng="legacy"):
    """Point cloud of one of the six settings of Table 1, by name."""
    if manifold == "torus":
        return torus_4d(n, p_signal, seed, rng)
    if manifold == "klein":
        return klein_bottle_4d(n, p_signal, seed, rng)
    if manifold.startswith("sphere_"):
        return sphere_3d(n, p_signal, seed, noise=manifold[len("sphere_"):], rng=rng)
    raise ValueError("unknown manifold %r; choose from %s" % (manifold, MANIFOLDS))


def rips_diagram(points, maxdim=1):
    """Vietoris-Rips persistence diagram with Ripser, as ``{dim: (n, 2) array}``.
    Infinite deaths are kept; STRAND drops them."""
    from ripser import ripser
    dgms = ripser(points, maxdim=maxdim)["dgms"]
    return {dim: dgms[dim] for dim in range(maxdim + 1)}
