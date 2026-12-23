"""Helpers shared by the experiment scripts in this folder.

Every script runs from a clone without installing the package (the repository
root is put on ``sys.path``), takes the paper's settings as defaults, writes
its raw per-replicate results and its summary under ``--out`` (default
``experiments/output/``), and prints the summary in the layout of the paper's
table. The CSVs behind the paper's numbers are kept in ``experiments/results/``.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RESULTS = Path(__file__).resolve().parent / "results"
OUTPUT = Path(__file__).resolve().parent / "output"


def rep_seed(setting_index, rep):
    """Seed of replicate ``rep`` of setting ``setting_index``."""
    return 1000 * setting_index + rep


def out_dir(path=None):
    d = Path(path) if path else OUTPUT
    d.mkdir(parents=True, exist_ok=True)
    return d


def parallel(fn, items, n_jobs):
    """Map ``fn`` over ``items`` (one list of dicts per item) and flatten."""
    items = list(items)
    if n_jobs != 1:
        from joblib import Parallel, delayed
        nested = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(fn)(i) for i in items)
    else:
        nested = [fn(i) for i in items]
    return [r for sub in nested for r in sub]


def torus_diagram_groups(n_per_group, p_a, p_b, n_points, base_seed):
    """Two groups of Rips diagrams (H0, H1) of 4D torus clouds: group A with
    signal probability ``p_a``, group B with ``p_b``; cloud seeds
    ``base_seed + i`` (A) and ``base_seed + n_per_group + i`` (B), drawn with
    ``numpy.random.default_rng`` (see ``strand.simulation``)."""
    from strand.simulation import rips_diagram, torus_4d
    A = [rips_diagram(torus_4d(n_points, p_a, base_seed + i, rng="generator")[0])
         for i in range(n_per_group)]
    B = [rips_diagram(torus_4d(n_points, p_b, base_seed + n_per_group + i, rng="generator")[0])
         for i in range(n_per_group)]
    return A, B


def rate_with_ci(pvalues, alpha=0.05):
    """Rejection rate at ``alpha`` with its Wilson 95% interval, as
    ``(rate, '[lo, hi]')``."""
    import numpy as np
    from strand import wilson_ci
    p = np.asarray(pvalues, dtype=float)
    rate, lo, hi = wilson_ci(int((p < alpha).sum()), len(p))
    return rate, "[%.3f, %.3f]" % (lo, hi)
