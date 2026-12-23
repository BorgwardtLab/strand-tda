"""STRAND and MMD helpers shared by the developmental analysis and its sensitivity runs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from strand import STRANDTest

from .config import AbideConfig, get_config
from .mmd_test import MMDTestResult, mmd_two_sample

log = logging.getLogger(__name__)


def run_strand(
    diagrams_a: List[dict],
    diagrams_b: List[dict],
    dim: int,
    entry: str = "zero",
    n_permutations: int = 1000,
    seed: int = 42,
):
    """Thin wrapper around STRANDTest.two_sample."""
    tester = STRANDTest(
        homology_dim=dim,
        entry=entry,
        clustered=True,
        n_permutations=n_permutations,
        seed=seed,
    )
    return tester.two_sample(diagrams_a, diagrams_b)


def _make_kernel(kernel_key: str, dim: int, num_directions: int):
    """Factory for a single-dimension GUDHI kernel wrapper."""
    from benchmark.gudhi_baselines import (
        GUDHIPersistenceScaleSpaceKernel,
        GUDHISlicedWassersteinKernel,
    )

    if kernel_key == "swk":
        return GUDHISlicedWassersteinKernel(
            num_directions=num_directions,
            bandwidth=1.0,
            homology_dims=(dim,),
        )
    if kernel_key == "pssk":
        return GUDHIPersistenceScaleSpaceKernel(
            bandwidth=1.0,
            homology_dims=(dim,),
        )
    raise ValueError(f"Unknown kernel key: {kernel_key}")


def run_mmd(
    diagrams_a: List[dict],
    diagrams_b: List[dict],
    dim: int,
    kernel_key: str,
    cfg: Optional[AbideConfig] = None,
    gram_cache_dir: Optional[Path] = None,
    gram_filename_extra: str = "",
) -> MMDTestResult:
    """Run MMD with a specified GUDHI kernel on a single homology dimension.

    Uses an on-disk Gram cache so switching permutation count / asymptotic
    flags doesn't recompute the kernel.

    ``gram_filename_extra`` is inserted into the cache filename when set
    (e.g. ``cc200``) so caches for different parcellations live side by side
    without colliding. Empty string preserves the legacy filename for
    backwards compatibility with existing Schaefer-400 caches.
    """
    cfg = cfg or get_config()
    gram_cache_dir = Path(gram_cache_dir) if gram_cache_dir else cfg.results_dir
    gram_cache_dir.mkdir(parents=True, exist_ok=True)
    if gram_filename_extra:
        gram_path = gram_cache_dir / f"gram_{gram_filename_extra}_{kernel_key}_dim{dim}.npz"
    else:
        gram_path = gram_cache_dir / f"gram_{kernel_key}_dim{dim}.npz"

    precomputed = None
    if gram_path.exists():
        arr = np.load(gram_path)
        if arr["K"].shape == (len(diagrams_a) + len(diagrams_b),) * 2:
            precomputed = arr["K"]
            log.info("Reusing cached Gram from %s", gram_path)

    kernel = _make_kernel(kernel_key, dim, cfg.swk_num_directions)
    result = mmd_two_sample(
        diagrams_a,
        diagrams_b,
        kernel=kernel,
        kernel_name=kernel_key,
        n_permutations=cfg.n_permutations_mmd,
        compute_asymptotic=True,
        n_asymptotic_draws=cfg.mmd_asymptotic_draws,
        seed=cfg.seed,
        precomputed_gram=precomputed,
    )

    if precomputed is None:
        combined = list(diagrams_a) + list(diagrams_b)
        kernel.fit(combined)
        K = np.asarray(kernel.transform(combined), dtype=np.float64)
        np.savez_compressed(gram_path, K=K)
        log.info("Cached Gram to %s", gram_path)

    return result


def _strand_row(result, dim: int, method: str, n_a: int, n_b: int) -> dict:
    return {
        "dim": dim,
        "method": method,
        "pvalue": float(result.pvalue),
        "pvalue_perm": float(result.permutation_pvalue),
        "pvalue_asym": float("nan"),
        "hazard_ratio": float(result.hazard_ratio),
        "hr_ci_low": float(result.hr_ci_low),
        "hr_ci_high": float(result.hr_ci_high),
        "statistic": float(result.statistic),
        "n_a": n_a,
        "n_b": n_b,
    }


def _is_nonempty_diagram(diagram: dict, dims) -> bool:
    """A diagram is usable if *any* requested dim has at least one finite bar."""
    for d in dims:
        pts = diagram.get(d)
        if pts is not None and len(pts) > 0:
            return True
    return False


def _filter_empty_diagrams(diagrams, dims):
    """Drop diagrams with no finite bars in any requested homology dim."""
    return [d for d in diagrams if _is_nonempty_diagram(d, dims)]


def _failed_strand_row(dim: int, method: str, n_a: int, n_b: int, err: str) -> dict:
    return {
        "dim": dim,
        "method": method,
        "pvalue": float("nan"),
        "pvalue_perm": float("nan"),
        "pvalue_asym": float("nan"),
        "hazard_ratio": float("nan"),
        "hr_ci_low": float("nan"),
        "hr_ci_high": float("nan"),
        "statistic": float("nan"),
        "n_a": n_a,
        "n_b": n_b,
        "error": err,
    }
