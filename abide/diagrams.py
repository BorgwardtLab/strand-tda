"""Per-subject persistence-diagram construction.

Pipeline:
    NIfTI → ROI time series → Pearson corr ρ
          → d = sqrt(2 (1 - ρ))          (true metric on unit-variance TS)
          → Vietoris-Rips via ripser, maxdim = 1
          → {0: (n0, 2), 1: (n1, 2)} with finite deaths only
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from .config import AbideConfig, get_config
from .timeseries import compute_correlation, extract_roi_timeseries, mask_bad_rois

log = logging.getLogger(__name__)

_EPS = 1e-10


def corr_to_metric(rho: np.ndarray) -> np.ndarray:
    """Convert Pearson correlation to the sphere metric d = sqrt(2 (1 - ρ))."""
    rho = np.clip(rho, -1.0, 1.0)
    d = np.sqrt(np.clip(2.0 * (1.0 - rho), 0.0, None))
    d = 0.5 * (d + d.T)
    np.fill_diagonal(d, 0.0)
    return d


def vr_persistence(
    dist: np.ndarray,
    max_dim: int = 1,
    thresh: Optional[float] = None,
) -> Dict[int, np.ndarray]:
    """Vietoris–Rips persistence from a distance matrix (ripser backend).

    The single infinite-death H0 bar (from the connected essential class) is
    dropped; callers doing survival analysis work only with finite features.
    Empty dimensions are returned as ``(0, 2)`` float arrays.
    """
    from ripser import ripser

    if dist.ndim != 2 or dist.shape[0] != dist.shape[1]:
        raise ValueError(f"Expected square distance matrix, got {dist.shape}")

    kwargs = dict(distance_matrix=True, maxdim=max_dim)
    if thresh is not None:
        kwargs["thresh"] = float(thresh)

    result = ripser(dist, **kwargs)
    dgms = result["dgms"]

    out: Dict[int, np.ndarray] = {}
    for d in range(max_dim + 1):
        arr = np.asarray(dgms[d], dtype=np.float64) if d < len(dgms) else np.empty((0, 2))
        if arr.size == 0:
            out[d] = np.empty((0, 2), dtype=np.float64)
            continue
        finite = np.isfinite(arr[:, 1])
        out[d] = arr[finite].reshape(-1, 2)
    return out


def compute_subject_diagram(
    subject_id: str,
    nifti_path: str,
    atlas_img,
    cache_dir: Path,
    cfg: Optional[AbideConfig] = None,
    overwrite: bool = False,
) -> Dict[int, np.ndarray]:
    """Extract TS → corr → metric → VR PD; cache to ``{cache_dir}/{sid}.pkl``."""
    cfg = cfg or get_config()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{subject_id}.pkl"

    if cache.exists() and not overwrite:
        with cache.open("rb") as f:
            return pickle.load(f)

    ts = extract_roi_timeseries(
        nifti_path=nifti_path,
        atlas_img=atlas_img,
        standardize=cfg.standardize,
        detrend=cfg.detrend,
        low_pass=cfg.low_pass,
        high_pass=cfg.high_pass,
        t_r=cfg.t_r,
    )
    rho = compute_correlation(ts)
    rho_clean, keep_idx = mask_bad_rois(rho)

    if rho_clean.shape[0] < cfg.n_rois - cfg.max_rois_lost:
        log.warning(
            "subject %s: only %d/%d ROIs survived QC (max_rois_lost=%d) — skipping",
            subject_id,
            rho_clean.shape[0],
            cfg.n_rois,
            cfg.max_rois_lost,
        )
        diagram = {d: np.empty((0, 2)) for d in cfg.homology_dims}
    else:
        dist = corr_to_metric(rho_clean)
        thresh = float(np.quantile(dist[np.triu_indices_from(dist, k=1)],
                                   cfg.vr_threshold_quantile))
        diagram = vr_persistence(dist, max_dim=cfg.vr_max_dim, thresh=thresh)

    with cache.open("wb") as f:
        pickle.dump(diagram, f, protocol=pickle.HIGHEST_PROTOCOL)
    return diagram


def _cli() -> None:
    """Entry point for ``python -m abide.diagrams --subject-idx K``.

    Computes diagrams one subject at a time, so it slots directly into a
    scheduler job array (one task per subject index).
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject-idx", type=int, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    from .data_fetcher import fetch_atlas, load_or_fetch_phenotype

    cfg = get_config()
    log.info("Atlas: %s (n_rois=%d, diagrams_dir=%s)",
             cfg.atlas_name, cfg.n_rois, cfg.diagrams_dir)
    phen = load_or_fetch_phenotype(cfg=cfg)
    if args.subject_idx >= len(phen):
        log.info("subject-idx %d >= cohort size %d — nothing to do",
                 args.subject_idx, len(phen))
        return
    row = phen.iloc[args.subject_idx]
    atlas = fetch_atlas(cfg=cfg)
    diagram = compute_subject_diagram(
        subject_id=str(row["subject_id"]),
        nifti_path=row["func_preproc_path"],
        atlas_img=atlas.maps,
        cache_dir=cfg.diagrams_dir,
        cfg=cfg,
        overwrite=args.overwrite,
    )
    log.info(
        "subject %s: H0=%d pts, H1=%d pts",
        row["subject_id"],
        len(diagram.get(0, [])),
        len(diagram.get(1, [])),
    )


if __name__ == "__main__":
    _cli()
