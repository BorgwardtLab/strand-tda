"""Configuration for the abide module.

Centralises paths, QC thresholds, atlas choice, and seeds.

Storage is controlled by environment variables:

- ``ABIDE_DATA_DIR``     raw NIfTIs + phenotype CSV (~60-80 GB);
                         default ``abide/data/``.
- ``ABIDE_DIAGRAMS_DIR`` per-subject diagram pickles (~3 GB);
                         default ``abide/diagrams/<atlas>/``.
- ``STRAND_POOL``        optional large-storage root (e.g. a cluster scratch
                         filesystem). When set, data and diagrams default to
                         ``$STRAND_POOL/abide-data`` and
                         ``$STRAND_POOL/strand-tda/<subdir>``, and paths
                         resolving under ``$HOME`` are refused (typical
                         cluster quota policy).

Atlas selection is registry-driven: ``cfg.atlas_key`` ∈ {schaefer400, cc200,
aal90} indexes ``_ATLAS_REGISTRY`` for n_rois, resolution, and the per-atlas
ROI-survival QC threshold (``max_rois_lost``, calibrated to ~2.5% loss).
``ABIDE_ATLAS`` env var overrides the default at construction time so batch
jobs can switch atlas without editing config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_PKG_DIR = Path(__file__).resolve().parent


def _pool_root() -> Optional[Path]:
    root = os.environ.get("STRAND_POOL")
    return Path(root) if root else None


# Registry of supported parcellations. Schaefer-400 is the locked primary;
# CC200 and AAL90 are added for the parcellation-sensitivity panel
# (Gracia-Tabuenca 2020 eNeuro 7(3) precedent — four-atlas TDA robustness).
#
# max_rois_lost is the per-atlas absolute QC threshold, calibrated so each
# atlas tolerates ~2.5% of ROIs going zero-variance. Schaefer's threshold of
# 10 is unchanged from the locked primary, preserving the 130/110 cohort.
#
# diagrams_subdir is the per-atlas cache directory name used under the
# $STRAND_POOL layout. Schaefer keeps the existing 'abide-diagrams' name
# (no rename — see parcellation_sensitivity_plan.md Q6).
_ATLAS_REGISTRY = {
    "schaefer400": {
        "n_rois": 400,
        "resolution_mm": 2,
        "max_rois_lost": 10,
        "diagrams_subdir": "abide-diagrams",
        "fetch_kind": "schaefer_2018",
        "display_name": "Schaefer-400 (2mm MNI152)",
    },
    "cc200": {
        "n_rois": 200,
        "resolution_mm": 2,
        "max_rois_lost": 5,
        "diagrams_subdir": "abide-diagrams-cc200",
        "fetch_kind": "abide_pcp_cc200_vendored",
        "display_name": "CC200 (Craddock 2012, ABIDE-PCP)",
    },
    "aal90": {
        "n_rois": 90,
        "resolution_mm": 2,
        "max_rois_lost": 2,
        "diagrams_subdir": "abide-diagrams-aal90",
        "fetch_kind": "aal_spm12_cortical",
        "display_name": "AAL90 (SPM12, cerebellum excluded)",
    },
}


def _default_atlas_key() -> str:
    key = os.environ.get("ABIDE_ATLAS", "schaefer400").lower()
    if key not in _ATLAS_REGISTRY:
        raise ValueError(
            f"ABIDE_ATLAS={key!r} not in registry. "
            f"Known: {sorted(_ATLAS_REGISTRY)}"
        )
    return key


def _default_data_dir() -> Path:
    if "ABIDE_DATA_DIR" in os.environ:
        return Path(os.environ["ABIDE_DATA_DIR"])
    pool = _pool_root()
    if pool is not None:
        return pool / "abide-data"
    return _PKG_DIR / "data"


def _default_diagrams_dir() -> Path:
    # Literal env-var override wins. Otherwise derive from the atlas key so
    # cc200 and aal90 land in sibling dirs without extra env wiring.
    if "ABIDE_DIAGRAMS_DIR" in os.environ:
        return Path(os.environ["ABIDE_DIAGRAMS_DIR"])
    atlas_key = _default_atlas_key()
    pool = _pool_root()
    if pool is not None:
        return pool / "strand-tda" / _ATLAS_REGISTRY[atlas_key]["diagrams_subdir"]
    return _PKG_DIR / "diagrams" / atlas_key


def _require_pool_path(path: Path, label: str) -> Path:
    """Resolve `path`; when STRAND_POOL is set, refuse paths under $HOME."""
    resolved = Path(path).expanduser().resolve()
    pool = _pool_root()
    home = os.environ.get("HOME")
    if pool is not None and home and str(resolved).startswith(str(Path(home).resolve()) + "/"):
        raise RuntimeError(
            f"{label} resolved to {resolved} under $HOME while STRAND_POOL "
            f"is set — put large data under {pool}/ instead."
        )
    return resolved


@dataclass
class AbideConfig:
    """Paths and fixed parameters for the ABIDE analysis."""

    # Storage (env-overridable; see module docstring)
    data_dir: Path = field(default_factory=_default_data_dir)
    diagrams_dir: Path = field(default_factory=_default_diagrams_dir)
    results_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "results"
    )
    figures_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "figures"
    )
    tables_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "tables"
    )
    logs_dir: Path = field(
        default_factory=lambda: Path(__file__).resolve().parent / "logs"
    )

    # ABIDE fetch parameters
    pipeline: str = "cpac"
    strategy: str = "filt_noglobal"
    derivatives: tuple = ("func_preproc",)

    # Atlas selection (single source of truth; n_rois etc. derive from registry)
    atlas_key: str = field(default_factory=_default_atlas_key)

    # QC thresholds (standard ABIDE practice)
    max_mean_fd: float = 0.2
    max_frames_fd_gt_0_5_frac: float = 0.5
    min_n_timepoints: int = 100

    # Time-series preprocessing. ABIDE C-PAC filt_noglobal is already band-pass
    # filtered (0.01–0.1 Hz) upstream — do not re-filter here. Leave detrend off
    # for the same reason (the pipeline already did it).
    standardize: str = "zscore_sample"
    detrend: bool = False
    low_pass: Optional[float] = None
    high_pass: Optional[float] = None
    t_r: Optional[float] = None

    # Persistence computation
    homology_dims: tuple = (0, 1)
    vr_max_dim: int = 1
    vr_threshold_quantile: float = 0.90

    # Hypothesis testing
    n_permutations_strand: int = 1000
    n_permutations_mmd: int = 1000
    mmd_asymptotic_draws: int = 10_000
    mmd_kernel_keys: tuple = ("swk", "pssk")
    strand_entries: tuple = ("zero", "birth")
    seed: int = 42

    # SWK config
    swk_num_directions: int = 10

    def __post_init__(self) -> None:
        if self.atlas_key not in _ATLAS_REGISTRY:
            raise ValueError(
                f"atlas_key={self.atlas_key!r} not in registry. "
                f"Known: {sorted(_ATLAS_REGISTRY)}"
            )
        self.data_dir = _require_pool_path(self.data_dir, "data_dir")
        self.diagrams_dir = _require_pool_path(self.diagrams_dir, "diagrams_dir")
        for d in (
            self.data_dir,
            self.diagrams_dir,
            self.results_dir,
            self.figures_dir,
            self.tables_dir,
            self.logs_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    # Atlas-derived properties (read from _ATLAS_REGISTRY at access time).
    @property
    def _atlas_meta(self) -> dict:
        return _ATLAS_REGISTRY[self.atlas_key]

    @property
    def n_rois(self) -> int:
        return self._atlas_meta["n_rois"]

    @property
    def atlas_resolution_mm(self) -> int:
        return self._atlas_meta["resolution_mm"]

    @property
    def max_rois_lost(self) -> int:
        return self._atlas_meta["max_rois_lost"]

    @property
    def atlas_name(self) -> str:
        return self._atlas_meta["display_name"]

    @property
    def atlas_fetch_kind(self) -> str:
        return self._atlas_meta["fetch_kind"]


_CACHED: Optional[AbideConfig] = None


def get_config() -> AbideConfig:
    """Return a process-wide AbideConfig singleton."""
    global _CACHED
    if _CACHED is None:
        _CACHED = AbideConfig()
    return _CACHED
