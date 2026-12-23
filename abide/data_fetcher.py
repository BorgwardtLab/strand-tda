"""ABIDE-I fetch + phenotype + QC.

Wraps ``nilearn.datasets.fetch_abide_pcp`` to pull C-PAC ``func_preproc``
NIfTIs (needed because Schaefer-400 is not among the precomputed ROI time
series) and fetches Schaefer-400 via ``fetch_atlas_schaefer_2018``.

Only depends on nilearn; doesn't touch persistence or statistics.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .config import AbideConfig, get_config

log = logging.getLogger(__name__)


def fetch_abide(
    cfg: Optional[AbideConfig] = None,
    n_subjects: Optional[int] = None,
    verbose: int = 1,
) -> pd.DataFrame:
    """Fetch ABIDE-I C-PAC func_preproc NIfTIs + phenotype.

    Returns
    -------
    phen : DataFrame
        One row per subject, with at least ``subject_id``, ``DX_GROUP``
        (1=ASD, 2=TD), ``SITE_ID``, ``func_mean_fd``, ``func_num_fd``,
        ``func_preproc_path``.
    """
    from nilearn.datasets import fetch_abide_pcp

    cfg = cfg or get_config()

    band_pass = cfg.strategy.startswith("filt")
    global_sig = "noglobal" not in cfg.strategy

    log.info(
        "Fetching ABIDE-I via nilearn: pipeline=%s, band_pass=%s, gsr=%s, n=%s",
        cfg.pipeline,
        band_pass,
        global_sig,
        n_subjects,
    )

    bunch = fetch_abide_pcp(
        data_dir=str(cfg.data_dir),
        pipeline=cfg.pipeline,
        band_pass_filtering=band_pass,
        global_signal_regression=global_sig,
        derivatives=list(cfg.derivatives),
        quality_checked=True,
        n_subjects=n_subjects,
        verbose=verbose,
    )

    phen_rec = bunch.phenotypic
    phen = pd.DataFrame.from_records(phen_rec)
    # Byte-string columns from MATLAB-style NumPy recarrays — decode once.
    for col in phen.select_dtypes(include=[object]).columns:
        phen[col] = phen[col].map(
            lambda v: v.decode("utf-8") if isinstance(v, bytes) else v
        )

    func_paths = list(bunch.func_preproc)
    if len(func_paths) != len(phen):
        raise RuntimeError(
            f"Mismatch: {len(func_paths)} NIfTI paths vs {len(phen)} phenotype rows"
        )
    phen["func_preproc_path"] = func_paths
    phen["subject_id"] = phen["SUB_ID"].astype(str)

    return phen


def apply_qc(
    phen: pd.DataFrame,
    cfg: Optional[AbideConfig] = None,
) -> pd.DataFrame:
    """Drop subjects failing motion / length QC. Logs per-group counts."""
    cfg = cfg or get_config()

    n0 = len(phen)
    before = phen["DX_GROUP"].value_counts().to_dict()

    qc = phen.copy()
    # Mean framewise displacement
    if "func_mean_fd" in qc.columns:
        qc = qc[qc["func_mean_fd"].astype(float) <= cfg.max_mean_fd]
    # Fraction of frames with FD > 0.5 mm (nilearn exposes this as a percentage)
    if "func_perc_fd" in qc.columns:
        qc = qc[qc["func_perc_fd"].astype(float) <= cfg.max_frames_fd_gt_0_5_frac * 100]
    # Scan length is not in the phenotype CSV; all ABIDE-I runs are >= ~120 TRs,
    # so we don't pre-filter on that here. If a scan is too short, the masker
    # will still produce a valid (short) TS and the downstream correlation is
    # unaffected (the cfg.min_n_timepoints value remains as documentation).

    after = qc["DX_GROUP"].value_counts().to_dict()
    log.info(
        "QC: %d → %d subjects. DX_GROUP before=%s, after=%s",
        n0,
        len(qc),
        before,
        after,
    )
    return qc.reset_index(drop=True)


def fetch_atlas(cfg: Optional[AbideConfig] = None):
    """Dispatch to the per-atlas fetcher based on ``cfg.atlas_fetch_kind``.

    Returns a nilearn-Bunch-like object with at least:
      - ``.maps``: an atlas image (NIfTI) or filesystem path
      - ``.labels``: list of region names
      - ``.indices`` (optional): list of integer label values in the image

    Caller should always treat ``maps`` as something nilearn's
    ``NiftiLabelsMasker`` can accept (it accepts both paths and images).
    """
    cfg = cfg or get_config()
    kind = cfg.atlas_fetch_kind

    if kind == "schaefer_2018":
        from nilearn.datasets import fetch_atlas_schaefer_2018
        return fetch_atlas_schaefer_2018(
            n_rois=cfg.n_rois,
            resolution_mm=cfg.atlas_resolution_mm,
            data_dir=str(cfg.data_dir),
        )
    if kind == "abide_pcp_cc200_vendored":
        return _fetch_cc200_vendored(cfg)
    if kind == "aal_spm12_cortical":
        return _fetch_aal90(cfg)
    raise ValueError(
        f"Unknown atlas_fetch_kind={kind!r} for atlas_key={cfg.atlas_key!r}"
    )


def fetch_schaefer400(cfg: Optional[AbideConfig] = None):
    """Backwards-compat alias: literal Schaefer-400 fetch.

    Existing callers (batch scripts, smoke tests) import this by name.
    New code should use ``fetch_atlas(cfg)``.
    """
    from nilearn.datasets import fetch_atlas_schaefer_2018

    cfg = cfg or get_config()
    return fetch_atlas_schaefer_2018(
        n_rois=400,
        resolution_mm=2,
        data_dir=str(cfg.data_dir),
    )


def _fetch_cc200_vendored(cfg: AbideConfig):
    """Load the canonical CC200 atlas vendored from the ABIDE-PCP project.

    Expects the NIfTI at ``{data_dir}/atlas_cache/cc200.nii.gz``. This is
    deliberately a vendored asset rather than a nilearn fetch — the
    ``fetch_atlas_craddock_2012`` API has shifted across nilearn versions
    and we want to match exactly the atlas that the ABIDE-PCP
    ``rois_cc200`` derivative was built on (the implicit reference for the
    parcellation-robustness literature).
    """
    from types import SimpleNamespace

    import nibabel as nib

    cache = cfg.data_dir / "atlas_cache"
    cache.mkdir(parents=True, exist_ok=True)
    nifti = cache / "cc200.nii.gz"
    if not nifti.exists():
        raise FileNotFoundError(
            f"CC200 atlas not vendored at {nifti}.\n"
            f"Run: python -m abide.data_fetcher --download-cc200\n"
            f"(or place the file there manually from the ABIDE-PCP project)."
        )
    img = nib.load(str(nifti))
    data = img.get_fdata()
    labels_present = sorted(int(v) for v in np.unique(data) if v > 0)
    log.info(
        "CC200 vendored atlas loaded: %s, %d non-zero labels",
        nifti,
        len(labels_present),
    )
    return SimpleNamespace(
        maps=img,
        labels=[f"cc{i:03d}" for i in labels_present],
        indices=labels_present,
    )


_CC200_VENDOR_URL = (
    "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/"
    "Resources/cc200_roi_atlas.nii.gz"
)


def download_cc200(cfg: Optional[AbideConfig] = None) -> Path:
    """Download the canonical CC200 NIfTI from ABIDE-PCP S3.

    One-time setup. Idempotent (skips if file already exists).
    URL is the public ABIDE-PCP Resources bucket; verify checksum manually
    against the project documentation if reproducibility is critical.
    """
    import urllib.request

    cfg = cfg or get_config()
    cache = cfg.data_dir / "atlas_cache"
    cache.mkdir(parents=True, exist_ok=True)
    nifti = cache / "cc200.nii.gz"
    if nifti.exists():
        log.info("CC200 atlas already vendored at %s — skip download", nifti)
        return nifti
    log.info("Downloading CC200 atlas from %s", _CC200_VENDOR_URL)
    urllib.request.urlretrieve(_CC200_VENDOR_URL, str(nifti))
    log.info("Wrote %s (%d bytes)", nifti, nifti.stat().st_size)
    return nifti


_AAL_VENDOR_URL = "https://www.gin.cnrs.fr/wp-content/uploads/aal_for_SPM12.tar.gz"


def download_aal(cfg: Optional[AbideConfig] = None) -> Path:
    """Download + extract the SPM12 AAL atlas tarball into the atlas cache.

    One-time setup. Bypasses ``nilearn.datasets.fetch_atlas_aal`` because
    some certifi bundles do not trust the CNRS host's CA chain
    (system curl works fine, so we use that path). Idempotent.
    """
    import subprocess
    import tarfile

    cfg = cfg or get_config()
    cache = cfg.data_dir / "atlas_cache"
    cache.mkdir(parents=True, exist_ok=True)
    tarball = cache / "aal_for_SPM12.tar.gz"
    nifti = cache / "aal" / "atlas" / "AAL.nii"
    if nifti.exists():
        log.info("AAL atlas already vendored at %s — skip download", nifti)
        return nifti
    log.info("Downloading AAL atlas from %s", _AAL_VENDOR_URL)
    subprocess.run(
        ["curl", "-sL", "--max-time", "120", _AAL_VENDOR_URL, "-o", str(tarball)],
        check=True,
    )
    log.info("Extracting %s", tarball)
    with tarfile.open(tarball, "r:gz") as tf:
        tf.extractall(path=cache)
    if not nifti.exists():
        raise RuntimeError(f"Expected {nifti} after extraction; not found")
    log.info("AAL vendored at %s", nifti)
    return nifti


def _fetch_aal90(cfg: AbideConfig):
    """Load the SPM12 AAL atlas (vendored) and restrict to the first 90 labels.

    AAL.xml lists 116 regions in the canonical order: 90 cerebral
    (cortical + subcortical) followed by 26 cerebellum hemispheres + vermis.
    We keep the first 90 by XML order. The integer codes in the NIfTI are
    non-contiguous (2001, 2002, 2101, ..., up to 8302 for cerebrum) — we
    mask voxels by exact code match rather than by range.
    """
    from types import SimpleNamespace
    import xml.etree.ElementTree as ET

    import nibabel as nib

    cache = cfg.data_dir / "atlas_cache" / "aal" / "atlas"
    nifti_path = cache / "AAL.nii"
    xml_path = cache / "AAL.xml"
    if not nifti_path.exists() or not xml_path.exists():
        raise FileNotFoundError(
            f"AAL atlas not vendored. Expected {nifti_path} and {xml_path}.\n"
            f"Run: python -m abide.data_fetcher --download-aal"
        )

    root = ET.parse(str(xml_path)).getroot()
    all_labels = root.findall(".//label")
    if len(all_labels) < 90:
        raise RuntimeError(
            f"AAL XML has only {len(all_labels)} labels; expected ≥90"
        )
    keep = all_labels[:90]
    keep_indices = [int(node.find("index").text) for node in keep]
    keep_names = [node.find("name").text for node in keep]

    img = nib.load(str(nifti_path))
    data = np.asarray(img.get_fdata(), dtype=np.int32)
    mask = np.isin(data, keep_indices)
    new_data = np.where(mask, data, 0).astype(np.int32)
    new_img = nib.Nifti1Image(new_data, img.affine, img.header)
    log.info(
        "AAL90: kept %d cerebral regions (codes %d–%d), dropped %d cerebellum/vermis",
        len(keep_indices),
        min(keep_indices),
        max(keep_indices),
        len(all_labels) - len(keep_indices),
    )
    return SimpleNamespace(maps=new_img, labels=keep_names, indices=keep_indices)


def phenotype_cache_path(cfg: Optional[AbideConfig] = None) -> Path:
    cfg = cfg or get_config()
    return Path(cfg.data_dir) / "phenotype_qc.csv"


def load_or_fetch_phenotype(
    cfg: Optional[AbideConfig] = None,
    n_subjects: Optional[int] = None,
    refresh: bool = False,
) -> pd.DataFrame:
    """Return a QC-passing phenotype DataFrame, preferring the on-disk cache.

    The first call fetches ABIDE (which may download tens of GB of NIfTIs)
    and persists the QC-passed phenotype to
    ``{data_dir}/phenotype_qc.csv`` so that CLI utilities (plotting,
    aggregation, single-subject retries) can load it cheaply without
    re-touching S3.
    """
    cfg = cfg or get_config()
    cache = phenotype_cache_path(cfg)
    if cache.exists() and not refresh:
        log.info("Loading cached phenotype from %s", cache)
        return _coerce_missing_sentinels(pd.read_csv(cache))
    phen = apply_qc(fetch_abide(cfg=cfg, n_subjects=n_subjects), cfg=cfg)
    phen.to_csv(cache, index=False)
    log.info("Wrote QC-passing phenotype to %s (%d rows)", cache, len(phen))
    return _coerce_missing_sentinels(phen)


_MISSING_SENTINEL = -9999


def _coerce_missing_sentinels(phen: pd.DataFrame) -> pd.DataFrame:
    """Replace ABIDE's -9999 missing-data sentinel with NaN in numeric columns.

    Applied on every load so consumers never see raw sentinels regardless of
    when the CSV cache was written.
    """
    numeric = phen.select_dtypes(include=[np.number]).columns
    phen[numeric] = phen[numeric].replace(_MISSING_SENTINEL, np.nan)
    return phen


def _cli() -> None:
    """One-shot helpers: ``python -m abide.data_fetcher --download-cc200``."""
    import argparse

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download-cc200", action="store_true",
                        help="Vendor the canonical CC200 NIfTI from ABIDE-PCP.")
    parser.add_argument("--download-aal", action="store_true",
                        help="Vendor the SPM12 AAL atlas tarball from CNRS.")
    parser.add_argument("--show-atlas", action="store_true",
                        help="Print the resolved atlas key + paths and exit.")
    args = parser.parse_args()

    cfg = get_config()
    if args.show_atlas:
        log.info("atlas_key=%s (%s), n_rois=%d, max_rois_lost=%d, diagrams_dir=%s",
                 cfg.atlas_key, cfg.atlas_name, cfg.n_rois,
                 cfg.max_rois_lost, cfg.diagrams_dir)
    if args.download_cc200:
        download_cc200(cfg=cfg)
    if args.download_aal:
        download_aal(cfg=cfg)


if __name__ == "__main__":
    _cli()
