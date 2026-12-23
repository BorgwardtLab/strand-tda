"""NIfTI → Schaefer-400 ROI time series → correlation matrix.

Applies a labels masker; ABIDE's filt_noglobal data is already band-pass
filtered at 0.01–0.1 Hz, so the masker's filter args default to None.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def extract_roi_timeseries(
    nifti_path: str,
    atlas_img,
    standardize: str = "zscore_sample",
    detrend: bool = False,
    low_pass: Optional[float] = None,
    high_pass: Optional[float] = None,
    t_r: Optional[float] = None,
) -> np.ndarray:
    """Apply a NiftiLabelsMasker to a subject's 4D NIfTI.

    Returns
    -------
    ts : ndarray of shape (n_timepoints, n_rois)
    """
    from nilearn.maskers import NiftiLabelsMasker

    masker = NiftiLabelsMasker(
        labels_img=atlas_img,
        standardize=standardize,
        detrend=detrend,
        low_pass=low_pass,
        high_pass=high_pass,
        t_r=t_r,
        verbose=0,
    )
    return masker.fit_transform(nifti_path)


def compute_correlation(ts: np.ndarray) -> np.ndarray:
    """Pearson correlation between ROI time series.

    Zero-variance ROIs produce NaN entries; callers should mask those out.
    Returns an (n_rois, n_rois) array with 1s on the diagonal.
    """
    if ts.ndim != 2:
        raise ValueError(f"Expected (T, n_rois) array, got shape {ts.shape}")
    rho = np.corrcoef(ts, rowvar=False)
    rho = np.clip(rho, -1.0, 1.0)
    np.fill_diagonal(rho, 1.0)
    return rho


def mask_bad_rois(rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Drop ROIs that yielded NaN correlations (zero-variance TS).

    Returns
    -------
    rho_clean : (k, k) array over the surviving ROIs
    keep_idx : indices of surviving ROIs in the original 400-axis
    """
    bad = np.isnan(rho).any(axis=1)
    keep_idx = np.where(~bad)[0]
    rho_clean = rho[np.ix_(keep_idx, keep_idx)]
    return rho_clean, keep_idx
