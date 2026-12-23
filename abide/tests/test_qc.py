"""Regression tests for apply_qc.

Guards against re-introducing the bug where ``func_num_fd`` (number of
high-motion frames) was confused with number of timepoints, which silently
rejected every subject.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from abide.config import AbideConfig
from abide.data_fetcher import apply_qc


def _synth_phen():
    """Fake phenotype with realistic ABIDE-I column types and values."""
    rng = np.random.default_rng(0)
    n = 20
    return pd.DataFrame({
        "subject_id": [f"000{i:04d}" for i in range(n)],
        "DX_GROUP": np.tile([1, 2], n // 2),
        "SITE_ID": ["PITT"] * n,
        "func_mean_fd": rng.uniform(0.05, 0.35, n),
        "func_num_fd": rng.integers(0, 80, n),          # count of bad frames
        "func_perc_fd": rng.uniform(0.5, 80.0, n),      # percentage, not fraction
    })


def test_qc_keeps_clean_subjects():
    phen = _synth_phen()
    cfg = AbideConfig()
    qc = apply_qc(phen, cfg=cfg)
    assert len(qc) > 0, "apply_qc should keep at least some subjects"
    assert (qc["func_mean_fd"] <= cfg.max_mean_fd).all()
    assert (qc["func_perc_fd"] <= cfg.max_frames_fd_gt_0_5_frac * 100).all()


def test_qc_does_not_use_func_num_fd_as_timepoints():
    """All subjects have func_num_fd in [0, 80], far below any reasonable
    timepoint count. apply_qc must not reject them on that basis."""
    phen = _synth_phen()
    phen["func_mean_fd"] = 0.1           # all pass FD
    phen["func_perc_fd"] = 5.0           # all pass frac-FD
    cfg = AbideConfig()
    qc = apply_qc(phen, cfg=cfg)
    assert len(qc) == len(phen), (
        f"Expected all {len(phen)} subjects to pass QC "
        f"(low motion, func_num_fd in [0,80]); got {len(qc)}"
    )


def test_qc_drops_high_motion():
    phen = _synth_phen()
    phen.loc[0, "func_mean_fd"] = 0.9    # way above threshold
    cfg = AbideConfig()
    qc = apply_qc(phen, cfg=cfg)
    assert phen.loc[0, "subject_id"] not in set(qc["subject_id"])
