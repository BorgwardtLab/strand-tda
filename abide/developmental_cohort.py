"""TD-only developmental cohort for the positive-use-case experiment.

Splits ABIDE-I controls (DX_GROUP == 2) on AGE_AT_SCAN:

    child:  age <  13
    adult:  age >= 18

Adolescents [13, 18) are dropped to maximise developmental separation.
Diagrams are read from the per-subject cache written by ``abide.diagrams``.

Anchored by Gracia-Tabuenca et al. 2023, "Development of the Functional
Connectome Topology in Adolescence", eNeuro 10(2) ENEURO.0296-21.2022
(DOI: 10.1523/ENEURO.0296-21.2022), who demonstrated this contrast is
detectable in functional-connectivity topology.
"""

from __future__ import annotations

import logging
import pickle
from pathlib import Path
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
import pandas as pd

from .config import AbideConfig, get_config

log = logging.getLogger(__name__)


_AGE_CHILD_HI = 13.0
_AGE_ADULT_LO = 18.0

_COVARIATES_CONTINUOUS = [
    ("AGE_AT_SCAN", "Age (years)"),
    ("FIQ", "Full-scale IQ"),
    ("func_mean_fd", "Mean FD (mm)"),
    ("func_perc_fd", "% frames FD > 0.5 mm"),
]


def _fmt_mean_sd(x: pd.Series) -> str:
    # ABIDE phenotype uses -9999 as a "missing" sentinel in numeric columns.
    x = pd.to_numeric(x, errors="coerce").dropna()
    x = x[x > -9000]
    if len(x) == 0:
        return "—"
    return f"{x.mean():.2f} ± {x.std():.2f} (n={len(x)})"


def _fmt_sex(x: pd.Series) -> str:
    # ABIDE: SEX == 1 male, 2 female
    x = pd.to_numeric(x, errors="coerce").dropna()
    n_male = int((x == 1).sum())
    n_female = int((x == 2).sum())
    total = n_male + n_female
    if total == 0:
        return "—"
    return f"{n_male}M / {n_female}F ({100 * n_male / total:.0f}% M)"


def label_developmental(phen: pd.DataFrame) -> pd.Series:
    """Return a categorical label vector ('child', 'adult', or NaN) per row.

    NaN means "neither child nor adult" — i.e. ASD subject, adolescent, or
    missing age. Callers filter NaN out before downstream use.
    """
    age = pd.to_numeric(phen["AGE_AT_SCAN"], errors="coerce")
    is_td = phen["DX_GROUP"].astype("Int64") == 2
    out = pd.Series(pd.NA, index=phen.index, dtype="object")
    out[is_td & (age < _AGE_CHILD_HI)] = "child"
    out[is_td & (age >= _AGE_ADULT_LO)] = "adult"
    return out


def load_developmental_diagrams(
    phen: pd.DataFrame,
    cache_dir: Optional[Path] = None,
    cfg: Optional[AbideConfig] = None,
) -> Tuple[List[dict], List[dict], List[str], List[str], pd.DataFrame, pd.DataFrame]:
    """Load cached diagrams for TD-children and TD-adults.

    Returns
    -------
    diagrams_child, diagrams_adult
        Lists of persistence-diagram dicts ({0: array, 1: array}).
    ids_child, ids_adult
        Subject IDs aligned positionally with the diagram lists.
    phen_child, phen_adult
        Phenotype rows aligned to the same order, for downstream filtering
        (sensitivity scenarios use motion / SITE_ID columns from these).
    """
    cfg = cfg or get_config()
    cache_dir = Path(cache_dir) if cache_dir else cfg.diagrams_dir

    label = label_developmental(phen)
    phen_labeled = phen.assign(_dev_label=label)

    diags_child: List[dict] = []
    diags_adult: List[dict] = []
    ids_child: List[str] = []
    ids_adult: List[str] = []
    rows_child: List[int] = []
    rows_adult: List[int] = []

    for idx, row in phen_labeled.iterrows():
        lab = row["_dev_label"]
        if not isinstance(lab, str) or lab not in ("child", "adult"):
            continue
        sid = str(row["subject_id"])
        cache = cache_dir / f"{sid}.pkl"
        if not cache.exists():
            log.warning("No cached diagram for subject %s — skip", sid)
            continue
        with cache.open("rb") as f:
            dgm = pickle.load(f)
        if lab == "child":
            diags_child.append(dgm)
            ids_child.append(sid)
            rows_child.append(idx)
        else:
            diags_adult.append(dgm)
            ids_adult.append(sid)
            rows_adult.append(idx)

    phen_child = phen.loc[rows_child].reset_index(drop=True)
    phen_adult = phen.loc[rows_adult].reset_index(drop=True)
    log.info(
        "Developmental cohort: %d child (<%g yr) vs %d adult (>=%g yr) — adolescents dropped",
        len(diags_child), _AGE_CHILD_HI, len(diags_adult), _AGE_ADULT_LO,
    )
    return diags_child, diags_adult, ids_child, ids_adult, phen_child, phen_adult


def build_developmental_table1(
    phen_child: pd.DataFrame,
    phen_adult: pd.DataFrame,
) -> pd.DataFrame:
    """Demographic and motion summary (mean ± SD, counts) for children and adults."""
    rows = []
    for label, sub in [
        ("child (<13)", phen_child),
        ("adult (>=18)", phen_adult),
        ("All TD (in contrast)", pd.concat([phen_child, phen_adult], ignore_index=True)),
    ]:
        row = {"Group": label, "n": len(sub)}
        row["Sex (M/F)"] = _fmt_sex(sub["SEX"]) if "SEX" in sub else "—"
        for col, pretty in _COVARIATES_CONTINUOUS:
            row[pretty] = _fmt_mean_sd(sub[col]) if col in sub else "—"
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    """CLI: print cohort sizes + Table 1 for sanity."""
    import argparse
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-table", action="store_true",
                        help="Also write Table 1 to tables_dir.")
    args = parser.parse_args()

    from .data_fetcher import load_or_fetch_phenotype

    cfg = get_config()
    phen = load_or_fetch_phenotype(cfg=cfg)
    _, _, ids_c, ids_a, phen_c, phen_a = load_developmental_diagrams(phen, cfg=cfg)
    log.info("child n=%d (sites=%d), adult n=%d (sites=%d)",
             len(ids_c), phen_c["SITE_ID"].nunique(),
             len(ids_a), phen_a["SITE_ID"].nunique())

    if args.write_table:
        t1 = build_developmental_table1(phen_c, phen_a)
        out = cfg.tables_dir / "table1_developmental"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".md").write_text(t1.to_markdown(index=False) + "\n")
        out.with_suffix(".tex").write_text(t1.to_latex(index=False) + "\n")
        out.with_suffix(".csv").write_text(t1.to_csv(index=False))
        log.info("Wrote %s.{md,tex,csv}", out)
        print(t1.to_markdown(index=False))


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# robustness scenarios (Appendix H): leave-one-site-out and low motion
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    keep: Callable[[pd.DataFrame], pd.Series]


def _loso_scenario(site_id: str) -> ScenarioSpec:
    def _f(phen: pd.DataFrame) -> pd.Series:
        return phen["SITE_ID"].astype(str) != site_id
    return ScenarioSpec(f"loso_{site_id}", _f)


def _low_motion_scenario() -> ScenarioSpec:
    def _f(phen: pd.DataFrame) -> pd.Series:
        fd = phen["func_mean_fd"].astype(float)
        pct = phen["func_perc_fd"].astype(float)
        return (fd < 0.1) & (pct < 5.0)
    return ScenarioSpec("low_motion", _f)


def build_scenarios(phen_a: pd.DataFrame, phen_b: pd.DataFrame) -> List[ScenarioSpec]:
    """One leave-one-site-out scenario per site present in either group, then
    the low-motion subset (mean FD < 0.1 mm and < 5% of frames above 0.5 mm)."""
    sites = sorted(set(phen_a["SITE_ID"].astype(str)) | set(phen_b["SITE_ID"].astype(str)))
    out = [_loso_scenario(s) for s in sites]
    out.append(_low_motion_scenario())
    return out


def select_indices(phen: pd.DataFrame, mask: pd.Series) -> np.ndarray:
    """Positional indices (0-based) of the rows where ``mask`` is True."""
    m = mask.fillna(False).astype(bool).to_numpy()
    return np.flatnonzero(m)


def subselect(items: List, idx: np.ndarray) -> List:
    return [items[i] for i in idx]


def filter_aligned(diagrams: List[dict], phen: pd.DataFrame, dims) -> Tuple[List[dict], pd.DataFrame]:
    """Drop diagrams with no finite feature in any of ``dims``, and the
    matching phenotype rows, so the two stay positionally aligned."""
    from .inference import _is_nonempty_diagram
    keep = np.array([_is_nonempty_diagram(d, dims) for d in diagrams], dtype=bool)
    diagrams_kept = [d for d, k in zip(diagrams, keep) if k]
    phen_kept = phen.iloc[keep].reset_index(drop=True)
    return diagrams_kept, phen_kept
