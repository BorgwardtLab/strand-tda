"""Appendix H: robustness of the ABIDE developmental contrast across sites and motion.

For each atlas (Schaefer-400, CC200, AAL90) the children-vs-adults contrast of
Section 4.3 is rerun on a panel of scenarios: every leave-one-site-out subset
and the low-motion subset (mean FD < 0.1 mm and fewer than 5% of frames with
FD > 0.5 mm). Per scenario and homology dimension this reports the clustered
log-rank p-value (Eq. 7), the design effect, and the pooled Cox hazard ratio
with its cluster-robust 95% CI. The summary gives, per atlas and dimension,
the number of scenarios with p < 0.05 and with a CI excluding 1, the range of
the hazard ratio, and the AAL90 row with NYU held out.

Needs the ABIDE I phenotype table and the per-subject diagram caches built by
the `abide/` package (`abide/config.py` documents the data locations). Runtime: about a minute per scenario and atlas on one
core; no permutations are involved.

    python experiments/appendix_h_abide_sensitivity.py --atlas aal90
    python experiments/appendix_h_abide_sensitivity.py --aggregate
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import out_dir  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ATLASES = ["schaefer400", "cc200", "aal90"]


def load_cohort(atlas):
    os.environ["ABIDE_ATLAS"] = atlas
    from abide.config import AbideConfig
    from abide.data_fetcher import load_or_fetch_phenotype
    from abide.developmental_cohort import build_scenarios, load_developmental_diagrams
    cfg = AbideConfig()
    phen = load_or_fetch_phenotype(cfg=cfg)
    d_c, d_a, _, _, phen_c, phen_a = load_developmental_diagrams(phen, cfg=cfg)
    return d_c, d_a, phen_c, phen_a, build_scenarios(phen_c, phen_a), cfg


def run_atlas(atlas, out, scenario_names=None):
    from abide.developmental_cohort import select_indices, subselect
    from abide.inference import _filter_empty_diagrams
    from strand import clustered_logrank, cox_hr, pool_groups

    d_c, d_a, phen_c, phen_a, scenarios, cfg = load_cohort(atlas)
    rows = []
    for spec in scenarios:
        if scenario_names and spec.name not in scenario_names:
            continue
        keep_c = select_indices(phen_c, spec.keep(phen_c))
        keep_a = select_indices(phen_a, spec.keep(phen_a))
        d_c_sub = _filter_empty_diagrams(subselect(d_c, keep_c), cfg.homology_dims)
        d_a_sub = _filter_empty_diagrams(subselect(d_a, keep_a), cfg.homology_dims)
        for dim in cfg.homology_dims:
            t, z, c = pool_groups(d_c_sub, d_a_sub, dim)
            res = clustered_logrank(t, z, c)
            hr = cox_hr(t, z, c)
            rows.append({
                "atlas": atlas, "scenario": spec.name, "dim": dim,
                "n_child": len(d_c_sub), "n_adult": len(d_a_sub),
                "p_cl": res.pvalue_clustered, "p_classical": res.pvalue_classical,
                "design_effect": res.design_effect,
                "hr": hr["hr"], "hr_ci_low": hr["hr_robust_ci_low"],
                "hr_ci_high": hr["hr_robust_ci_high"],
                "hr_ci_excludes_1": bool(hr["hr_robust_ci_high"] < 1.0
                                         or hr["hr_robust_ci_low"] > 1.0),
            })
        print(spec.name, "done", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / f"appendix_h_abide_sensitivity_{atlas}.csv", index=False)
    print(df.to_string(index=False))
    return df


def aggregate(df):
    """Per atlas and dimension, over the scenarios that change the cohort."""
    full = df.groupby(["atlas", "dim"])[["n_child", "n_adult"]].max().rename(
        columns={"n_child": "full_child", "n_adult": "full_adult"})
    d = df.join(full, on=["atlas", "dim"])
    d = d[(d["n_child"] < d["full_child"]) | (d["n_adult"] < d["full_adult"])]
    rows = []
    for (atlas, dim), g in d.groupby(["atlas", "dim"]):
        rows.append({"atlas": atlas, "dim": dim, "n_scenarios": len(g),
                     "n_p_cl_lt_05": int((g["p_cl"] < 0.05).sum()),
                     "n_hr_ci_excludes_1": int(g["hr_ci_excludes_1"].sum()),
                     "hr_min": float(g["hr"].min()), "hr_max": float(g["hr"].max())})
    summary = pd.DataFrame(rows)
    nyu = df[(df["atlas"] == "aal90") & (df["scenario"] == "loso_NYU")]
    return summary, nyu


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--atlas", choices=ATLASES)
    ap.add_argument("--scenario", nargs="*", help="run only these scenarios")
    ap.add_argument("--aggregate", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = out_dir(args.out)
    if args.aggregate:
        files = sorted(out.glob("appendix_h_abide_sensitivity_*.csv"))
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(out / "appendix_h_abide_sensitivity_raw.csv", index=False)
        summary, nyu = aggregate(df)
        summary.to_csv(out / "appendix_h_abide_sensitivity.csv", index=False)
        print(summary.to_string(index=False))
        print("\nAAL90 with NYU held out:")
        print(nyu.to_string(index=False))
        return
    if not args.atlas:
        raise SystemExit("--atlas or --aggregate required")
    run_atlas(args.atlas, out, args.scenario)


if __name__ == "__main__":
    main()
