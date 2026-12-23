"""Table 2 (point-cloud rows): power of the classical test between two single
diagrams as a function of the number of points per cloud.

Design (Section 4.1). One cloud of N points sampled from the 4D torus (signal
probability 1) against one cloud of N noise points (signal probability 0), for
N in {30, 50, 75, 100, 150, 200, 300, 500}, 100 replicates each; Rips diagrams
in H0 and H1. With one diagram per group the feature is the sampling unit, so
the classical log-rank test is the one reported (the clustered test and the
diagram-level permutation are undefined). The paper prints N = 30, 50, 100 and
150.

Seeds: replicate r at size N uses 42 + 1000 N + 2 r for the signal cloud and
42 + 1000 N + 2 r + 1 for the noise cloud (numpy's global generator, see
strand.simulation).

Runtime: under 0.1 s per replicate for N <= 150, about 2 s at N = 500 on one
core; the whole table takes a few minutes.

Usage:
    python experiments/table2_point_cloud_power.py --n-jobs 4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as cm  # noqa: E402
from strand import STRANDTest  # noqa: E402
from strand.simulation import rips_diagram, torus_4d  # noqa: E402

N_VALUES = [30, 50, 75, 100, 150, 200, 300, 500]
SEED_BASE = 42


def one_rep(job):
    n_points, rep = job
    seed_a = SEED_BASE + n_points * 1000 + rep * 2
    seed_b = seed_a + 1
    d_signal = rips_diagram(torus_4d(n_points, 1.0, seed_a)[0], maxdim=1)
    d_noise = rips_diagram(torus_4d(n_points, 0.0, seed_b)[0], maxdim=1)
    out = []
    for dim in (0, 1):
        try:
            res = STRANDTest(homology_dim=dim, entry="zero", input_format="ripser",
                             clustered=False).two_sample([d_signal], [d_noise])
        except Exception:
            continue
        n_s = int(np.isfinite(d_signal[dim][:, 1]).sum())
        n_n = int(np.isfinite(d_noise[dim][:, 1]).sum())
        out.append({"N": n_points, "dim": dim, "rep": rep,
                    "pvalue": float(res.pvalue), "hazard_ratio": float(res.hazard_ratio),
                    "n_features_signal": n_s, "n_features_noise": n_n})
    return out


def summarise(df):
    rows = []
    for (n, dim), g in df.groupby(["N", "dim"]):
        power, ci = cm.rate_with_ci(g["pvalue"])
        rows.append({"N": n, "dim": dim, "n_reps": len(g), "power": power, "ci": ci,
                     "mean_features": float((g["n_features_signal"] + g["n_features_noise"]).mean())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--N-values", type=int, nargs="+", default=N_VALUES)
    ap.add_argument("--n-reps", type=int, default=100)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=None, help="output folder (default experiments/output)")
    args = ap.parse_args()
    out = cm.out_dir(args.out)
    jobs = [(n, r) for n in args.N_values for r in range(args.n_reps)]
    df = pd.DataFrame(cm.parallel(one_rep, jobs, args.n_jobs))
    df.to_csv(out / "table2_point_cloud_power_raw.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "table2_point_cloud_power.csv", index=False)
    print("Table 2, point-cloud rows (classical test, power at alpha = 0.05)")
    print(summ.to_string(index=False))
    print(f"Wrote {out / 'table2_point_cloud_power.csv'}")


if __name__ == "__main__":
    main()
