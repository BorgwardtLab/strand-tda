"""Table 11: power of STRAND against PD-inference baselines on the 4D torus.

Two groups of n diagrams (n in {5, 10}) of 300-point torus clouds, signal
probability 0.6 in group A against 0.4 in group B, 200 replicates. Per
replicate and homology dimension (H0, H1):

  * STRAND, clustered   -- clustered log-rank p-value (Eq. 7);
  * STRAND, permutation -- diagram-level permutation of the clustered
                           statistic (B = 1,000);
  * R&T                 -- Wasserstein permutation test of Robinson & Turner
                           (2017), B = 1,000 (abide/rt_test.py);
  * MMD-SWK             -- MMD with the sliced Wasserstein kernel, B = 1,000
                           (abide/mmd_test.py).

Seeds: setting_index = 300 + n + int(100 * p_a); the replicate seed is
1000 * setting_index + rep, the cloud seeds that times 10,000 plus the cloud
index (see _common.torus_diagram_groups); the permutation seed is the cloud
base plus the dimension.

Runtime: about 4 s per replicate at n = 5 and 12 s at n = 10 on one core
(the R&T distance matrix and the MMD Gram matrix dominate); the full table
takes about an hour on one core.

Usage:
    python experiments/table11_baselines_power.py --n-per-group 5 --n-jobs 8
    python experiments/table11_baselines_power.py --n-per-group 10 --n-jobs 8
    python experiments/table11_baselines_power.py --aggregate
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as cm  # noqa: E402

N_GRID = [5, 10]
P_A, P_B, N_POINTS = 0.6, 0.4, 300
COLUMNS = [("p_strand_clustered", "STRAND (clustered)"),
           ("p_strand_perm", "STRAND (permutation)"),
           ("p_rt", "R&T"), ("p_mmd_swk", "MMD-SWK")]


def setting_index(n_per_group, p_a):
    return 300 + n_per_group + int(100 * p_a)


def one_rep(rep, n_per_group, n_perms, p_a, p_b):
    warnings.filterwarnings("ignore")
    from abide.inference import _make_kernel
    from abide.mmd_test import mmd_two_sample
    from abide.rt_test import rt_two_sample
    from strand import clustered_logrank, diagram_permutation_test, pool_groups

    base = cm.rep_seed(setting_index(n_per_group, p_a), rep) * 10000
    A, B = cm.torus_diagram_groups(n_per_group, p_a, p_b, N_POINTS, base)
    out = []
    for dim in (0, 1):
        t, z, c = pool_groups(A, B, dim)
        if (z == 1).sum() < 2 or (z == 0).sum() < 2:
            continue
        res = clustered_logrank(t, z, c)
        perm = diagram_permutation_test(t, z, c, n_permutations=n_perms,
                                        seed=base + dim)
        rt = rt_two_sample(A, B, dim=dim, n_permutations=n_perms,
                           seed=base + dim, n_jobs=1)
        kernel = _make_kernel("swk", dim=dim, num_directions=10)
        mmd = mmd_two_sample(A, B, kernel=kernel, kernel_name="swk",
                             n_permutations=n_perms, compute_asymptotic=False,
                             seed=base + dim)
        out.append({"n_per_group": n_per_group, "dim": dim, "rep": rep,
                    "p_strand_clustered": res.pvalue_clustered,
                    "p_strand_perm": perm.pvalue,
                    "p_rt": rt.pvalue_permutation,
                    "p_mmd_swk": mmd.pvalue_permutation})
    return out


def run(n_per_group, args, out):
    rows = cm.parallel(
        lambda r: one_rep(r, n_per_group, args.n_perms, args.p_a, args.p_b),
        range(args.n_reps), args.n_jobs)
    df = pd.DataFrame(rows)
    path = out / ("table11_baselines_power_raw_n%d.csv" % n_per_group)
    df.to_csv(path, index=False)
    print("wrote", path)
    print(summarise(df).to_string(index=False))


def summarise(df):
    rows = []
    for (n, dim), g in df.groupby(["n_per_group", "dim"]):
        row = {"dim": "H%d" % dim, "n": n, "n_reps": len(g)}
        for col, label in COLUMNS:
            rate, ci = cm.rate_with_ci(g[col])
            row[label] = rate
            row[label + " CI"] = ci
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dim", "n"])


def aggregate(out):
    files = sorted(out.glob("table11_baselines_power_raw_n*.csv"))
    if not files:
        raise SystemExit("no raw files in %s" % out)
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out / "table11_baselines_power_raw.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "table11_baselines_power.csv", index=False)
    print(summ.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-group", type=int, choices=N_GRID)
    ap.add_argument("--all", action="store_true", help="run both n in turn")
    ap.add_argument("--n-reps", type=int, default=200)
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--p-a", type=float, default=P_A)
    ap.add_argument("--p-b", type=float, default=P_B)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--aggregate", action="store_true",
                    help="combine the per-n raw files and print Table 11")
    args = ap.parse_args()
    out = cm.out_dir(args.out)
    if args.aggregate:
        aggregate(out)
        return
    if args.all:
        for n in N_GRID:
            run(n, args, out)
    elif args.n_per_group is not None:
        run(args.n_per_group, args, out)
    else:
        raise SystemExit("--n-per-group, --all or --aggregate required")


if __name__ == "__main__":
    main()
