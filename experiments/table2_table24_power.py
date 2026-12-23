"""Table 2 (collection rows) and Table 24: power on the 4D torus against the
number of diagrams per group.

Design (Section 4.1). Two groups of n diagrams, n in {2, 3, 4, 5, 10, 20};
group A clouds have signal probability 0.8, group B clouds 0.2; 300 points per
cloud, Rips diagrams in H0 and H1; 1,000 replicates per n. Per replicate and
homology dimension: the clustered p-value of Eq. (7) and the diagram-level
permutation p-value (exact
enumeration of all C(2n, n) label assignments when that count is at most
20,000, i.e. n <= 5, otherwise B = 1,000 random relabelings).

Seeds: replicate r of setting s (= index of n in N_GRID) uses base seed
1000 * (1000 * s + r) * 10, cloud seeds base + i (A) and base + n + i (B), and
permutation seed base + dim.

Runtime: about 0.3 s (n = 2) to 4 s (n = 20) per replicate on one core, so
4-70 minutes per n with 1,000 replicates on 16 cores.

Usage:
    python experiments/table2_table24_power.py --n-per-group 5 --n-jobs 16
    python experiments/table2_table24_power.py --all --n-jobs 16
    python experiments/table2_table24_power.py --aggregate
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as cm  # noqa: E402
from strand import clustered_logrank, diagram_permutation_test, pool_groups  # noqa: E402

N_GRID = [2, 3, 4, 5, 10, 20]
P_A, P_B, N_POINTS = 0.8, 0.2, 300


def one_rep(job):
    n_per_group, rep, n_perms = job
    setting_index = N_GRID.index(n_per_group) if n_per_group in N_GRID else 100 + n_per_group
    base = cm.rep_seed(setting_index, rep) * 10000
    A, B = cm.torus_diagram_groups(n_per_group, P_A, P_B, N_POINTS, base)
    out = []
    for dim in (0, 1):
        t, z, c = pool_groups(A, B, dim)
        if (z == 1).sum() < 2 or (z == 0).sum() < 2:
            continue
        res = clustered_logrank(t, z, c)
        perm = diagram_permutation_test(t, z, c, n_permutations=n_perms, seed=base + dim)
        out.append({"n_per_group": n_per_group, "dim": dim, "rep": rep,
                    "p_clustered": res.pvalue_clustered,
                    "p_perm": perm.pvalue, "perm_exact": perm.exact,
                    "perm_floor": perm.min_attainable_p,
                    "design_effect": res.design_effect})
    return out


def run(n_values, n_reps, n_perms, out, n_jobs):
    for n in n_values:
        rows = cm.parallel(one_rep, [(n, r, n_perms) for r in range(n_reps)], n_jobs)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"table2_table24_power_raw_n{n}.csv", index=False)
        print(summarise(df).to_string(index=False))


def summarise(df):
    rows = []
    for (n, dim), g in df.groupby(["n_per_group", "dim"]):
        row = {"n_per_group": n, "dim": dim, "n_reps": len(g),
               "perm_exact": bool(g["perm_exact"].all()),
               "perm_floor": float(g["perm_floor"].iloc[0])}
        for col, lab in [("p_clustered", "clustered"), ("p_perm", "perm")]:
            row[f"power_{lab}"], row[f"ci_{lab}"] = cm.rate_with_ci(g[col])
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["n_per_group", "dim"])


def aggregate(out):
    files = sorted(out.glob("table2_table24_power_raw_n*.csv"))
    if not files:
        raise SystemExit(f"no table2_table24_power_raw_n*.csv in {out}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(out / "table2_table24_power_raw.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "table2_table24_power.csv", index=False)

    def cell(r, lab):
        return f"{r[f'power_{lab}']:.3f} {r[f'ci_{lab}']}"

    print("\nTable 2, collection rows (clustered / permutation power, 95% Wilson CI)")
    print("n   dim  clustered              permutation")
    for _, r in summ[summ["n_per_group"].isin([5, 10, 20])].iterrows():
        print(f"{int(r['n_per_group']):<3} H{int(r['dim'])}   {cell(r, 'clustered'):22} {cell(r, 'perm')}")
    print("\nTable 24 (dimension 1): floor, clustered, exact permutation")
    print("n   floor   clustered              exact")
    for _, r in summ[(summ["n_per_group"].isin([2, 3, 5, 10])) & (summ["dim"] == 1)].iterrows():
        print(f"{int(r['n_per_group']):<3} {r['perm_floor']:.3f}   {cell(r, 'clustered'):22} {cell(r, 'perm')}")
    print(f"\nWrote {out / 'table2_table24_power.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-group", type=int, help="one n per invocation")
    ap.add_argument("--all", action="store_true", help="run every n in N_GRID")
    ap.add_argument("--n-reps", type=int, default=1000)
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=None, help="output folder (default experiments/output)")
    ap.add_argument("--aggregate", action="store_true",
                    help="combine the per-n files under --out and print the tables")
    args = ap.parse_args()
    out = cm.out_dir(args.out)
    if args.aggregate:
        aggregate(out)
    elif args.all:
        run(N_GRID, args.n_reps, args.n_perms, out, args.n_jobs)
    elif args.n_per_group is not None:
        run([args.n_per_group], args.n_reps, args.n_perms, out, args.n_jobs)
    else:
        raise SystemExit("give --n-per-group N, --all or --aggregate")


if __name__ == "__main__":
    main()
