"""Table 1 (manifold rows) and Table 9: Type I error of the two-sample test
when both groups are collections of diagrams.

Design (Section 4.1, Appendix E). For each of the six manifold settings of
Appendix D, every replicate draws two groups of 8 point clouds of 200 points
from the same mixture law: each cloud's signal probability p_i is uniform on
[0, 1], so the null hypothesis holds. Rips diagrams (H0, H1) are compared with
the classical log-rank test (variance of Eq. 6), the clustered test (Eq. 7) and
the diagram-level permutation test (B = 1,000); 1,000 replicates per setting.

Seeds: replicate ``rep`` of a setting uses ``base = seed + 100000 * rep``; the
per-cloud signal probabilities come from ``default_rng(base + 777)`` and the
clouds of groups A and B from seeds ``base + i`` and ``base + 8 + i``
(``strand.simulation``, legacy generator); the permutation test of homology
dimension ``dim`` uses seed ``base + dim``.

Outputs under ``--out``: ``type1_error_raw_<manifold>.csv`` (one row per
replicate and dimension) and, with ``--aggregate``, ``table1_type1_error.csv``
(rejection rates with Wilson 95% CIs) and ``table9_agreement.csv`` (decision
concordance and Spearman rho against the permutation p-values).

Runtime: about 2.5 s per replicate on one core (two clustered tests, two
permutation tests with B = 1,000); one manifold at 1,000 replicates takes
about 45 min on one core, or a few minutes with ``--n-jobs 16``.

    python experiments/table1_table9_type1_error.py --manifold torus --n-jobs 16
    python experiments/table1_table9_type1_error.py --all --n-jobs 16
    python experiments/table1_table9_type1_error.py --aggregate
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import out_dir, parallel, rate_with_ci  # noqa: E402

from strand import clustered_logrank, diagram_permutation_test, pool_groups  # noqa: E402
from strand.simulation import DISPLAY_NAMES, MANIFOLDS, rips_diagram, simulate  # noqa: E402

N_DIAGRAMS = 8
N_POINTS = 200
MAXDIM = 1


def one_replicate(job):
    manifold, rep, n_perms, seed = job
    base = seed + rep * 100000
    prob_rng = np.random.default_rng(base + 777)
    group_a, group_b = [], []
    for i in range(N_DIAGRAMS):
        pts_a, _ = simulate(manifold, N_POINTS, float(prob_rng.uniform(0, 1)), base + i)
        pts_b, _ = simulate(manifold, N_POINTS, float(prob_rng.uniform(0, 1)),
                            base + N_DIAGRAMS + i)
        group_a.append(rips_diagram(pts_a, maxdim=MAXDIM))
        group_b.append(rips_diagram(pts_b, maxdim=MAXDIM))
    rows = []
    for dim in range(MAXDIM + 1):
        t, z, c = pool_groups(group_a, group_b, dim)
        if (z == 1).sum() < 2 or (z == 0).sum() < 2:
            continue
        res = clustered_logrank(t, z, c)
        perm = diagram_permutation_test(t, z, c, n_permutations=n_perms, seed=base + dim)
        rows.append({"manifold": manifold, "dim": dim, "rep": rep,
                     "p_classical": res.pvalue_classical,
                     "p_clustered": res.pvalue_clustered,
                     "p_perm": perm.pvalue})
    return rows


def run_manifold(manifold, n_reps, n_perms, seed, n_jobs, out):
    jobs = [(manifold, rep, n_perms, seed) for rep in range(n_reps)]
    df = pd.DataFrame(parallel(one_replicate, jobs, n_jobs))
    path = out / f"type1_error_raw_{manifold}.csv"
    df.to_csv(path, index=False)
    for dim, g in df.groupby("dim"):
        print(f"{manifold} H{dim}: classical {np.mean(g['p_classical'] < .05):.3f}  "
              f"clustered {np.mean(g['p_clustered'] < .05):.3f}  "
              f"permutation {np.mean(g['p_perm'] < .05):.3f}  (n={len(g)})")
    print(f"wrote {path}")


def aggregate(raw):
    """Table 1 and Table 9 rows from the raw per-replicate frame."""
    from scipy.stats import spearmanr

    t1, t9 = [], []
    for manifold in MANIFOLDS:
        for dim, g in raw[raw["manifold"] == manifold].groupby("dim"):
            row = {"manifold": manifold, "setting": DISPLAY_NAMES[manifold],
                   "dim": int(dim), "n_reps": len(g)}
            for col, lab in [("p_classical", "classical"), ("p_clustered", "clustered"),
                             ("p_perm", "permutation")]:
                row[f"alpha_{lab}"], row[f"ci_{lab}"] = rate_with_ci(g[col])
            t1.append(row)
            reject_perm = g["p_perm"] < 0.05
            t9.append({
                "manifold": manifold, "setting": DISPLAY_NAMES[manifold],
                "dim": int(dim), "n_reps": len(g),
                "concordance_clustered": float(((g["p_clustered"] < 0.05) == reject_perm).mean()),
                "spearman_clustered": float(spearmanr(g["p_clustered"], g["p_perm"]).statistic),
                "concordance_classical": float(((g["p_classical"] < 0.05) == reject_perm).mean()),
                "spearman_classical": float(spearmanr(g["p_classical"], g["p_perm"]).statistic),
            })
    return pd.DataFrame(t1), pd.DataFrame(t9)


def print_tables(t1, t9):
    print("\nTable 1: Type I error at alpha = 0.05, Wilson 95% CIs")
    print(f"{'Setting':<24}{'Dim':<5}{'Classical':<24}{'Clustered':<24}{'Permutation':<24}")
    for _, r in t1.iterrows():
        print(f"{r['setting']:<24}H{r['dim']:<4}"
              f"{r['alpha_classical']:.3f} {r['ci_classical']:<18}"
              f"{r['alpha_clustered']:.3f} {r['ci_clustered']:<18}"
              f"{r['alpha_permutation']:.3f} {r['ci_permutation']:<18}")
    print("\nTable 9: agreement with the diagram-level permutation test")
    print(f"{'Setting':<24}{'Dim':<5}{'Conc. (cl.)':<13}{'Spearman (cl.)':<16}"
          f"{'Conc. (classical)':<19}{'Spearman (classical)':<20}")
    for _, r in t9.iterrows():
        print(f"{r['setting']:<24}H{r['dim']:<4}{r['concordance_clustered']:<13.3f}"
              f"{r['spearman_clustered']:<16.3f}{r['concordance_classical']:<19.3f}"
              f"{r['spearman_classical']:<20.3f}")
    cols = ["concordance_clustered", "spearman_clustered",
            "concordance_classical", "spearman_classical"]
    print(f"{'Range (%d conditions)' % len(t9):<29}"
          + "".join(f"{t9[c].min():.3f}-{t9[c].max():.3f}".ljust(w)
                    for c, w in zip(cols, (13, 16, 19, 20))))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifold", choices=MANIFOLDS, help="run one setting")
    ap.add_argument("--all", action="store_true", help="run all six settings")
    ap.add_argument("--aggregate", action="store_true",
                    help="build Tables 1 and 9 from the raw CSVs under --out")
    ap.add_argument("--n-reps", type=int, default=1000)
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="output directory (default experiments/output)")
    args = ap.parse_args()
    out = out_dir(args.out)

    if args.aggregate:
        files = sorted(out.glob("type1_error_raw_*.csv"))
        if not files:
            raise SystemExit(f"no type1_error_raw_*.csv under {out}")
        raw = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        t1, t9 = aggregate(raw)
        t1.to_csv(out / "table1_type1_error.csv", index=False)
        t9.to_csv(out / "table9_agreement.csv", index=False)
        print_tables(t1, t9)
        return
    manifolds = list(MANIFOLDS) if args.all else [args.manifold]
    if manifolds == [None]:
        raise SystemExit("give --manifold, --all or --aggregate")
    for manifold in manifolds:
        run_manifold(manifold, args.n_reps, args.n_perms, args.seed, args.n_jobs, out)


if __name__ == "__main__":
    main()
