"""Table 10 and Figure 6: power of the two-sample test as a function of the
hazard ratio on the 4D torus.

Design (Appendix F). Two groups of 10 diagrams, 300 points per cloud, Rips
diagrams in H0 and H1; group A clouds have signal probability 0.5 and group B
clouds p_B on a grid of 13 values, 0.05 to 0.95 (p_B = 0.5 is the null by
construction); 200 replicates per p_B. Per replicate and dimension: the
classical log-rank p-value, the clustered p-value of Eq. (7), the diagram-level
permutation p-value (B = 1,000) and the pooled Cox hazard ratio. The aggregate
reports, per p_B, the mean achieved hazard ratio and the rejection rates with
Wilson 95% CIs; Table 10 shows, per dimension, the grid points whose mean
achieved HR is nearest to 0.5, 0.67, 1, 1.5 and 2; Figure 6 plots the rejection
rate against the achieved HR.

Seeds: replicate r at grid index g uses base seed 10000 * (1000 * (910 + g) + r),
cloud seeds base + i (A) and base + 10 + i (B), permutation seed base + dim.

Runtime: about 4 s per replicate on one core, so about 1 minute per p_B with
200 replicates on 16 cores.

Usage:
    python experiments/table10_figure6_power_vs_hr.py --p-b 0.5 --n-jobs 16
    python experiments/table10_figure6_power_vs_hr.py --all --n-jobs 16
    python experiments/table10_figure6_power_vs_hr.py --aggregate
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as cm  # noqa: E402
from strand import clustered_logrank, cox_hr, diagram_permutation_test, pool_groups  # noqa: E402

P_A = 0.5
P_B_GRID = [0.05, 0.125, 0.2, 0.275, 0.35, 0.425, 0.5,
            0.575, 0.65, 0.725, 0.8, 0.875, 0.95]
HR_TARGETS = [0.5, 0.67, 1.0, 1.5, 2.0]
N_DIAG, N_POINTS = 10, 300


def one_rep(job):
    p_b, rep, n_perms = job
    gidx = P_B_GRID.index(p_b) if p_b in P_B_GRID else 50 + int(1000 * p_b)
    base = cm.rep_seed(910 + gidx, rep) * 10000
    A, B = cm.torus_diagram_groups(N_DIAG, P_A, p_b, N_POINTS, base)
    out = []
    for dim in (0, 1):
        t, z, c = pool_groups(A, B, dim)
        if (z == 1).sum() < 2 or (z == 0).sum() < 2:
            continue
        res = clustered_logrank(t, z, c)
        perm = diagram_permutation_test(t, z, c, n_permutations=n_perms, seed=base + dim)
        try:
            hr = cox_hr(t, z, c)["hr"]
        except Exception:
            hr = np.nan
        out.append({"p_b": p_b, "dim": dim, "rep": rep, "hr": hr,
                    "p_classical": res.pvalue_classical,
                    "p_clustered": res.pvalue_clustered,
                    "p_perm": perm.pvalue})
    return out


def run(p_values, n_reps, n_perms, out, n_jobs):
    for p_b in p_values:
        rows = cm.parallel(one_rep, [(p_b, r, n_perms) for r in range(n_reps)], n_jobs)
        df = pd.DataFrame(rows)
        df.to_csv(out / f"table10_figure6_power_vs_hr_raw_pb{p_b}.csv", index=False)
        for dim, g in df.groupby("dim"):
            print(f"p_b={p_b} H{dim}: mean HR={np.nanmean(g['hr']):.3f} "
                  f"rej classical={np.mean(g['p_classical'] < 0.05):.3f} "
                  f"clustered={np.mean(g['p_clustered'] < 0.05):.3f} "
                  f"perm={np.mean(g['p_perm'] < 0.05):.3f}")


def summarise(df):
    from strand import wilson_ci
    rows = []
    for (p_b, dim), g in df.groupby(["p_b", "dim"]):
        row = {"p_b": p_b, "dim": dim, "n_reps": len(g), "mean_hr": float(np.nanmean(g["hr"]))}
        for col, lab in [("p_classical", "classical"), ("p_clustered", "clustered"),
                         ("p_perm", "perm")]:
            p, lo, hi = wilson_ci(int((g[col] < 0.05).sum()), len(g))
            row[f"rej_{lab}"], row[f"rej_{lab}_lo"], row[f"rej_{lab}_hi"] = p, lo, hi
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["dim", "mean_hr"])


def table10(summ):
    rows = []
    for dim, g in summ.groupby("dim"):
        g = g.reset_index(drop=True)
        for target in HR_TARGETS:
            r = g.iloc[int((g["mean_hr"] - target).abs().idxmin())]
            rows.append({"dim": int(dim), "target_hr": target, "p_b": float(r["p_b"]),
                         "achieved_hr": float(r["mean_hr"]), "n_reps": int(r["n_reps"]),
                         **{k: float(r[k]) for k in r.index if str(k).startswith("rej_")}})
    return pd.DataFrame(rows)


def figure6(summ, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 9, "xtick.labelsize": 9,
                         "ytick.labelsize": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.9), sharey=True)
    series = [("rej_classical", "Classical (pooled)", "#777777", "--", "s"),
              ("rej_clustered", "Clustered (Jung–Jeong)", "#1f77b4", "-", "o"),
              ("rej_perm", "Diagram permutation", "#d62728", ":", "^")]
    for ax, dim in zip(axes, (0, 1)):
        g = summ[summ["dim"] == dim].sort_values("mean_hr")
        for col, lab, color, ls, mk in series:
            ax.fill_between(g["mean_hr"], g[col + "_lo"], g[col + "_hi"],
                            color=color, alpha=0.12, linewidth=0)
            ax.plot(g["mean_hr"], g[col], ls, color=color, marker=mk, markersize=4,
                    linewidth=1.4, label=lab, markerfacecolor="white", markeredgewidth=1.0)
        ax.axhline(0.05, color="black", linewidth=0.7, linestyle=(0, (1, 2)))
        ax.axvline(1.0, color="black", linewidth=0.7, alpha=0.5)
        lo, hi = g["mean_hr"].min(), g["mean_hr"].max()
        pad = 0.05 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlabel("estimated hazard ratio")
        ax.set_title(f"$H_{dim}$", pad=4)
        ax.set_ylim(-0.03, 1.05)
        ax.set_yticks([0, 0.05, 0.25, 0.5, 0.75, 1.0])
        ax.set_yticklabels(["0", ".05", ".25", ".50", ".75", "1"])
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("rejection rate")
    axes[0].annotate(r"$\alpha=0.05$", xy=(axes[0].get_xlim()[1], 0.05), xytext=(-2, 4),
                     textcoords="offset points", ha="right", fontsize=8, color="black")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               borderaxespad=0.1, columnspacing=1.4, handlelength=2.2)
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(out / "figure6_power_vs_hr.pdf")
    fig.savefig(out / "figure6_power_vs_hr.png", dpi=200)
    plt.close(fig)


def aggregate(out, raw_file=None):
    if raw_file is not None:
        df = pd.read_csv(raw_file)
    else:
        files = sorted(out.glob("table10_figure6_power_vs_hr_raw_pb*.csv"))
        if not files:
            raise SystemExit(f"no table10_figure6_power_vs_hr_raw_pb*.csv in {out}")
        df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        df.to_csv(out / "table10_figure6_power_vs_hr_raw.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "table10_figure6_power_vs_hr.csv", index=False)
    t10 = table10(summ)
    t10.to_csv(out / "table10_rows.csv", index=False)
    print("Table 10 (nearest grid point per target HR)")
    print("dim  target  p_B    achieved HR  classical  clustered [95% CI]     permutation [95% CI]")
    for _, r in t10.iterrows():
        print(f"H{int(r['dim'])}   {r['target_hr']:<6g}  {r['p_b']:<6g} {r['achieved_hr']:.3f}        "
              f"{r['rej_classical']:.3f}      "
              f"{r['rej_clustered']:.3f} [{r['rej_clustered_lo']:.3f}, {r['rej_clustered_hi']:.3f}]  "
              f"{r['rej_perm']:.3f} [{r['rej_perm_lo']:.3f}, {r['rej_perm_hi']:.3f}]")
    figure6(summ, out)
    print(f"Wrote {out / 'table10_figure6_power_vs_hr.csv'} and figure6_power_vs_hr.pdf/.png")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p-b", type=float, help="one grid value per invocation")
    ap.add_argument("--all", action="store_true", help="run the whole p_B grid")
    ap.add_argument("--n-reps", type=int, default=200)
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=None, help="output folder (default experiments/output)")
    ap.add_argument("--aggregate", action="store_true",
                    help="combine the per-p_B files under --out, print Table 10, draw Figure 6")
    ap.add_argument("--raw", default=None,
                    help="with --aggregate: a combined raw CSV to summarise instead")
    args = ap.parse_args()
    out = cm.out_dir(args.out)
    if args.aggregate:
        aggregate(out, args.raw)
    elif args.all:
        run(P_B_GRID, args.n_reps, args.n_perms, out, args.n_jobs)
    elif args.p_b is not None:
        run([args.p_b], args.n_reps, args.n_perms, out, args.n_jobs)
    else:
        raise SystemExit("give --p-b P, --all or --aggregate")


if __name__ == "__main__":
    main()
