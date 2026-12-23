"""Tables 7 and 8 and the parametric row of Table 1: the classical log-rank
test when each group is a single diagram and its features are the sampling
units (Appendix D.1).

Two parts:

``--part parametric`` (Table 8; pooled, the parametric row of Table 1).
    500 replicates per distribution. Each group is 100 i.i.d. lifetimes from
    Exponential(1), Weibull(2) or LogNormal(0, 1), drawn with
    ``default_rng(1000 + 2 rep)`` for group A and ``default_rng(1000 + 2 rep + 1)``
    for group B, compared with the classical two-sample log-rank test.

``--part manifold`` (Table 7).
    One point cloud of 300 points per group, 200 replicates, for each of the
    six manifold settings of Appendix D under two conditions: ``signal``
    (every point on the manifold, p = 1) and ``noise`` (every point noise,
    p = 0). Rips diagrams (H0, H1) are compared per dimension with the
    classical test. Seed schedule: the settings are numbered k = 4, 5, ... in
    the order torus signal, torus noise, klein signal, ...; a signal setting
    uses the base 4000 + 1000 k and a noise setting 5000 + 1000 k; the clouds
    of replicate ``rep`` have seeds base + 2 rep (A) and base + 2 rep + 1 (B)
    (``strand.simulation``, legacy generator). Table 7 reports the noise
    condition of the torus, the Klein bottle and the sphere with cube noise.

Outputs under ``--out``: ``parametric_raw.csv`` / ``single_diagram_raw.csv``
(one row per replicate) and ``table8_parametric.csv`` / ``table7_single_diagram.csv``
(rejection rates with Wilson 95% CIs).

Runtime: the parametric part takes about 1 min; a manifold setting takes about
0.5 s per replicate on one core (two Rips diagrams of 300 points and two tests).

    python experiments/table7_table8_single_diagram.py --part parametric
    python experiments/table7_table8_single_diagram.py --part manifold --n-jobs 8
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import out_dir, parallel, rate_with_ci  # noqa: E402

from strand import STRANDTest, wilson_ci  # noqa: E402
from strand.simulation import DISPLAY_NAMES, MANIFOLDS, rips_diagram, simulate  # noqa: E402

CONDITIONS = ("signal", "noise")
N_POINTS = 300
MAXDIM = 1
TABLE7_ROWS = [("torus", "noise"), ("klein", "noise"), ("sphere_cube", "noise")]
DISTRIBUTIONS = [
    ("Exponential(lambda=1)", lambda n, seed: np.random.default_rng(seed).exponential(1.0, n)),
    ("Weibull(k=2)", lambda n, seed: np.random.default_rng(seed).weibull(2.0, n)),
    ("LogNormal(0, 1)", lambda n, seed: np.random.default_rng(seed).lognormal(0, 1, n)),
]


def classical_test(dim):
    """The classical log-rank test: features as sampling units."""
    return STRANDTest(homology_dim=dim, entry="zero", input_format="ripser", clustered=False)


def seed_bases():
    """Seed base of every (manifold, condition) setting."""
    bases, k = {}, 4
    for manifold in MANIFOLDS:
        bases[(manifold, "signal")] = 4000 + 1000 * k
        k += 1
        bases[(manifold, "noise")] = 5000 + 1000 * k
        k += 1
    return bases


# ---------------------------------------------------------------------------
# parametric lifetimes (Table 8)
# ---------------------------------------------------------------------------

def run_parametric(n_reps, n_features, out):
    raw, summary = [], []
    pooled_k = 0
    for name, sample in DISTRIBUTIONS:
        rejections = 0
        for rep in range(n_reps):
            pa = sample(n_features, 1000 + 2 * rep)
            pb = sample(n_features, 1000 + 2 * rep + 1)
            da = {0: np.column_stack([np.zeros(n_features), pa])}
            db = {0: np.column_stack([np.zeros(n_features), pb])}
            p = float(classical_test(0).two_sample([da], [db]).pvalue)
            raw.append({"distribution": name, "rep": rep, "p_classical": p})
            rejections += p < 0.05
        pooled_k += rejections
        rate, lo, hi = wilson_ci(rejections, n_reps)
        summary.append({"distribution": name, "n_reps": n_reps, "k_reject": rejections,
                        "alpha_hat": rate, "ci": f"[{lo:.3f}, {hi:.3f}]"})
    n_pooled = n_reps * len(DISTRIBUTIONS)
    rate, lo, hi = wilson_ci(pooled_k, n_pooled)
    summary.append({"distribution": "Pooled (Table 1, parametric row)", "n_reps": n_pooled,
                    "k_reject": pooled_k, "alpha_hat": rate, "ci": f"[{lo:.3f}, {hi:.3f}]"})
    pd.DataFrame(raw).to_csv(out / "parametric_raw.csv", index=False)
    df = pd.DataFrame(summary)
    df.to_csv(out / "table8_parametric.csv", index=False)
    print("\nTable 8: Type I error of the classical test, parametric lifetimes")
    print(df.to_string(index=False))


# ---------------------------------------------------------------------------
# single-diagram manifold contrasts (Table 7)
# ---------------------------------------------------------------------------

def one_replicate(job):
    manifold, condition, rep, base = job
    p_signal = 1.0 if condition == "signal" else 0.0
    pts_a, _ = simulate(manifold, N_POINTS, p_signal, base + 2 * rep)
    pts_b, _ = simulate(manifold, N_POINTS, p_signal, base + 2 * rep + 1)
    diag_a, diag_b = rips_diagram(pts_a, MAXDIM), rips_diagram(pts_b, MAXDIM)
    rows = []
    for dim in range(MAXDIM + 1):
        try:
            res = classical_test(dim).two_sample([diag_a], [diag_b])
        except Exception:  # too few finite features for a test
            continue
        rows.append({"manifold": manifold, "condition": condition, "dim": dim,
                     "rep": rep, "p_classical": float(res.pvalue)})
    return rows


def run_manifolds(manifolds, conditions, n_reps, n_jobs, out):
    bases = seed_bases()
    jobs = [(m, cond, rep, bases[(m, cond)])
            for m in manifolds for cond in conditions for rep in range(n_reps)]
    raw = pd.DataFrame(parallel(one_replicate, jobs, n_jobs))
    raw.to_csv(out / "single_diagram_raw.csv", index=False)
    summary = aggregate_manifolds(raw)
    summary.to_csv(out / "table7_single_diagram.csv", index=False)
    print_table7(summary)


def aggregate_manifolds(raw):
    rows = []
    for (m, cond, dim), g in raw.groupby(["manifold", "condition", "dim"], sort=False):
        rate, ci = rate_with_ci(g["p_classical"])
        rows.append({"manifold": m, "setting": DISPLAY_NAMES[m], "condition": cond,
                     "dim": int(dim), "n_reps": len(g),
                     "k_reject": int((g["p_classical"] < 0.05).sum()),
                     "alpha_hat": rate, "ci": ci})
    order = {(m, c): i for i, (m, c) in
             enumerate((m, c) for m in MANIFOLDS for c in CONDITIONS)}
    rows.sort(key=lambda r: (order[(r["manifold"], r["condition"])], r["dim"]))
    return pd.DataFrame(rows)


def print_table7(summary):
    print("\nTable 7: single-diagram contrasts (noise condition), classical test")
    for m, cond in TABLE7_ROWS:
        for _, r in summary[(summary["manifold"] == m) & (summary["condition"] == cond)].iterrows():
            print(f"{r['setting']:<24}H{r['dim']}  {r['alpha_hat']:.3f} {r['ci']}")
    print("\nAll conditions:")
    print(summary.to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", required=True, choices=["parametric", "manifold"])
    ap.add_argument("--n-reps", type=int, default=None,
                    help="replicates (default 500 parametric, 200 manifold)")
    ap.add_argument("--n-features", type=int, default=100,
                    help="features per group in the parametric part")
    ap.add_argument("--manifolds", nargs="+", choices=MANIFOLDS, default=list(MANIFOLDS))
    ap.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=None, help="output directory (default experiments/output)")
    args = ap.parse_args()
    out = out_dir(args.out)
    if args.part == "parametric":
        run_parametric(args.n_reps or 500, args.n_features, out)
    else:
        run_manifolds(args.manifolds, args.conditions, args.n_reps or 200, args.n_jobs, out)


if __name__ == "__main__":
    main()
