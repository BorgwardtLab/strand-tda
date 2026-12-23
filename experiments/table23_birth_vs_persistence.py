"""Table 23: what the persistence test and the birth test detect.

Diagrams are built directly: each of the 15 diagrams per group has 50
features with lifetimes Exp(scale) and births U(lo, hi). Three scenarios, as
(scale, lo, hi) for group A and group B:

  identical                          (1.0, 0, 1)   vs (1.0, 0, 1)
  same lifetimes, different births   (1.0, 0, 0.5) vs (1.0, 1, 2)
  different lifetimes, same births   (1.0, 0, 1)   vs (1.6, 0, 1)

Per replicate, one diagram-level permutation null (B = 1,000) is shared by
the log-rank statistic on persistence, the same statistic on births, and
their sum (STRAND-F, combined). Rejection rates at 0.05 over 500 replicates:
persistence, birth, STRAND-F with Bonferroni over the two channels, and
STRAND-F combined.

Seeds: scenario index s in {0, 1, 2}; seed = 42 + 1009 s; replicate r draws
its diagrams from default_rng(seed + r) and its permutations from seed + r.

Runtime: about 1 s per replicate on one core (25 min for the table).

Usage:
    python experiments/table23_birth_vs_persistence.py --n-jobs 8
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _common as cm  # noqa: E402

from strand.testing import _logrank_stat_from_tables, _precompute_logrank_tables  # noqa: E402

# scenario -> (group A, group B), each (persistence scale, birth low, birth high)
SCENARIOS = {
    "identical": ((1.0, 0.0, 1.0), (1.0, 0.0, 1.0)),
    "same_lifetimes_different_births": ((1.0, 0.0, 0.5), (1.0, 1.0, 2.0)),
    "different_lifetimes_same_births": ((1.0, 0.0, 1.0), (1.6, 0.0, 1.0)),
}
DISPLAY = {"identical": "Identical diagrams",
           "same_lifetimes_different_births": "Same lifetimes, different births",
           "different_lifetimes_same_births": "Different lifetimes, same births"}


def generate_group(n_diag, k, pers_scale, birth_lo, birth_hi, rng):
    """(persistences, births, diagram ids) for one group of diagrams."""
    pers, birth, cids = [], [], []
    for i in range(n_diag):
        pers.append(rng.exponential(pers_scale, k))
        birth.append(rng.uniform(birth_lo, birth_hi, k))
        cids.append(np.full(k, i))
    return (np.concatenate(pers), np.concatenate(birth),
            np.concatenate(cids).astype(int))


def _combine(dur_a, cids_a, dur_b, cids_b):
    """Pooled values with compact diagram ids, group A's diagrams first."""
    max_a = int(cids_a.max()) + 1 if len(cids_a) else 0
    gcids = np.concatenate([cids_a, cids_b + max_a]).astype(np.int64)
    dur = np.concatenate([dur_a, dur_b]).astype(np.float64)
    uniq, feat_diag = np.unique(gcids, return_inverse=True)
    return dur, feat_diag.astype(np.int64), len(uniq), len(np.unique(cids_a))


def two_channel_permutation_test(life_a, birth_a, cids_a, life_b, birth_b, cids_b,
                                 n_perms=1000, seed=42):
    """Diagram-level permutation for the persistence and the birth channel at
    once: one relabelling of whole diagrams per permutation is applied to
    both channels, so the null of the summed statistic keeps their dependence.

    Returns the permutation p-values of the persistence statistic, of the
    birth statistic and of their sum (STRAND-F, combined).
    """
    dl, feat_diag, n_diag, n_a_diag = _combine(life_a, cids_a, life_b, cids_b)
    dbr, feat_diag_b, _, _ = _combine(birth_a, cids_a, birth_b, cids_b)
    tl = _precompute_logrank_tables(dl, None)
    tb = _precompute_logrank_tables(dbr, None)

    def stat_life(g):
        return _logrank_stat_from_tables(g[feat_diag], *tl)

    def stat_birth(g):
        return _logrank_stat_from_tables(g[feat_diag_b], *tb)

    obs = np.zeros(n_diag, dtype=bool)
    obs[:n_a_diag] = True
    L0, B0 = stat_life(obs), stat_birth(obs)
    T0 = L0 + B0
    tL = 1e-9 * abs(L0) + 1e-12
    tB = 1e-9 * abs(B0) + 1e-12
    tT = 1e-9 * abs(T0) + 1e-12

    rng = np.random.default_rng(seed)
    idx = np.arange(n_diag)
    cL = cB = cT = 0
    for _ in range(n_perms):
        rng.shuffle(idx)
        g = np.zeros(n_diag, dtype=bool)
        g[idx[:n_a_diag]] = True
        L = stat_life(g)
        Bs = stat_birth(g)
        if L >= L0 - tL:
            cL += 1
        if Bs >= B0 - tB:
            cB += 1
        if (L + Bs) >= T0 - tT:
            cT += 1
    return {"p_life": (cL + 1) / (n_perms + 1),
            "p_birth": (cB + 1) / (n_perms + 1),
            "p_combined": (cT + 1) / (n_perms + 1)}


def one_rep(job, n_diag, k, n_perms, seed0):
    scenario, rep = job
    seed = seed0 + 1009 * list(SCENARIOS).index(scenario)
    (sa, ba_lo, ba_hi), (sb, bb_lo, bb_hi) = SCENARIOS[scenario]
    rng = np.random.default_rng(seed + rep)
    pa, ba, ca = generate_group(n_diag, k, sa, ba_lo, ba_hi, rng)
    pb, bb, cb = generate_group(n_diag, k, sb, bb_lo, bb_hi, rng)
    r = two_channel_permutation_test(pa, ba, ca, pb, bb, cb,
                                     n_perms=n_perms, seed=seed + rep)
    return [{"scenario": scenario, "rep": rep, **r}]


def summarise(df, alpha=0.05):
    rows = []
    for scenario in SCENARIOS:
        g = df[df["scenario"] == scenario]
        if not len(g):
            continue
        rows.append({
            "scenario": DISPLAY[scenario],
            "persistence": float((g["p_life"] < alpha).mean()),
            "birth": float((g["p_birth"] < alpha).mean()),
            "strand_f_bonferroni": float((2 * np.minimum(g["p_life"], g["p_birth"]) < alpha).mean()),
            "strand_f_combined": float((g["p_combined"] < alpha).mean()),
            "n_reps": len(g),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-reps", type=int, default=500)
    ap.add_argument("--n-diag", type=int, default=15, help="diagrams per group")
    ap.add_argument("--k", type=int, default=50, help="features per diagram")
    ap.add_argument("--n-perms", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = cm.out_dir(args.out)

    jobs = [(s, r) for s in SCENARIOS for r in range(args.n_reps)]
    rows = cm.parallel(lambda j: one_rep(j, args.n_diag, args.k, args.n_perms, args.seed),
                       jobs, args.n_jobs)
    df = pd.DataFrame(rows)
    df.to_csv(out / "table23_birth_vs_persistence_raw.csv", index=False)
    summ = summarise(df)
    summ.to_csv(out / "table23_birth_vs_persistence.csv", index=False)
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
