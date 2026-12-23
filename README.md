# STRAND: From Persistence to Survival for Topological Features

[Paper (NeurIPS 2026)](https://openreview.net/pdf?id=JxamHvfzlr) | [License](LICENSE)

[Install](#installation) · [Tutorial](#tutorial) · [Quick start](#quick-start) · [Reproduce](#reproducing-the-paper) · [Citation](#citation)

**TL;DR** STRAND (Survival Topological Representation ANalysis of Diagrams) reads a
persistence diagram as survival data: every topological feature born at b and
dying at d is a fully observed time-to-event with lifetime p = d − b, and a diagram,
or a collection of diagrams, is summarised by the persistence survival function
S(t) = P(p > t), estimated with Kaplan–Meier. That single object yields a
non-parametric two-sample test for collections of diagrams, interpretable effect
sizes, and a fixed-dimensional vector for downstream machine learning, so the
features that drive prediction are the ones that are tested for significance.

<p align="center">
  <img src="docs/figure1.png" width="90%" alt="STRAND overview: point cloud, persistence diagram, persistence survival functions">
</p>

From a point cloud (1, here a torus), persistent homology produces a persistence
diagram with features in dimensions H0, H1 and H2 (2). Each feature contributes its
lifetime p = d − b as a fully observed survival time, and STRAND estimates the
persistence survival function S(t) separately for each homology dimension (3).

This repository contains the `strand` package (test, effect sizes, vectorisation,
the paper's synthetic point clouds), a tutorial notebook, the classification
benchmark, the ABIDE pipeline, and one script per simulation table of the paper
with the results behind the published numbers.

## Installation

Requires Python 3.9 or later.

```bash
git clone https://github.com/BorgwardtLab/strand-tda.git
cd strand-tda
pip install -e .            # numpy, scipy, scikit-learn, lifelines, pandas, matplotlib
pip install ripser joblib   # to compute diagrams from point clouds and run the experiments
```

## Tutorial

[`notebooks/tutorial.ipynb`](notebooks/tutorial.ipynb) walks through the method on
the paper's synthetic torus and Klein-bottle point clouds in about a minute:
persistence survival functions, the two-sample test and its effect sizes, why the
diagram rather than the feature is the sampling unit, and the vectorisation in a
scikit-learn pipeline.

## Quick start

Diagrams can be given in GUDHI, Ripser, Giotto-TDA or dict format, which is
detected automatically. Pass Ripser output as `dict(enumerate(dgms))`, and remove
Giotto-TDA's padding with `dgm[dgm[:, 1] > dgm[:, 0]]`. Features with an infinite
death are dropped.

```python
import numpy as np
from strand import (STRANDTest, STRANDVectorizer, bootstrap_hr_ci,
                    diagram_permutation_test, pool_groups, weighted_hr)

rng = np.random.default_rng(0)

def make_diagrams(scale, n_diagrams=10, n_features=30):
    births = rng.uniform(0, 0.5, (n_diagrams, n_features))
    deaths = births + rng.exponential(scale, births.shape)
    return [{1: np.column_stack(bars)} for bars in zip(births, deaths)]

group_a, group_b = make_diagrams(0.30), make_diagrams(0.45)

# Two-sample test with the diagram as the sampling unit (clustered log-rank).
result = STRANDTest(homology_dim=1).two_sample(group_a, group_b)
print(result.pvalue, result.hazard_ratio, result.hr_ci_low, result.hr_ci_high)

# Diagram-level inference on the pooled lifetimes: exact permutation test for few
# diagrams, inverse-size-weighted hazard ratio, bootstrap CI over diagrams.
t, z, c = pool_groups(group_a, group_b, dim=1)
print(diagram_permutation_test(t, z, c).pvalue)
print(weighted_hr(t, z, c)["hr_weighted"], bootstrap_hr_ci(t, z, c, weighted=True))

# Vectorisation: survival function on 25 grid points, median, its 95% CI, count.
X = STRANDVectorizer(n_grid=25).fit_transform(group_a + group_b)       # STRAND
X_f = STRANDVectorizer(n_grid=25, include_birth_features=True).fit_transform(group_a + group_b)  # STRAND-F
X_b = STRANDVectorizer(n_grid=25, entry="birth").fit_transform(group_a + group_b)                # STRAND-B
print(X.shape, X_f.shape, X_b.shape)  # (20, 29) (20, 56) (20, 29)
```

Hazard ratios compare group B with group A: above 1, features in group B die
sooner. The vectorisers' defaults are the estimator of the paper's text (each
diagram's grid spans its own range of lifetimes, Appendix G.2; median and
confidence interval of the Kaplan–Meier estimate, Section 3.3; the at-risk set of
Section 3.1 for STRAND-B); see the `STRANDVectorizer` docstring for the options.

## Reproducing the paper

The scripts below regenerate the paper's tables. They take the paper's settings
as defaults, write their results under
`experiments/output/`, and print the table in the paper's layout with
`--aggregate`. The results behind the paper's numbers are in
`experiments/results/` (raw per-replicate files and the aggregated tables). Full
runs take hours and are meant for a cluster; the docstring of each script gives
the design, the seeds and the runtime per replicate.

| Paper item | Command | Results file |
| --- | --- | --- |
| Table 1 (manifold rows), Table 9 | `python experiments/table1_table9_type1_error.py --all`, then `--aggregate` | `table1_table9_type1_error.csv` |
| Table 1 (parametric row), Tables 7, 8 | `python experiments/table7_table8_single_diagram.py --part parametric` and `--part manifold` | `table7_table8_single_diagram.csv` |
| Table 2 (collection rows), Table 24 | `python experiments/table2_table24_power.py --all`, then `--aggregate` | `table2_table24_power.csv` |
| Table 2 (point-cloud rows) | `python experiments/table2_point_cloud_power.py` | `table2_point_cloud_power.csv` |
| Tables 3, 4, 14–21 | `benchmark/` (see below) | |
| Table 10, Figure 6 | `python experiments/table10_figure6_power_vs_hr.py --all`, then `--aggregate` | `table10_figure6_power_vs_hr.csv`, `figure6_power_vs_hr.pdf` |
| Table 11 | `python experiments/table11_baselines_power.py --all`, then `--aggregate` | `table11_baselines_power.csv` |
| Table 23 | `python experiments/table23_birth_vs_persistence.py` | `table23_birth_vs_persistence.csv` |
| Appendix H | `python experiments/appendix_h_abide_sensitivity.py --atlas <atlas>` per atlas, then `--aggregate` | |

The synthetic point clouds of Appendix D are in `strand/simulation.py`. The
Appendix H script needs the ABIDE I data and the per-subject diagrams built by the
`abide/` package (`abide/config.py` documents the data locations). Figures 2, 4, 5
and 7 are illustrations and have no script.

### Classification benchmark (Section 4.2)

`benchmark/run_benchmark.py` runs the ten TU Dortmund graph datasets (degree
filtration, H0/H1; stratified 10-fold cross-validation repeated three times with
fold seeds 42, 43, 44) and `benchmark/run_benchmark_flooder.py` the four flooder
point-cloud datasets (flood complex, H0/H1/H2; the 10 predefined splits).
Datasets are fetched from their sources (`download_datasets.py` for TU Dortmund,
the `flooder` package for the point clouds; the flood complex needs a GPU).
Methods are selected with `--methods`: STRAND variants `strand_{25,50,100}`,
`strand_full_*` (STRAND-F) and `strand_birth_*` (STRAND-B), persistence images
(`pi`), landscapes (`pl`), Betti curves (`bc`), and the GUDHI-based silhouette,
entropy, PersLay, sliced Wasserstein and scale-space kernels; classifiers with
`--classifiers svm rf`.

```bash
pip install gudhi giotto-tda joblib        # plus flooder and torch for the point clouds
cd benchmark
python download_datasets.py --datasets MUTAG PROTEINS
python run_benchmark.py --dataset MUTAG --methods strand_25 pi pl bc --classifiers svm rf --n-repeats 3
python run_benchmark.py --dataset all --classifiers svm rf --n-repeats 3
python run_benchmark_flooder.py --dataset corals --methods strand_25 strand_full_25 pi pl bc --classifiers svm rf
python aggregate_results.py --results-dir ./results   # tables; statistical_analysis.py for the Wilcoxon tests
```

## Repository structure

```
strand/                  The package
  testing.py             STRANDTest: clustered log-rank test, hazard ratio, Kaplan–Meier curves
  diagram_inference.py   Diagram-level permutation test, weighted hazard ratio, bootstrap CI
  vectorizer.py          STRANDVectorizer (STRAND, STRAND-F, STRAND-B)
  vectorizer_fast.py     STRANDVectorizerFast, the class used by the benchmark
  simulation.py          Synthetic point clouds of the paper (torus, Klein bottle, spheres)
  plotting.py            Kaplan–Meier comparison plots
tests/                   Unit tests (pytest tests/)
notebooks/               Tutorial
experiments/             One script per paper table, with the paper's results in results/
benchmark/               Classification benchmark (Section 4.2)
abide/                   ABIDE I pipeline: fetching, quality control, diagrams, comparators
docs/                    Figure for this README
```

## Citation

```bibtex
@inproceedings{murris2026strand,
  title     = {From Persistence to Survival: Hypothesis Testing, Effect Sizes and Vectorisation for Topological Features},
  author    = {Murris, Juliette and Stolz, Bernadette and Borgwardt, Karsten},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```

## Licence

MIT License, see [LICENSE](LICENSE).
