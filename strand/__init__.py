"""STRAND: Survival Topological Representation ANalysis of Diagrams."""

from .vectorizer import STRANDVectorizer
from .vectorizer_fast import STRANDVectorizerFast
from .testing import STRANDTest, TestResult
from .plotting import plot_survival_comparison
from .diagram_inference import (
    ClusteredLogrankResult,
    PermutationResult,
    bootstrap_hr_ci,
    clustered_logrank,
    cox_hr,
    diagram_permutation_test,
    icc_log_persistence,
    pool_groups,
    weighted_hr,
    wilson_ci,
)

__version__ = "1.0.0"
__all__ = [
    "STRANDVectorizer",
    "STRANDVectorizerFast",
    "STRANDTest",
    "TestResult",
    "plot_survival_comparison",
    "ClusteredLogrankResult",
    "PermutationResult",
    "bootstrap_hr_ci",
    "clustered_logrank",
    "cox_hr",
    "diagram_permutation_test",
    "icc_log_persistence",
    "pool_groups",
    "weighted_hr",
    "wilson_ci",
]
