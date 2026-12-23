"""STRAND on ABIDE I: the developmental case study of Section 4.3.

Tests whether resting-state functional-connectivity persistence diagrams of
typically developing children (age < 13) and adults (age >= 18) differ, with
STRAND side by side with MMD (Sliced-Wasserstein and Persistence-Scale-Space
kernels) and the Wasserstein permutation test of Robinson & Turner (2017).
"""

from .config import AbideConfig, get_config
from .mmd_test import MMDTestResult, mmd_two_sample

__all__ = [
    "AbideConfig",
    "get_config",
    "MMDTestResult",
    "mmd_two_sample",
]
