"""Plotting functions for STRAND."""

import numpy as np
import matplotlib.pyplot as plt
from lifelines import KaplanMeierFitter
from typing import TYPE_CHECKING, Optional, List

if TYPE_CHECKING:
    from .testing import TestResult


# Color palette
STRAND_COLORS = [
    "#1f77b4",  # blue
    "#ff7f0e",  # orange
    "#2ca02c",  # green
    "#d62728",  # red
    "#9467bd",  # purple
    "#8c564b",  # brown
    "#e377c2",  # pink
    "#7f7f7f",  # gray
    "#bcbd22",  # olive
    "#17becf",  # cyan
]


def plot_survival_comparison(
    kmf_list: list,
    result: object = None,
    ax: object = None,
    labels: object = None,
    show_ci: bool = True,
    colors: object = None,
    title: object = None,
    xlabel: str = "Persistence",
    ylabel: str = "Survival Probability",
    **kwargs,
) -> plt.Axes:
    """
    Plot Kaplan-Meier survival curves for multiple groups.
    
    Parameters
    ----------
    kmf_list : list of KaplanMeierFitter
        Fitted KM estimators for each group.
    result : TestResult, optional
        Test result to display on plot.
    ax : matplotlib Axes, optional
        Axes to plot on. Creates new figure if None.
    labels : list of str, optional
        Labels for each group. Default: ['Group 1', 'Group 2', ...]
    show_ci : bool, default=True
        Whether to show 95% confidence intervals.
    colors : list of str, optional
        Colors for each group.
    title : str, optional
        Plot title.
    xlabel : str, default='Persistence'
        X-axis label.
    ylabel : str, default='Survival Probability'
        Y-axis label.
    **kwargs
        Passed to lifelines plot.
    
    Returns
    -------
    ax : matplotlib Axes
    
    Examples
    --------
    >>> from strand import STRANDTest
    >>> test = STRANDTest(homology_dim=1)
    >>> result = test.two_sample(diagrams_a, diagrams_b)
    >>> test.plot(labels=['Control', 'Treatment'])
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    k = len(kmf_list)
    
    if labels is None:
        labels = [f"Group {i + 1}" for i in range(k)]
    
    if colors is None:
        colors = STRAND_COLORS[:k]
    
    # Plot each curve
    for i, kmf in enumerate(kmf_list):
        kmf.plot_survival_function(
            ax=ax,
            ci_show=show_ci,
            color=colors[i],
            label=labels[i],
            **kwargs,
        )
    
    # Add test result annotation
    if result is not None:
        if np.isnan(result.hazard_ratio):
            # Omnibus test
            text = f"χ² = {result.statistic:.2f}\np = {result.pvalue:.4g}"
        else:
            # Two-sample test
            text = (
                f"HR = {result.hazard_ratio:.2f} "
                f"({result.hr_ci_low:.2f}-{result.hr_ci_high:.2f})\n"
                f"p = {result.pvalue:.4g}"
            )
        
        ax.text(
            0.95, 0.95, text,
            transform=ax.transAxes,
            ha="right", va="top",
            fontsize=11,
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="gray"),
        )
    
    # Styling
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(left=0)
    ax.legend(loc="lower left", fontsize=11)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    if title:
        ax.set_title(title, fontsize=14)
    
    return ax


def plot_single_survival(
    kmf: KaplanMeierFitter,
    ax: object = None,
    show_ci: bool = True,
    color: object = None,
    label: object = None,
    xlabel: str = "Persistence",
    ylabel: str = "Survival Probability",
    **kwargs,
) -> plt.Axes:
    """
    Plot a single Kaplan-Meier survival curve.
    
    Parameters
    ----------
    kmf : KaplanMeierFitter
        Fitted KM estimator.
    ax : matplotlib Axes, optional
    show_ci : bool, default=True
    color : str, optional
    label : str, optional
    xlabel, ylabel : str
    **kwargs
        Passed to lifelines plot.
    
    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    if color is None:
        color = STRAND_COLORS[0]
    
    kmf.plot_survival_function(
        ax=ax,
        ci_show=show_ci,
        color=color,
        label=label,
        **kwargs,
    )
    
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(left=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    if label:
        ax.legend(loc="lower left", fontsize=11)
    
    return ax


def plot_birth_cdf(
    births: np.ndarray,
    ax: object = None,
    n_grid: int = 100,
    color: object = None,
    label: object = None,
    **kwargs,
) -> plt.Axes:
    """
    Plot cumulative distribution of birth times.
    
    Parameters
    ----------
    births : ndarray
        Birth times.
    ax : matplotlib Axes, optional
    n_grid : int, default=100
    color : str, optional
    label : str, optional
    
    Returns
    -------
    ax : matplotlib Axes
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    
    if color is None:
        color = STRAND_COLORS[0]
    
    grid = np.linspace(0, np.max(births), n_grid)
    cdf = np.array([np.mean(births <= t) for t in grid])
    
    ax.step(grid, cdf, where="post", color=color, label=label, **kwargs)
    
    ax.set_xlabel("Birth Time", fontsize=12)
    ax.set_ylabel("Cumulative Probability", fontsize=12)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(left=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    if label:
        ax.legend(loc="lower right", fontsize=11)
    
    return ax
