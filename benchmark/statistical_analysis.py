#!/usr/bin/env python3
"""
Statistical analysis of benchmark results.

Usage:
    python statistical_analysis.py --results-dir ./results
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations


def load_all_results(results_dir: str) -> pd.DataFrame:
    """Load all CSV results from directory."""
    results_path = Path(results_dir)
    
    # Try latest combined file first
    latest = results_path / "benchmark_results_latest.csv"
    if latest.exists():
        return pd.read_csv(latest)
    
    # Otherwise combine individual dataset files
    dfs = []
    for f in results_path.glob("*_results.csv"):
        if "benchmark_results" not in f.name:
            df = pd.read_csv(f)
            dfs.append(df)
    
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    
    raise FileNotFoundError(f"No results found in {results_dir}")


def paired_ttest(method1_scores, method2_scores):
    """Paired t-test between two methods."""
    t_stat, p_value = stats.ttest_rel(method1_scores, method2_scores)
    return t_stat, p_value


def wilcoxon_test(method1_scores, method2_scores):
    """Wilcoxon signed-rank test (non-parametric)."""
    try:
        w_stat, p_value = stats.wilcoxon(method1_scores, method2_scores)
        return w_stat, p_value
    except ValueError:
        # All differences are zero
        return np.nan, 1.0


def compute_effect_size(method1_scores, method2_scores):
    """Cohen's d effect size."""
    diff = method1_scores - method2_scores
    return diff.mean() / diff.std() if diff.std() > 0 else 0


def compare_two_methods(df, method1, method2, metric='accuracy_mean', classifier='SVM (RBF)'):
    """Compare two methods across all datasets."""
    df_clf = df[df['classifier'] == classifier]
    
    m1 = df_clf[df_clf['method'] == method1].set_index('dataset')[metric]
    m2 = df_clf[df_clf['method'] == method2].set_index('dataset')[metric]
    
    # Align by dataset
    common = m1.index.intersection(m2.index)
    m1, m2 = m1[common], m2[common]
    
    if len(common) < 3:
        return None
    
    t_stat, t_pval = paired_ttest(m1.values, m2.values)
    w_stat, w_pval = wilcoxon_test(m1.values, m2.values)
    effect_size = compute_effect_size(m1.values, m2.values)
    
    return {
        'method1': method1,
        'method2': method2,
        'metric': metric,
        'classifier': classifier,
        'n_datasets': len(common),
        'mean1': m1.mean(),
        'mean2': m2.mean(),
        'mean_diff': m1.mean() - m2.mean(),
        't_statistic': t_stat,
        't_pvalue': t_pval,
        'wilcoxon_stat': w_stat,
        'wilcoxon_pvalue': w_pval,
        'cohens_d': effect_size,
        'wins_method1': (m1 > m2).sum(),
        'wins_method2': (m2 > m1).sum(),
        'ties': (m1 == m2).sum(),
    }


def pairwise_comparison(df, methods=None, metric='accuracy_mean', classifier='SVM (RBF)'):
    """Pairwise comparison of all methods."""
    df_clf = df[df['classifier'] == classifier]
    
    if methods is None:
        methods = df_clf['method'].unique()
    
    results = []
    for m1, m2 in combinations(methods, 2):
        result = compare_two_methods(df, m1, m2, metric, classifier)
        if result:
            results.append(result)
    
    return pd.DataFrame(results)


def compare_against_baseline(df, baseline='PI', metric='accuracy_mean', classifier='SVM (RBF)'):
    """Compare all methods against a baseline."""
    df_clf = df[df['classifier'] == classifier]
    methods = [m for m in df_clf['method'].unique() if m != baseline]
    
    results = []
    for method in methods:
        result = compare_two_methods(df, method, baseline, metric, classifier)
        if result:
            results.append(result)
    
    return pd.DataFrame(results)


def critical_difference_data(df, metric='accuracy_mean', classifier='SVM (RBF)'):
    """Prepare data for critical difference diagram (Nemenyi test)."""
    df_clf = df[df['classifier'] == classifier]
    
    # Pivot: datasets x methods
    pivot = df_clf.pivot_table(
        index='dataset',
        columns='method',
        values=metric,
        aggfunc='first'
    )
    
    # Rank methods per dataset (higher is better)
    ranks = pivot.rank(axis=1, ascending=False)
    
    # Average ranks
    avg_ranks = ranks.mean().sort_values()
    
    # Friedman test
    try:
        friedman_stat, friedman_p = stats.friedmanchisquare(
            *[pivot[col].dropna().values for col in pivot.columns]
        )
    except ValueError:
        friedman_stat, friedman_p = np.nan, np.nan
    
    return {
        'average_ranks': avg_ranks,
        'friedman_statistic': friedman_stat,
        'friedman_pvalue': friedman_p,
        'n_datasets': len(pivot),
        'n_methods': len(pivot.columns),
    }


def print_comparison_table(comparison_df, title="Statistical Comparison"):
    """Print formatted comparison table."""
    print(f"\n{'='*100}")
    print(title)
    print('='*100)
    
    for _, row in comparison_df.iterrows():
        sig_t = '*' if row['t_pvalue'] < 0.05 else ''
        sig_w = '*' if row['wilcoxon_pvalue'] < 0.05 else ''
        
        print(f"\n{row['method1']} vs {row['method2']}")
        print(f"  Mean: {row['mean1']*100:.1f}% vs {row['mean2']*100:.1f}% (diff: {row['mean_diff']*100:+.1f}%)")
        print(f"  Wins: {row['wins_method1']}-{row['wins_method2']}-{row['ties']} (W-L-T)")
        print(f"  t-test: t={row['t_statistic']:.3f}, p={row['t_pvalue']:.4f}{sig_t}")
        print(f"  Wilcoxon: p={row['wilcoxon_pvalue']:.4f}{sig_w}")
        print(f"  Cohen's d: {row['cohens_d']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Statistical analysis of benchmark results")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--baseline", type=str, default="PI", help="Baseline method for comparison")
    parser.add_argument("--output", type=str, default="./tables", help="Output directory")
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading results from {args.results_dir}...")
    df = load_all_results(args.results_dir)
    print(f"Loaded {len(df)} results")
    print(f"Datasets: {df['dataset'].nunique()}")
    print(f"Methods: {df['method'].nunique()}")
    print(f"Classifiers: {df['classifier'].unique().tolist()}")
    
    metrics = ['accuracy', 'f1', 'balanced_accuracy', 'mcc']
    classifiers = df['classifier'].unique()
    
    all_comparisons = []
    
    for clf in classifiers:
        clf_short = "SVM" if "SVM" in clf else "RF" if "Random" in clf else clf
        
        for metric in metrics:
            col = f"{metric}_mean"
            if col not in df.columns:
                continue
            
            metric_name = metric.upper().replace('_', ' ')
            
            # Compare against baseline
            print(f"\n{'#'*100}")
            print(f"# {metric_name} - {clf_short} - vs {args.baseline}")
            print('#'*100)
            
            comparison = compare_against_baseline(df, baseline=args.baseline, metric=col, classifier=clf)
            if not comparison.empty:
                comparison['classifier_short'] = clf_short
                all_comparisons.append(comparison)
                print_comparison_table(comparison, f"{metric_name} vs {args.baseline} ({clf_short})")
            
            # Critical difference / Friedman test
            cd_data = critical_difference_data(df, metric=col, classifier=clf)
            print(f"\nFriedman test: χ²={cd_data['friedman_statistic']:.2f}, p={cd_data['friedman_pvalue']:.4f}")
            print(f"Average ranks (lower is better):")
            for method, rank in cd_data['average_ranks'].items():
                print(f"  {rank:.2f}: {method}")
    
    # Save combined results
    if all_comparisons:
        combined = pd.concat(all_comparisons, ignore_index=True)
        combined.to_csv(output_dir / "statistical_tests.csv", index=False)
        print(f"\n\nResults saved to {output_dir}/statistical_tests.csv")
    
    # Summary: Best STRAND vs PI
    print("\n" + "="*100)
    print("SUMMARY: Best STRAND variant vs PI")
    print("="*100)
    
    strand_methods = [m for m in df['method'].unique() if 'STRAND' in m]
    
    for clf in classifiers:
        clf_short = "SVM" if "SVM" in clf else "RF"
        df_clf = df[df['classifier'] == clf]
        
        # Find best STRAND by average accuracy
        strand_avg = df_clf[df_clf['method'].isin(strand_methods)].groupby('method')['accuracy_mean'].mean()
        if len(strand_avg) > 0:
            best_strand = strand_avg.idxmax()
            
            result = compare_two_methods(df, best_strand, 'PI', 'accuracy_mean', clf)
            if result:
                sig = "SIGNIFICANT" if result['wilcoxon_pvalue'] < 0.05 else "not significant"
                print(f"\n{clf_short}: {best_strand} vs PI")
                print(f"  {result['mean1']*100:.1f}% vs {result['mean2']*100:.1f}% (Δ={result['mean_diff']*100:+.1f}%)")
                print(f"  Wilcoxon p={result['wilcoxon_pvalue']:.4f} ({sig})")
                print(f"  Wins: {result['wins_method1']}-{result['wins_method2']}-{result['ties']}")


if __name__ == "__main__":
    main()
