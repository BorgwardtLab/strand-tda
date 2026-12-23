#!/usr/bin/env python3
"""
Aggregate benchmark results into paper-ready tables.

Usage:
    python aggregate_results.py --results-dir ./results --output tables/
"""

import os
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_all_results(results_dir: str) -> pd.DataFrame:
    """Load all CSV results from directory."""
    results_path = Path(results_dir)
    
    # Try latest combined file first
    # latest = results_path / "benchmark_results_latest.csv"
    # if latest.exists():
    #     return pd.read_csv(latest)
    
    # Otherwise combine individual files
    dfs = []
    for f in results_path.glob("*_results.csv"):
        if "benchmark_results" not in f.name:
            dfs.append(pd.read_csv(f))
    
    if dfs:
        return pd.concat(dfs, ignore_index=True)
    
    raise FileNotFoundError(f"No results found in {results_dir}")


def create_metric_table(df: pd.DataFrame, metric: str = "accuracy", classifier: str = None) -> pd.DataFrame:
    """Create metric comparison table (datasets × methods)."""
    if classifier:
        df_filt = df[df["classifier"] == classifier].copy()
    else:
        df_filt = df.copy()
    
    col = f"{metric}_mean"
    if col not in df_filt.columns:
        raise ValueError(f"Metric {metric} not found in results")
    
    # Pivot
    pivot = df_filt.pivot_table(
        index="dataset",
        columns="method",
        values=col,
        aggfunc="first"
    )
    
    # Order methods - prioritize STRAND variants
    method_order = [
        "STRAND (g=25)", "STRAND (g=50)", "STRAND (g=100)",
        "STRAND-B (g=25)", "STRAND-B (g=50)", "STRAND-B (g=100)",
        "STRAND-F (g=25)", "STRAND-F (g=50)", "STRAND-F (g=100)",
        "PI", "PI (uniform)", "PL", "BC"
    ]
    cols = [c for c in method_order if c in pivot.columns]
    # Add any remaining columns
    cols += [c for c in pivot.columns if c not in cols]
    pivot = pivot[cols]
    
    # Add mean row
    pivot.loc["Average"] = pivot.mean()
    
    return pivot


# Keep old name as alias for backwards compatibility
def create_accuracy_table(df: pd.DataFrame, classifier: str = None) -> pd.DataFrame:
    """Create accuracy comparison table (datasets × methods)."""
    return create_metric_table(df, metric="accuracy", classifier=classifier)


def create_combined_table(df: pd.DataFrame, metric: str = "accuracy") -> pd.DataFrame:
    """Create table with both SVM and RF results side by side."""
    classifiers = df["classifier"].unique()
    
    tables = {}
    for clf in classifiers:
        clf_short = "SVM" if "SVM" in clf else "RF" if "Random" in clf else clf
        tables[clf_short] = create_metric_table(df, metric=metric, classifier=clf)
    
    # Combine with multi-level columns
    combined = pd.concat(tables, axis=1)
    
    # Flatten column names: (classifier, method) -> "method (classifier)"
    combined.columns = [f"{method} ({clf})" for clf, method in combined.columns]
    
    return combined


def create_latex_table(pivot: pd.DataFrame, caption: str = "Classification accuracy") -> str:
    """Convert pivot table to LaTeX."""
    # Format as percentages
    # Use .map() for pandas 2.0+ compatibility (was .applymap())
    try:
        formatted = pivot.map(lambda x: f"{x*100:.1f}" if pd.notna(x) else "-")
    except AttributeError:
        formatted = pivot.applymap(lambda x: f"{x*100:.1f}" if pd.notna(x) else "-")
    
    # Find best per row (bold)
    def bold_best(row):
        vals = row.dropna().astype(float)
        if len(vals) == 0:
            return row
        best = vals.max()
        return row.apply(lambda x: f"\\textbf{{{x}}}" if x == f"{best:.1f}" else x)
    
    formatted = formatted.apply(bold_best, axis=1)
    
    # Build LaTeX
    n_cols = len(pivot.columns)
    col_format = "l" + "c" * n_cols
    
    latex = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\caption{{{caption}}}",
        f"\\begin{{tabular}}{{{col_format}}}",
        "\\toprule",
    ]
    
    # Header
    header = "Dataset & " + " & ".join(pivot.columns) + " \\\\"
    latex.append(header)
    latex.append("\\midrule")
    
    # Rows
    for idx, row in formatted.iterrows():
        if idx == "Average":
            latex.append("\\midrule")
        row_str = str(idx) + " & " + " & ".join(row.values) + " \\\\"
        latex.append(row_str)
    
    latex.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\label{tab:benchmark}",
        "\\end{table}",
    ])
    
    return "\n".join(latex)


def create_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Create summary statistics table with all metrics."""
    # Build aggregation dict dynamically based on available columns
    agg_dict = {"n_features": "first", "time_seconds": "mean"}
    
    metrics = ['accuracy', 'f1', 'balanced_accuracy', 'mcc']
    for metric in metrics:
        col = f"{metric}_mean"
        if col in df.columns:
            agg_dict[col] = "mean"
    
    summary = df.groupby("method").agg(agg_dict).round(3)
    
    # Rename columns
    new_cols = []
    for col in summary.columns:
        if col == "n_features":
            new_cols.append("Features")
        elif col == "time_seconds":
            new_cols.append("Time (s)")
        elif col.endswith("_mean"):
            metric_name = col.replace("_mean", "").replace("_", " ").title()
            new_cols.append(metric_name)
        else:
            new_cols.append(col)
    summary.columns = new_cols
    
    # Convert metrics to percentage (except MCC which is -1 to 1)
    for col in summary.columns:
        if col in ["Accuracy", "F1", "Balanced Accuracy"]:
            summary[col] = (summary[col] * 100).round(1)
        elif col == "Mcc":
            summary = summary.rename(columns={"Mcc": "MCC"})
    
    return summary.sort_values("Accuracy", ascending=False)


def main():
    parser = argparse.ArgumentParser(description="Aggregate benchmark results")
    parser.add_argument("--results-dir", type=str, default="./results")
    parser.add_argument("--output", type=str, default="./tables")
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading results from {args.results_dir}...")
    df = load_all_results(args.results_dir)
    print(f"Loaded {len(df)} results")
    
    metrics = ['accuracy', 'f1', 'balanced_accuracy', 'mcc']
    classifiers = df["classifier"].unique()
    
    # Per-metric, per-classifier tables
    for metric in metrics:
        col = f"{metric}_mean"
        if col not in df.columns:
            continue
            
        metric_name = metric.upper().replace('_', ' ')
        is_percentage = metric != 'mcc'
        
        for clf in classifiers:
            clf_short = "SVM" if "SVM" in clf else "RF" if "Random" in clf else clf
            print(f"\n{'='*80}")
            print(f"{metric_name} Table ({clf_short})")
            print('='*80)
            
            try:
                table = create_metric_table(df, metric=metric, classifier=clf)
                if is_percentage:
                    print((table * 100).round(1).to_string())
                else:
                    print(table.round(3).to_string())
                table.to_csv(output_dir / f"{metric}_{clf_short.lower()}.csv")
            except Exception as e:
                print(f"  Error: {e}")
    
    # Summary stats
    print(f"\n{'='*80}")
    print("Summary statistics (averaged across datasets)")
    print('='*80)
    summary = create_summary_stats(df)
    print(summary)
    summary.to_csv(output_dir / "summary_stats.csv")
    
    # LaTeX table (accuracy, SVM only for paper)
    try:
        acc_table = create_metric_table(df, metric="accuracy", classifier="SVM (RBF)")
        latex = create_latex_table(acc_table)
        with open(output_dir / "accuracy_table.tex", "w") as f:
            f.write(latex)
        print(f"\nLaTeX table saved to {output_dir}/accuracy_table.tex")
    except Exception as e:
        print(f"Could not create LaTeX table: {e}")
    
    print(f"\nAll tables saved to {output_dir}/")


if __name__ == "__main__":
    main()
