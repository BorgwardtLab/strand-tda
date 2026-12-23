#!/usr/bin/env python3
"""
Download TU Dortmund graph classification datasets for STRAND benchmark.

Datasets:
- PROTEINS: Protein structure classification (enzyme vs non-enzyme)
- IMDB-BINARY: Movie collaboration networks
- IMDB-MULTI: Movie collaboration networks (3 classes)
- MUTAG: Mutagenicity prediction
- NCI1: Anti-cancer activity prediction
- PTC_MR: Toxicity prediction
- ENZYMES: Enzyme classification (6 classes)
- DD: Protein structure classification

Usage:
    python download_datasets.py --output-dir ./data
"""

import os
import sys
import argparse
import urllib.request
import zipfile
from pathlib import Path


TU_BASE_URL = "https://www.chrsmrrs.com/graphkerneldatasets"

DATASETS = [
    "PROTEINS",
    "IMDB-BINARY",
    "IMDB-MULTI",
    "MUTAG",
    "NCI1",
    "PTC_MR",
    "ENZYMES",
    "DD",
    "DHFR",
    "COX2",
    # Additional datasets for comprehensive benchmark
    "COLLAB",
    "REDDIT-BINARY",
]


def download_dataset(name: str, output_dir: Path, verbose: bool = True) -> bool:
    """
    Download and extract a TU Dortmund dataset.
    
    Parameters
    ----------
    name : str
        Dataset name (e.g., 'PROTEINS')
    output_dir : Path
        Directory to save datasets
    verbose : bool
        Print progress
    
    Returns
    -------
    success : bool
    """
    dataset_dir = output_dir / name
    
    if dataset_dir.exists():
        if verbose:
            print(f"  {name}: already exists, skipping")
        return True
    
    url = f"{TU_BASE_URL}/{name}.zip"
    zip_path = output_dir / f"{name}.zip"
    
    try:
        if verbose:
            print(f"  {name}: downloading from {url}")
        
        urllib.request.urlretrieve(url, zip_path)
        
        if verbose:
            print(f"  {name}: extracting...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
        
        os.remove(zip_path)
        
        if verbose:
            print(f"  {name}: done ✓")
        
        return True
    
    except Exception as e:
        if verbose:
            print(f"  {name}: FAILED - {e}")
        if zip_path.exists():
            os.remove(zip_path)
        return False


def main():
    parser = argparse.ArgumentParser(description="Download TU Dortmund datasets")
    parser.add_argument("--output-dir", type=str, default="./data",
                        help="Output directory for datasets")
    parser.add_argument("--datasets", type=str, nargs="+", default=None,
                        help="Specific datasets to download (default: all)")
    parser.add_argument("--list", action="store_true",
                        help="List available datasets and exit")
    args = parser.parse_args()
    
    if args.list:
        print("Available datasets:")
        for name in DATASETS:
            print(f"  - {name}")
        return
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    datasets = args.datasets if args.datasets else DATASETS
    
    print(f"Downloading {len(datasets)} datasets to {output_dir}")
    print("-" * 50)
    
    success = 0
    failed = []
    
    for name in datasets:
        if download_dataset(name, output_dir):
            success += 1
        else:
            failed.append(name)
    
    print("-" * 50)
    print(f"Downloaded: {success}/{len(datasets)}")
    
    if failed:
        print(f"Failed: {', '.join(failed)}")
        print("\nTo download manually, visit:")
        print(f"  {TU_BASE_URL}")
        sys.exit(1)


if __name__ == "__main__":
    main()
