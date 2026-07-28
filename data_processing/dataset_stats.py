#!/usr/bin/env python
"""
Dataset Statistics for PISA Training Data
==========================================
Computes class balance, source breakdown, and unique entity counts
for train/valid/test splits in a given data directory.

Usage:
    python data_processing/dataset_stats.py --data-dir data/processed/training/scheme2/

Required columns in parquet files: smiles, sequence, target_type, data_src
"""

import argparse
from pathlib import Path

import polars as pl


def print_separator(char="=", width=70):
    print(char * width)


def analyze_split(name: str, df: pl.DataFrame):
    """Print detailed statistics for a single split."""
    print_separator()
    print(f"  {name.upper()} SPLIT")
    print_separator()
    print(f"  Total rows: {df.shape[0]:,}")
    print(f"  Columns: {df.columns}")
    print()

    # Class balance
    print("  CLASS BALANCE (target_type):")
    target_counts = df["target_type"].value_counts().sort("target_type")
    total = df.shape[0]
    for row in target_counts.iter_rows(named=True):
        pct = row["count"] / total * 100
        print(f"    {row['target_type']:>10s}: {row['count']:>10,} ({pct:5.1f}%)")

    positives = df.filter(pl.col("target_type") == "Positive").shape[0]
    negatives = df.filter(pl.col("target_type") == "Negative").shape[0]
    ratio = positives / negatives if negatives > 0 else float("inf")
    print(f"  P:N ratio = {ratio:.3f}")
    print()

    # Data source breakdown
    print("  DATA SOURCE BREAKDOWN (data_src):")
    src_counts = df["data_src"].value_counts().sort("count", descending=True)
    for row in src_counts.iter_rows(named=True):
        pct = row["count"] / total * 100
        print(f"    {row['data_src']:>15s}: {row['count']:>10,} ({pct:5.1f}%)")
    print()

    # Source × class cross-tab
    print("  SOURCE × CLASS:")
    cross = (
        df.group_by(["data_src", "target_type"])
        .count()
        .sort(["data_src", "target_type"])
    )
    for row in cross.iter_rows(named=True):
        print(f"    {row['data_src']:>15s} | {row['target_type']:>10s}: {row['count']:>10,}")
    print()

    # Unique entities
    n_smiles = df["smiles"].n_unique()
    n_seq = df["sequence"].n_unique()
    print(f"  Unique SMILES:    {n_smiles:,}")
    print(f"  Unique sequences: {n_seq:,}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Compute statistics for PISA training data splits.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--data-dir", type=str, required=True,
        help="Path to directory containing train.parquet, valid.parquet, test.parquet",
    )
    parser.add_argument(
        "--splits", type=str, nargs="+", default=["train", "valid", "test"],
        help="Split names to analyze (default: train valid test)",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"ERROR: Data directory not found: {data_dir}")
        raise SystemExit(1)

    all_dfs = {}
    for split in args.splits:
        path = data_dir / f"{split}.parquet"
        if not path.exists():
            print(f"  WARNING: {path} not found, skipping.")
            continue
        df = pl.read_parquet(path)
        all_dfs[split] = df
        analyze_split(split, df)

    # Combined summary
    if all_dfs:
        print_separator("═")
        print("  COMBINED SUMMARY")
        print_separator("═")
        for name, df in all_dfs.items():
            print(f"    {name:>8s}: {df.shape[0]:>10,} rows | {df['smiles'].n_unique():>8,} compounds | {df['sequence'].n_unique():>8,} proteins")
        total = sum(df.shape[0] for df in all_dfs.values())
        print(f"    {'TOTAL':>8s}: {total:>10,} rows")
        print()


if __name__ == "__main__":
    main()
