"""
Dataset Statistics for PISA Training Data
==========================================
Computes class balance, source breakdown, and unique entity counts
for all splits in a given scheme directory.

Usage:
    python data_processing/dataset_stats.py
"""

import polars as pl
from pathlib import Path

# --- Configuration ---
SCHEME_DIR = Path("data/processed/training/scheme2_2025-07-16")
SPLITS = ["train", "valid", "test"]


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

    # --- Class balance ---
    print("  CLASS BALANCE (target_type):")
    target_counts = df["target_type"].value_counts().sort("target_type")
    total = df.shape[0]
    for row in target_counts.iter_rows(named=True):
        pct = row["count"] / total * 100
        print(f"    {row['target_type']:>10s}: {row['count']:>10,} ({pct:.1f}%)")
    
    # Imbalance ratio
    pos_count = df.filter(pl.col("target_type") == "Positive").shape[0]
    neg_count = df.filter(pl.col("target_type") == "Negative").shape[0]
    if neg_count > 0:
        ratio = pos_count / neg_count
        print(f"    {'Ratio P:N':>10s}: {ratio:.2f}:1")
    print()

    # --- Source breakdown ---
    print("  SOURCE BREAKDOWN (data_src):")
    src_counts = df["data_src"].value_counts().sort("count", descending=True)
    for row in src_counts.iter_rows(named=True):
        pct = row["count"] / total * 100
        print(f"    {row['data_src']:>20s}: {row['count']:>10,} ({pct:.1f}%)")
    print()

    # --- Source × target_type breakdown ---
    print("  SOURCE × CLASS BREAKDOWN:")
    cross = (
        df.group_by(["data_src", "target_type"])
        .agg(pl.len().alias("count"))
        .sort(["data_src", "target_type"])
    )
    for row in cross.iter_rows(named=True):
        print(f"    {row['data_src']:>20s} | {row['target_type']:>10s}: {row['count']:>10,}")
    print()

    # --- Unique entities ---
    n_unique_smiles = df["smiles"].n_unique()
    n_unique_seqs = df["sequence"].n_unique()
    print(f"  UNIQUE ENTITIES:")
    print(f"    Unique SMILES (compounds): {n_unique_smiles:,}")
    print(f"    Unique sequences (proteins): {n_unique_seqs:,}")
    print()

    return {
        "name": name,
        "total": total,
        "positives": pos_count,
        "negatives": neg_count,
        "unique_smiles": n_unique_smiles,
        "unique_sequences": n_unique_seqs,
    }


def main():
    print()
    print_separator("*")
    print(f"  PISA Dataset Statistics")
    print(f"  Scheme: {SCHEME_DIR}")
    print_separator("*")
    print()

    all_stats = []

    for split_name in SPLITS:
        path = SCHEME_DIR / f"{split_name}.parquet"
        if not path.exists():
            print(f"  [SKIP] {path} not found")
            continue
        
        df = pl.read_parquet(path)
        stats = analyze_split(split_name, df)
        all_stats.append(stats)

    # --- Combined summary ---
    print_separator("=")
    print("  COMBINED SUMMARY")
    print_separator("=")
    print(f"  {'Split':<10} {'Total':>12} {'Positive':>12} {'Negative':>12} {'P:N Ratio':>10} {'Compounds':>12} {'Proteins':>10}")
    print(f"  {'-'*10} {'-'*12} {'-'*12} {'-'*12} {'-'*10} {'-'*12} {'-'*10}")
    
    grand_total = 0
    for s in all_stats:
        ratio = f"{s['positives']/s['negatives']:.2f}:1" if s['negatives'] > 0 else "N/A"
        print(f"  {s['name']:<10} {s['total']:>12,} {s['positives']:>12,} {s['negatives']:>12,} {ratio:>10} {s['unique_smiles']:>12,} {s['unique_sequences']:>10,}")
        grand_total += s['total']
    
    print(f"  {'-'*10} {'-'*12} {'-'*12} {'-'*12} {'-'*10} {'-'*12} {'-'*10}")
    print(f"  {'TOTAL':<10} {grand_total:>12,}")
    print()


if __name__ == "__main__":
    main()
