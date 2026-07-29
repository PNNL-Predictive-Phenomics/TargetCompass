#!/usr/bin/env python
"""
Generate Cold-Start (Overlap-Minimized) Test Set
=================================================

Creates a stringent cold-start evaluation set by removing any test pairs whose
protein sequence OR compound SMILES appears in the training data.

Method:
    1. Load train and test Parquet files.
    2. Anti-join test against train on `sequence` (remove proteins seen in train).
    3. Anti-join the result against train on `smiles` (remove compounds seen in train).
    4. The surviving rows form the cold-start test set.

This is an overlap-minimization approach (double anti-join) that imposes no
artificial size constraints on the resulting set — its size is determined
entirely by the natural overlap between train and test.

Usage:
    python data_processing/make_coldstart_test.py \
        --train data/train.parquet \
        --test  data/test.parquet \
        --output data/test_unique.parquet

Required columns: smiles, sequence
"""

import argparse
from pathlib import Path

import polars as pl


def make_coldstart_set(train_df: pl.DataFrame, test_df: pl.DataFrame) -> pl.DataFrame:
    """
    Double anti-join: keep only test pairs where both the protein and
    compound are unseen in training.

    Returns:
        Cold-start test DataFrame (subset of test_df).
    """
    # Remove test rows whose protein sequence appears in train
    unique_proteins = test_df.join(
        train_df.select("sequence").unique(),
        how="anti",
        left_on="sequence",
        right_on="sequence",
    )

    # Further remove rows whose compound SMILES appears in train
    unique_both = unique_proteins.join(
        train_df.select("smiles").unique(),
        how="anti",
        left_on="smiles",
        right_on="smiles",
    )

    return unique_both


def verify_zero_overlap(train_df: pl.DataFrame, coldstart_df: pl.DataFrame) -> bool:
    """Verify that no proteins or compounds in cold-start appear in train."""
    train_seqs = set(train_df["sequence"].unique().to_list())
    train_smiles = set(train_df["smiles"].unique().to_list())
    cs_seqs = set(coldstart_df["sequence"].unique().to_list())
    cs_smiles = set(coldstart_df["smiles"].unique().to_list())

    seq_overlap = train_seqs & cs_seqs
    smiles_overlap = train_smiles & cs_smiles

    print(f"\n  OVERLAP VERIFICATION:")
    print(f"    Protein overlap  (train ∩ cold-start): {len(seq_overlap)}")
    print(f"    Compound overlap (train ∩ cold-start): {len(smiles_overlap)}")

    if len(seq_overlap) == 0 and len(smiles_overlap) == 0:
        print(f"    ✅ PASS: Zero overlap in both modalities")
        return True
    else:
        print(f"    ❌ FAIL: Overlap detected!")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Generate a cold-start test set via double anti-join (overlap minimization).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_processing/make_coldstart_test.py \\
      --train data/processed/training/scheme2_2025-07-16/train.parquet \\
      --test  data/processed/training/scheme2_2025-07-16/test.parquet \\
      --output data/processed/training/scheme2_2025-07-16/test_coldstart.parquet
        """,
    )
    parser.add_argument("--train", type=str, required=True,
                        help="Path to training set Parquet file")
    parser.add_argument("--test", type=str, required=True,
                        help="Path to test set Parquet file")
    parser.add_argument("--output", type=str, default=None,
                        help="Output path for cold-start Parquet (default: <test_dir>/test_coldstart.parquet)")
    args = parser.parse_args()

    train_path = Path(args.train)
    test_path = Path(args.test)
    output_path = Path(args.output) if args.output else test_path.parent / "test_coldstart.parquet"

    if not train_path.exists():
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test file not found: {test_path}")

    print(f"\n{'='*60}")
    print(f"  Cold-Start Test Set Generation (Double Anti-Join)")
    print(f"{'='*60}")

    # Load data
    print(f"\n  Loading train: {train_path}")
    train_df = pl.read_parquet(train_path)
    print(f"    Rows: {train_df.shape[0]:,}")
    print(f"    Unique proteins:  {train_df['sequence'].n_unique():,}")
    print(f"    Unique compounds: {train_df['smiles'].n_unique():,}")

    print(f"\n  Loading test: {test_path}")
    test_df = pl.read_parquet(test_path)
    print(f"    Rows: {test_df.shape[0]:,}")
    print(f"    Unique proteins:  {test_df['sequence'].n_unique():,}")
    print(f"    Unique compounds: {test_df['smiles'].n_unique():,}")

    # Generate cold-start set
    print(f"\n  Applying double anti-join...")
    coldstart_df = make_coldstart_set(train_df, test_df)

    print(f"\n  Cold-start test set:")
    print(f"    Rows: {coldstart_df.shape[0]:,}")
    print(f"    Unique proteins:  {coldstart_df['sequence'].n_unique():,}")
    print(f"    Unique compounds: {coldstart_df['smiles'].n_unique():,}")

    if "target_type" in coldstart_df.columns:
        n_pos = coldstart_df.filter(pl.col("target_type") == "Positive").shape[0]
        n_neg = coldstart_df.filter(pl.col("target_type") == "Negative").shape[0]
        print(f"    Positives: {n_pos:,} ({n_pos/max(1,coldstart_df.shape[0])*100:.1f}%)")
        print(f"    Negatives: {n_neg:,} ({n_neg/max(1,coldstart_df.shape[0])*100:.1f}%)")

    retention = coldstart_df.shape[0] / max(1, test_df.shape[0]) * 100
    print(f"    Retention: {retention:.1f}% of original test set")

    # Verify
    verify_zero_overlap(train_df, coldstart_df)

    # Save
    output_path.parent.mkdir(parents=True, exist_ok=True)
    coldstart_df.write_parquet(output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\n  ✓ Saved: {output_path} ({size_mb:.1f} MB)")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
