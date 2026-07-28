#!/usr/bin/env python
"""
Create Balanced Data Splits with Cold-Start Test Set
=====================================================
Strategy: Cold-start FIRST (on full dataset), then split remainder.

1. Load all parquet splits from --input-dir
2. Reserve ~10% of proteins for cold-start; collect ALL pairs using
   exclusively those proteins AND exclusively their compounds
3. Remove cold-start entities from the main pool
4. From the remaining pool, create balanced train/valid/test

Usage:
    python data_processing/make_balanced_splits.py \
        --input-dir data/processed/training/scheme2/ \
        --output-dir data/processed/training/scheme_balanced/

Required columns in input parquets: smiles, sequence, target_type, data_src
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl


# ─── Defaults (can all be overridden via CLI) ────────────────────────────────

DEFAULT_TRAIN_POS = 1_000_000
DEFAULT_TRAIN_NEG = 1_000_000
DEFAULT_VALID_SIZE = 200_000      # 100K + 100K
DEFAULT_TEST_SIZE = 200_000       # 100K + 100K
DEFAULT_COLDSTART_FRAC = 0.10
DEFAULT_SEED = 42


def load_all_data(input_dir: Path) -> pl.DataFrame:
    """Load and combine all parquet splits from the input directory."""
    dfs = []
    for split in ["train", "valid", "test"]:
        path = input_dir / f"{split}.parquet"
        if path.exists():
            df = pl.read_parquet(path)
            dfs.append(df)
            print(f"  Loaded {split}: {df.shape[0]:,} rows")
    if not dfs:
        raise FileNotFoundError(f"No parquet splits found in {input_dir}")
    combined = pl.concat(dfs)
    print(f"  Combined total: {combined.shape[0]:,} rows")
    return combined


def create_coldstart_set(pool: pl.DataFrame, protein_frac: float, seed: int):
    """
    Reserve a fraction of proteins for cold-start testing.

    1. Randomly reserve protein_frac of proteins
    2. Find all compounds that appear ONLY with reserved proteins
    3. Cold-start = all pairs that use reserved proteins AND exclusive compounds
    4. Remaining pool = everything else (no cold-start entities)

    Returns (coldstart_df, remaining_pool)
    """
    rng = np.random.default_rng(seed)

    all_seqs = pool["sequence"].unique().to_list()
    n_reserve = max(100, int(len(all_seqs) * protein_frac))

    print(f"\n  Total unique proteins: {len(all_seqs):,}")
    print(f"  Reserving {n_reserve:,} proteins ({protein_frac*100:.0f}%) for cold-start")

    reserved_proteins = set(rng.choice(all_seqs, size=n_reserve, replace=False))

    # Compounds that appear with NON-reserved proteins
    non_reserved_compounds = (
        pool.filter(~pl.col("sequence").is_in(list(reserved_proteins)))
        ["smiles"].unique()
    )

    # Exclusive compounds = only appear with reserved proteins
    reserved_pairs = pool.filter(pl.col("sequence").is_in(list(reserved_proteins)))
    exclusive_compounds = (
        reserved_pairs
        .filter(~pl.col("smiles").is_in(non_reserved_compounds))
        ["smiles"].unique()
    )

    print(f"  Compounds exclusive to reserved proteins: {len(exclusive_compounds):,}")

    # Cold-start = pairs with reserved proteins AND exclusive compounds
    coldstart_df = reserved_pairs.filter(
        pl.col("smiles").is_in(exclusive_compounds)
    ).sample(fraction=1.0, seed=seed)

    # Remaining pool: remove all reserved protein/exclusive compound pairs
    remaining_pool = pool.filter(
        ~pl.col("sequence").is_in(list(reserved_proteins))
        & ~pl.col("smiles").is_in(exclusive_compounds)
    )

    n_pos = coldstart_df.filter(pl.col("target_type") == "Positive").shape[0]
    n_neg = coldstart_df.filter(pl.col("target_type") == "Negative").shape[0]

    print(f"\n  Cold-start test set:")
    print(f"    Total pairs: {coldstart_df.shape[0]:,}")
    if coldstart_df.shape[0] > 0:
        print(f"    Positives: {n_pos:,} ({n_pos/coldstart_df.shape[0]*100:.1f}%)")
        print(f"    Negatives: {n_neg:,} ({n_neg/coldstart_df.shape[0]*100:.1f}%)")
    print(f"    Unique proteins: {coldstart_df['sequence'].n_unique():,}")
    print(f"    Unique compounds: {coldstart_df['smiles'].n_unique():,}")
    print(f"  Remaining pool: {remaining_pool.shape[0]:,}")

    return coldstart_df, remaining_pool


def create_balanced_split(pool, n_pos, n_neg, seed, name="split"):
    """Sample a balanced split. Returns (split_df, remaining_pool)."""
    pos_pool = pool.filter(pl.col("target_type") == "Positive")
    neg_pool = pool.filter(pl.col("target_type") == "Negative")

    actual_pos = min(n_pos, pos_pool.shape[0])
    actual_neg = min(n_neg, neg_pool.shape[0])

    pos_sampled = pos_pool.sample(n=actual_pos, seed=seed)
    neg_sampled = neg_pool.sample(n=actual_neg, seed=seed)

    split_df = pl.concat([pos_sampled, neg_sampled]).sample(fraction=1.0, seed=seed)

    remaining = pool.join(
        split_df,
        on=["smiles", "sequence", "data_src", "target_type"],
        how="anti",
    )

    print(f"  {name}: {split_df.shape[0]:,} pairs ({actual_pos:,} pos + {actual_neg:,} neg)")
    print(f"  Remaining pool: {remaining.shape[0]:,}")
    return split_df, remaining


def verify_coldstart(train_df, coldstart_df):
    """Verify zero overlap between train and cold-start."""
    train_seqs = set(train_df["sequence"].unique().to_list())
    train_smiles = set(train_df["smiles"].unique().to_list())
    cs_seqs = set(coldstart_df["sequence"].unique().to_list())
    cs_smiles = set(coldstart_df["smiles"].unique().to_list())

    seq_overlap = train_seqs & cs_seqs
    smiles_overlap = train_smiles & cs_smiles

    print(f"\n  COLD-START VERIFICATION:")
    print(f"    Protein overlap (train ∩ cold-start): {len(seq_overlap)}")
    print(f"    Compound overlap (train ∩ cold-start): {len(smiles_overlap)}")
    if len(seq_overlap) == 0 and len(smiles_overlap) == 0:
        print(f"    ✅ PASS: Zero overlap in both modalities!")
    else:
        print(f"    ❌ FAIL: Overlap detected!")
    return len(seq_overlap) == 0 and len(smiles_overlap) == 0


def print_split_summary(name, df):
    pos = df.filter(pl.col("target_type") == "Positive").shape[0]
    neg = df.filter(pl.col("target_type") == "Negative").shape[0]
    n_smiles = df["smiles"].n_unique()
    n_seqs = df["sequence"].n_unique()
    print(f"  {name:<15} {df.shape[0]:>10,} pairs | {pos:>10,} pos | {neg:>10,} neg | {n_smiles:>10,} compounds | {n_seqs:>8,} proteins")


def main():
    parser = argparse.ArgumentParser(
        description="Create balanced train/valid/test splits with cold-start evaluation set.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_processing/make_balanced_splits.py \\
      --input-dir data/processed/training/scheme2/ \\
      --output-dir data/processed/training/scheme_balanced/

  python data_processing/make_balanced_splits.py \\
      --input-dir data/ --output-dir splits/ \\
      --train-pos 500000 --train-neg 500000 --seed 123
        """,
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory with train.parquet, valid.parquet, test.parquet")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for balanced splits")
    parser.add_argument("--train-pos", type=int, default=DEFAULT_TRAIN_POS,
                        help=f"Positive samples in training set (default: {DEFAULT_TRAIN_POS:,})")
    parser.add_argument("--train-neg", type=int, default=DEFAULT_TRAIN_NEG,
                        help=f"Negative samples in training set (default: {DEFAULT_TRAIN_NEG:,})")
    parser.add_argument("--valid-size", type=int, default=DEFAULT_VALID_SIZE,
                        help=f"Total validation set size (default: {DEFAULT_VALID_SIZE:,})")
    parser.add_argument("--test-size", type=int, default=DEFAULT_TEST_SIZE,
                        help=f"Total test set size (default: {DEFAULT_TEST_SIZE:,})")
    parser.add_argument("--coldstart-frac", type=float, default=DEFAULT_COLDSTART_FRAC,
                        help=f"Fraction of proteins reserved for cold-start (default: {DEFAULT_COLDSTART_FRAC})")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed (default: {DEFAULT_SEED})")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        raise SystemExit(1)

    print("\n" + "=" * 70)
    print("  PISA: Balanced Splits + Cold-Start")
    print("=" * 70)

    # Step 1: Load
    print("\n[1/5] Loading all data...")
    pool = load_all_data(input_dir)

    # Step 2: Cold-start
    print("\n[2/5] Creating cold-start test set...")
    coldstart_df, pool = create_coldstart_set(pool, args.coldstart_frac, args.seed)

    # Step 3: Training
    print("\n[3/5] Creating balanced training set...")
    train_df, pool = create_balanced_split(pool, args.train_pos, args.train_neg, args.seed + 1, "train")

    # Step 4: Validation
    print("\n[4/5] Creating balanced validation set...")
    valid_df, pool = create_balanced_split(pool, args.valid_size // 2, args.valid_size // 2, args.seed + 2, "valid")

    # Step 5: Test
    print("\n[5/5] Creating standard balanced test set...")
    test_df, pool = create_balanced_split(pool, args.test_size // 2, args.test_size // 2, args.seed + 3, "test")

    # Verification
    print("\n" + "=" * 70)
    print("  VERIFICATION")
    print("=" * 70)
    verify_coldstart(train_df, coldstart_df)

    # Summary
    print("\n" + "=" * 70)
    print("  FINAL SPLIT SUMMARY")
    print("=" * 70)
    print_split_summary("train", train_df)
    print_split_summary("valid", valid_df)
    print_split_summary("test", test_df)
    print_split_summary("test_coldstart", coldstart_df)

    # Save
    print(f"\n  Saving to: {output_dir}/")
    output_dir.mkdir(parents=True, exist_ok=True)
    train_df.write_parquet(output_dir / "train.parquet")
    valid_df.write_parquet(output_dir / "valid.parquet")
    test_df.write_parquet(output_dir / "test.parquet")
    coldstart_df.write_parquet(output_dir / "test_coldstart.parquet")

    print("  ✅ All splits saved successfully!")
    for f in sorted(output_dir.glob("*.parquet")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"    {f.name}: {size_mb:.1f} MB")

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
