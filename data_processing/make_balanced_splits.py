"""
Create Balanced Data Splits with Cold-Start Test Set
=====================================================
Strategy: Cold-start FIRST (on full 4.5M dataset), then split remainder.

1. Load all 4.5M pairs
2. Reserve ~10% of proteins for cold-start; collect ALL pairs using
   exclusively those proteins AND exclusively their compounds
3. Remove cold-start entities from the main pool
4. From the remaining pool, create balanced train/valid/test

Output: data/processed/training/scheme_balanced_2026-05-28/

Usage:
    python data_processing/make_balanced_splits.py
"""

import polars as pl
from pathlib import Path
import numpy as np

# --- Configuration ---
INPUT_DIR = Path("data/processed/training/scheme2_2025-07-16")
OUTPUT_DIR = Path("data/processed/training/scheme_balanced_2026-05-28")

TRAIN_POS = 1_000_000
TRAIN_NEG = 1_000_000
VALID_SIZE = 200_000      # 100K + 100K
TEST_SIZE = 200_000       # 100K + 100K

# Cold-start: reserve this fraction of proteins
COLDSTART_PROTEIN_FRAC = 0.10

SEED = 42


def load_all_data(input_dir: Path) -> pl.DataFrame:
    """Load and combine all splits from the input scheme."""
    dfs = []
    for split in ["train", "valid", "test"]:
        path = input_dir / f"{split}.parquet"
        if path.exists():
            df = pl.read_parquet(path)
            dfs.append(df)
            print(f"  Loaded {split}: {df.shape[0]:,} rows")
    combined = pl.concat(dfs)
    print(f"  Combined total: {combined.shape[0]:,} rows")
    return combined


def create_coldstart_set(pool: pl.DataFrame, protein_frac: float, seed: int):
    """
    Ericka's method applied to the FULL dataset:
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

    # Randomly select proteins to reserve
    reserved_proteins = set(rng.choice(all_seqs, size=n_reserve, replace=False))

    # Find compounds that appear ONLY with reserved proteins (never with non-reserved)
    non_reserved_compounds = (
        pool.filter(~pl.col("sequence").is_in(list(reserved_proteins)))
        ["smiles"].unique()
    )
    
    # Exclusive compounds = compounds in reserved protein pairs that DON'T appear elsewhere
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
    ).sample(fraction=1.0, seed=seed)  # shuffle

    # Remaining pool: remove ALL pairs that touch any reserved protein OR exclusive compound
    remaining_pool = pool.filter(
        ~pl.col("sequence").is_in(list(reserved_proteins))
        & ~pl.col("smiles").is_in(exclusive_compounds)
    )

    # Stats
    n_pos = coldstart_df.filter(pl.col("target_type") == "Positive").shape[0]
    n_neg = coldstart_df.filter(pl.col("target_type") == "Negative").shape[0]
    n_seqs = coldstart_df["sequence"].n_unique()
    n_smiles = coldstart_df["smiles"].n_unique()

    print(f"\n  Cold-start test set:")
    print(f"    Total pairs: {coldstart_df.shape[0]:,}")
    if coldstart_df.shape[0] > 0:
        print(f"    Positives: {n_pos:,} ({n_pos/coldstart_df.shape[0]*100:.1f}%)")
        print(f"    Negatives: {n_neg:,} ({n_neg/coldstart_df.shape[0]*100:.1f}%)")
    print(f"    Unique proteins: {n_seqs:,}")
    print(f"    Unique compounds: {n_smiles:,}")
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
    print("\n" + "=" * 70)
    print("  PISA: Balanced Splits + Cold-Start (full-dataset anti-join)")
    print("=" * 70)

    # --- Step 1: Load ---
    print("\n[1/5] Loading all data...")
    pool = load_all_data(INPUT_DIR)

    # --- Step 2: Cold-start FIRST on full dataset ---
    print("\n[2/5] Creating cold-start test set (reserve 10% of proteins)...")
    coldstart_df, pool = create_coldstart_set(pool, COLDSTART_PROTEIN_FRAC, SEED)

    # --- Step 3: Balanced training ---
    print("\n[3/5] Creating balanced training set...")
    train_df, pool = create_balanced_split(pool, TRAIN_POS, TRAIN_NEG, SEED + 1, "train")

    # --- Step 4: Balanced validation ---
    print("\n[4/5] Creating balanced validation set...")
    valid_df, pool = create_balanced_split(pool, VALID_SIZE // 2, VALID_SIZE // 2, SEED + 2, "valid")

    # --- Step 5: Balanced test ---
    print("\n[5/5] Creating standard balanced test set...")
    test_df, pool = create_balanced_split(pool, TEST_SIZE // 2, TEST_SIZE // 2, SEED + 3, "test")

    # --- Verification ---
    print("\n" + "=" * 70)
    print("  VERIFICATION")
    print("=" * 70)
    verify_coldstart(train_df, coldstart_df)

    # --- Summary ---
    print("\n" + "=" * 70)
    print("  FINAL SPLIT SUMMARY")
    print("=" * 70)
    print_split_summary("train", train_df)
    print_split_summary("valid", valid_df)
    print_split_summary("test", test_df)
    print_split_summary("test_coldstart", coldstart_df)

    # --- Source distribution ---
    print("\n  SOURCE DISTRIBUTION PER SPLIT:")
    for name, df in [("train", train_df), ("valid", valid_df), ("test", test_df), ("test_coldstart", coldstart_df)]:
        print(f"\n    {name}:")
        src_counts = df["data_src"].value_counts().sort("count", descending=True)
        for row in src_counts.iter_rows(named=True):
            pct = row["count"] / df.shape[0] * 100
            print(f"      {row['data_src']:>20s}: {row['count']:>10,} ({pct:.1f}%)")

    # --- Save ---
    print(f"\n  Saving to: {OUTPUT_DIR}/")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_df.write_parquet(OUTPUT_DIR / "train.parquet")
    valid_df.write_parquet(OUTPUT_DIR / "valid.parquet")
    test_df.write_parquet(OUTPUT_DIR / "test.parquet")
    coldstart_df.write_parquet(OUTPUT_DIR / "test_coldstart.parquet")

    print("  ✅ All splits saved successfully!")
    print(f"\n  Files:")
    for f in sorted(OUTPUT_DIR.glob("*.parquet")):
        size_mb = f.stat().st_size / (1024 * 1024)
        print(f"    {f.name}: {size_mb:.1f} MB")

    print("\n" + "=" * 70)
    print("  DONE")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
