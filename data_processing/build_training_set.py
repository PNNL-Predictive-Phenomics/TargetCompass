#!/usr/bin/env python
"""
Build PISA Training Set
========================

End-to-end pipeline for assembling, splitting, and filtering the PISA training
data from multiple heterogeneous sources.

Pipeline stages:
    1. **Harmonize** — Load source files, rename columns to (smiles, sequence,
       data_src, target_type), and concatenate.
    2. **Deduplicate** — Remove duplicate (smiles, sequence) pairs.
    3. **Split** — Cold-start train/val/test splitting via grouped sampling
       (Scheme 2) that minimizes entity overlap between splits.
    4. **Filter** — Remove sequences > max_seq_len amino acids and SMILES >
       max_smiles_tokens (ChemBERTa tokenizer tokens).

Assumptions:
    - Input files have already been SMILES-canonicalized (see canonicalize_smiles.py).
    - Each input file is a Parquet or CSV with at minimum a ``smiles`` and
      ``sequence`` column.

Usage:
    # Minimal: provide a manifest of source files
    python data_processing/build_training_set.py \
        --manifest data/manifest.yaml \
        --output-dir data/splits/

    # Or directly pass pre-concatenated data
    python data_processing/build_training_set.py \
        --input data/all_pairs_canonical.parquet \
        --output-dir data/splits/

Manifest YAML format:
    sources:
      - path: data/processed/stitch_direct_canonical.parquet
        data_src: "STITCH (Direct)"
        target_type: Positive
      - path: data/processed/stitch_inferred_canonical.parquet
        data_src: "STITCH (Inferred)"
        target_type: Positive
      - path: data/processed/ttd_canonical.csv
        data_src: TTD
        target_type: Positive
      - path: data/processed/dude_canonical.csv
        data_src: DUD-E
        target_type: Negative
        smiles_col: SMILES
        sequence_col: "PDB sequence"
      - path: data/processed/muv_canonical.csv
        data_src: MUV
        target_type: Negative
      - path: data/processed/docking_canonical.parquet
        data_src: Docking
        target_type: Negative

Required output columns: smiles, sequence, data_src, target_type
"""

import argparse
import logging
import os
from pathlib import Path

import polars as pl

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Reproducibility seed (matches original experiments)
DEFAULT_SEED = 39201212014

# Default filtering thresholds
DEFAULT_MAX_SEQ_LEN = 1024
DEFAULT_MAX_SMILES_TOKENS = 512
DEFAULT_CHEM_MODEL = "seyonec/ChemBERTa-zinc-base-v1"


# =============================================================================
# Data loading & harmonization
# =============================================================================


def load_manifest(manifest_path: Path) -> pl.DataFrame:
    """Load and harmonize data from a YAML manifest of sources."""
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML is required for manifest loading: pip install pyyaml")

    with open(manifest_path) as f:
        manifest = yaml.safe_load(f)

    frames = []
    for source in manifest["sources"]:
        src_path = Path(source["path"])
        if not src_path.is_absolute():
            src_path = manifest_path.parent / src_path

        logger.info(f"  Loading: {src_path} ({source['data_src']})")
        df = _read_file(src_path)

        # Rename columns if needed
        smiles_col = source.get("smiles_col", "smiles")
        sequence_col = source.get("sequence_col", "sequence")

        rename_map = {}
        if smiles_col != "smiles":
            rename_map[smiles_col] = "smiles"
        if sequence_col != "sequence":
            rename_map[sequence_col] = "sequence"
        if rename_map:
            df = df.rename(rename_map)

        # Add metadata columns
        df = df.with_columns(
            pl.lit(source["data_src"]).alias("data_src"),
            pl.lit(source["target_type"]).alias("target_type"),
        )

        # Select only the required columns
        df = df.select(["smiles", "sequence", "data_src", "target_type"])
        frames.append(df)

    full_df = pl.concat(frames)
    logger.info(f"  Total rows after concatenation: {full_df.shape[0]:,}")
    return full_df


def _read_file(path: Path) -> pl.DataFrame:
    """Read CSV or Parquet based on extension."""
    ext = path.suffix.lower()
    if ext == ".parquet":
        return pl.read_parquet(path)
    elif ext == ".csv":
        return pl.read_csv(path)
    elif ext == ".tsv":
        return pl.read_csv(path, separator="\t")
    else:
        raise ValueError(f"Unsupported format: {ext}")


# =============================================================================
# Deduplication
# =============================================================================


def deduplicate(df: pl.DataFrame) -> pl.DataFrame:
    """Remove duplicate (smiles, sequence) pairs, keeping first occurrence."""
    n_before = df.shape[0]

    # Drop nulls
    df = df.filter(pl.col("sequence").is_not_null(), pl.col("smiles").is_not_null())

    # Unique on the pair
    df = df.unique(["smiles", "sequence"])

    n_after = df.shape[0]
    logger.info(f"  Deduplication: {n_before:,} → {n_after:,} ({n_before - n_after:,} removed)")
    return df


# =============================================================================
# Cold-start splitting (Scheme 2)
# =============================================================================


def split_coldstart(
    full_df: pl.DataFrame,
    test_prop: float = 0.10,
    val_prop: float = 0.50,
    step: float = 0.005,
    seed: int = DEFAULT_SEED,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Split data into train/val/test using grouped cold-start sampling (Scheme 2).

    The method alternately samples unique entities (sequences, then SMILES) and
    moves all associated pairs to the held-out set. This naturally produces
    splits with minimal entity overlap.

    Args:
        full_df: Full deduplicated DataFrame.
        test_prop: Target proportion of data for test set.
        val_prop: Proportion of initial held-out set to use as validation
                  (remainder is final test).
        step: Fraction of unique entities to sample per iteration.
        seed: Random seed for reproducibility.

    Returns:
        (train_df, val_df, test_df)
    """
    pl.set_random_seed(seed)
    logger.info(f"  Splitting (seed={seed}, test_prop={test_prop}, step={step})")

    train_df, heldout_df = _split_scheme2(full_df, prop=test_prop, step=step)

    # Further split held-out into test and validation
    test_df, val_df = _split_scheme2(heldout_df, prop=val_prop, step=0.05)

    logger.info(f"  Split sizes: train={train_df.shape[0]:,}  val={val_df.shape[0]:,}  test={test_df.shape[0]:,}")
    return train_df, val_df, test_df


def _split_scheme2(
    full_df: pl.DataFrame,
    prop: float = 0.10,
    step: float = 0.005,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Core splitting loop: alternately sample unique sequences and compounds,
    pulling their associated pairs into the held-out set until target proportion
    is reached.

    Returns:
        (remaining_df, sampled_df)
    """
    train_df = full_df.clone()
    test_df = full_df.clear()

    which_modality = 1
    target_rows = int(full_df.shape[0] * prop)

    while test_df.shape[0] < target_rows:
        colname = "smiles" if which_modality == 1 else "sequence"
        which_modality *= -1

        n_unique = train_df[colname].unique().shape[0]
        n_sample = max(int(n_unique * step), 1)
        items = train_df[colname].unique().sample(n_sample)

        cur_df = train_df.filter(pl.col(colname).is_in(items))

        test_df = pl.concat([test_df, cur_df]).unique()

        train_df = train_df.join(cur_df, how="anti", on=colname)

    return train_df, test_df


# =============================================================================
# Length filtering
# =============================================================================


def filter_sequence_length(df: pl.DataFrame, max_len: int = DEFAULT_MAX_SEQ_LEN) -> pl.DataFrame:
    """Remove rows with protein sequences exceeding max_len amino acids."""
    n_before = df.shape[0]
    df = (
        df
        .with_columns(
            pl.col("sequence").str.len_chars().alias("_seq_len")
        )
        .filter(pl.col("_seq_len") <= max_len)
        .drop("_seq_len")
    )
    n_after = df.shape[0]
    logger.info(f"  Sequence filter (≤{max_len} aa): {n_before:,} → {n_after:,}")
    return df


def filter_smiles_tokens(
    df: pl.DataFrame,
    max_tokens: int = DEFAULT_MAX_SMILES_TOKENS,
    chem_model: str = DEFAULT_CHEM_MODEL,
) -> pl.DataFrame:
    """Remove rows with SMILES exceeding max_tokens after ChemBERTa tokenization."""
    from transformers import AutoTokenizer

    logger.info(f"  Tokenizing SMILES with {chem_model} (max {max_tokens} tokens)...")
    tokenizer = AutoTokenizer.from_pretrained(chem_model)

    smiles_list = df["smiles"].to_list()
    tokens_out = tokenizer(smiles_list, add_special_tokens=True)
    keep_mask = [len(ids) <= max_tokens for ids in tokens_out["input_ids"]]

    n_before = df.shape[0]
    df = df.filter(keep_mask)
    n_after = df.shape[0]
    logger.info(f"  SMILES token filter (≤{max_tokens}): {n_before:,} → {n_after:,}")
    return df


# =============================================================================
# Main
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Build PISA training set: harmonize, dedup, split, filter.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Pipeline stages:
  1. Load sources (via --manifest or --input)
  2. Deduplicate on (smiles, sequence) pairs
  3. Cold-start split into train/val/test
  4. Filter: sequences ≤ 1024 aa, SMILES ≤ 512 ChemBERTa tokens

Examples:
  python data_processing/build_training_set.py \\
      --manifest data/manifest.yaml \\
      --output-dir data/splits/

  python data_processing/build_training_set.py \\
      --input data/all_pairs.parquet \\
      --output-dir data/splits/ \\
      --max-seq-len 1024 --max-smiles-tokens 512
        """,
    )

    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--manifest", type=str,
                             help="Path to YAML manifest listing source files")
    input_group.add_argument("--input", type=str,
                             help="Path to pre-concatenated Parquet/CSV with smiles, sequence, data_src, target_type")

    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory to write train.parquet, valid.parquet, test.parquet")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED,
                        help=f"Random seed for splitting (default: {DEFAULT_SEED})")
    parser.add_argument("--test-prop", type=float, default=0.10,
                        help="Target test set proportion (default: 0.10)")
    parser.add_argument("--max-seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN,
                        help=f"Max protein sequence length in amino acids (default: {DEFAULT_MAX_SEQ_LEN})")
    parser.add_argument("--max-smiles-tokens", type=int, default=DEFAULT_MAX_SMILES_TOKENS,
                        help=f"Max SMILES length in ChemBERTa tokens (default: {DEFAULT_MAX_SMILES_TOKENS})")
    parser.add_argument("--skip-filter", action="store_true",
                        help="Skip length filtering (split only)")

    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  PISA Training Set Builder")
    print(f"{'='*60}\n")

    # Stage 1: Load
    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        logger.info("Stage 1: Loading from manifest...")
        full_df = load_manifest(manifest_path)
    else:
        input_path = Path(args.input)
        if not input_path.exists():
            raise FileNotFoundError(f"Input not found: {input_path}")
        logger.info("Stage 1: Loading pre-concatenated input...")
        full_df = _read_file(input_path)

    print(f"  Total pairs loaded: {full_df.shape[0]:,}")
    print(f"  Unique sequences:   {full_df['sequence'].n_unique():,}")
    print(f"  Unique compounds:   {full_df['smiles'].n_unique():,}")
    print()

    # Stage 2: Deduplicate
    logger.info("Stage 2: Deduplication...")
    full_df = deduplicate(full_df)
    print()

    # Stage 3: Split
    logger.info("Stage 3: Cold-start splitting...")
    train_df, val_df, test_df = split_coldstart(
        full_df, test_prop=args.test_prop, seed=args.seed
    )
    print()

    # Stage 4: Filter
    if not args.skip_filter:
        logger.info("Stage 4: Length filtering...")
        for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
            df = filter_sequence_length(df, max_len=args.max_seq_len)
            df = filter_smiles_tokens(df, max_tokens=args.max_smiles_tokens)
            if name == "train":
                train_df = df
            elif name == "val":
                val_df = df
            else:
                test_df = df
        print()

    # Write outputs
    for name, df in [("train", train_df), ("valid", val_df), ("test", test_df)]:
        out_path = output_dir / f"{name}.parquet"
        df.write_parquet(out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  ✓ {name}: {out_path} ({df.shape[0]:,} rows, {size_mb:.1f} MB)")

    # Summary
    print(f"\n{'─'*60}")
    print(f"  Summary:")
    print(f"    Train: {train_df.shape[0]:,} pairs")
    print(f"    Valid: {val_df.shape[0]:,} pairs")
    print(f"    Test:  {test_df.shape[0]:,} pairs")
    print(f"    Seed:  {args.seed}")
    if not args.skip_filter:
        print(f"    Max sequence length: {args.max_seq_len} aa")
        print(f"    Max SMILES tokens:   {args.max_smiles_tokens}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
