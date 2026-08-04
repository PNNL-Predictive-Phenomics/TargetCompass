#!/usr/bin/env python
"""
Canonicalize SMILES Strings via RDKit
======================================

Converts all SMILES in a dataset to RDKit canonical form, ensuring consistent
chemical representations across heterogeneous data sources.

Method:
    1. Parse each SMILES with RDKit ``Chem.MolFromSmiles``.
    2. Re-serialize with ``Chem.MolToSmiles(mol, canonical=True)``.
    3. Rows where RDKit cannot parse the SMILES are optionally dropped or
       written to a separate file.

Usage:
    python data_processing/canonicalize_smiles.py \
        --input data/raw/stitch_pairs.parquet \
        --output data/processed/stitch_pairs_canonical.parquet

    # CSV input, custom column name
    python data_processing/canonicalize_smiles.py \
        --input data/raw/dude_pairs.csv \
        --output data/processed/dude_canonical.csv \
        --smiles-col SMILES

    # Save unparseable rows
    python data_processing/canonicalize_smiles.py \
        --input data/raw/all_pairs.parquet \
        --output data/processed/all_canonical.parquet \
        --failed data/processed/all_failed.parquet

Required columns: a SMILES column (default: "smiles")
"""

import argparse
import logging
from pathlib import Path

import polars as pl

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# RDKit import — required dependency
try:
    from rdkit import Chem
    from rdkit import RDLogger

    # Suppress RDKit warnings (noisy for large datasets)
    RDLogger.DisableLog("rdApp.*")
except ImportError:
    raise ImportError(
        "RDKit is required for SMILES canonicalization.\n"
        "Install via: conda install -c conda-forge rdkit\n"
        "         or: pip install rdkit"
    )


def canonicalize_smiles(smiles: str) -> str | None:
    """
    Convert a SMILES string to RDKit canonical form.

    Args:
        smiles: Input SMILES string.

    Returns:
        Canonical SMILES string, or None if RDKit cannot parse the input.
    """
    if smiles is None or not isinstance(smiles, str) or smiles.strip() == "":
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True)


def canonicalize_dataframe(
    df: pl.DataFrame,
    smiles_col: str = "smiles",
    output_col: str = "smiles",
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """
    Canonicalize all SMILES in a Polars DataFrame.

    Args:
        df: Input DataFrame with a SMILES column.
        smiles_col: Name of the column containing SMILES strings.
        output_col: Name of the output column (defaults to overwriting input).

    Returns:
        Tuple of (canonical_df, failed_df) where failed_df contains rows that
        could not be parsed by RDKit.
    """
    n_input = df.shape[0]
    logger.info(f"Canonicalizing {n_input:,} SMILES (column: '{smiles_col}')")

    # Apply canonicalization
    canonical_series = df[smiles_col].map_elements(
        canonicalize_smiles, return_dtype=pl.String
    )

    df = df.with_columns(canonical_series.alias("_canonical_smiles"))

    # Split into success/failure
    failed_mask = pl.col("_canonical_smiles").is_null()
    failed_df = df.filter(failed_mask).drop("_canonical_smiles")
    success_df = df.filter(~failed_mask)

    # Replace original column with canonical version
    success_df = success_df.with_columns(
        pl.col("_canonical_smiles").alias(output_col)
    ).drop("_canonical_smiles")

    # If input and output columns differ, keep original too
    if smiles_col != output_col and smiles_col in success_df.columns:
        pass  # both columns retained

    n_success = success_df.shape[0]
    n_failed = failed_df.shape[0]

    logger.info(f"  Parsed successfully: {n_success:,} ({n_success / max(1, n_input) * 100:.1f}%)")
    if n_failed > 0:
        logger.warning(f"  Failed to parse:    {n_failed:,} ({n_failed / max(1, n_input) * 100:.1f}%)")

    return success_df, failed_df


def read_file(path: Path) -> pl.DataFrame:
    """Read CSV or Parquet based on extension."""
    ext = path.suffix.lower()
    if ext == ".parquet":
        return pl.read_parquet(path)
    elif ext == ".csv":
        return pl.read_csv(path)
    elif ext == ".tsv":
        return pl.read_csv(path, separator="\t")
    else:
        raise ValueError(f"Unsupported format: {ext}. Use .parquet, .csv, or .tsv")


def write_file(df: pl.DataFrame, path: Path) -> None:
    """Write CSV or Parquet based on extension."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    if ext == ".parquet":
        df.write_parquet(path)
    elif ext == ".csv":
        df.write_csv(path)
    elif ext == ".tsv":
        df.write_csv(path, separator="\t")
    else:
        raise ValueError(f"Unsupported format: {ext}. Use .parquet, .csv, or .tsv")


def main():
    parser = argparse.ArgumentParser(
        description="Canonicalize SMILES strings in a dataset using RDKit.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python data_processing/canonicalize_smiles.py \\
      --input data/raw/stitch_direct.parquet \\
      --output data/processed/stitch_canonical.parquet

  python data_processing/canonicalize_smiles.py \\
      --input data/raw/dude.csv --smiles-col SMILES \\
      --output data/processed/dude_canonical.csv \\
      --failed data/processed/dude_failed.csv
        """,
    )
    parser.add_argument("--input", type=str, required=True,
                        help="Input file path (CSV, TSV, or Parquet)")
    parser.add_argument("--output", type=str, required=True,
                        help="Output file path for canonicalized data")
    parser.add_argument("--smiles-col", type=str, default="smiles",
                        help="Name of the SMILES column (default: 'smiles')")
    parser.add_argument("--failed", type=str, default=None,
                        help="Optional output path for rows with unparseable SMILES")

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    print(f"\n{'='*60}")
    print(f"  SMILES Canonicalization (RDKit)")
    print(f"{'='*60}")
    print(f"  Input:      {input_path}")
    print(f"  Output:     {output_path}")
    print(f"  Column:     {args.smiles_col}")
    print()

    # Read
    df = read_file(input_path)
    print(f"  Loaded {df.shape[0]:,} rows, {df.shape[1]} columns")

    if args.smiles_col not in df.columns:
        raise ValueError(
            f"Column '{args.smiles_col}' not found. "
            f"Available: {df.columns}"
        )

    # Canonicalize
    success_df, failed_df = canonicalize_dataframe(df, smiles_col=args.smiles_col)

    # Write output
    write_file(success_df, output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"\n  ✓ Saved: {output_path} ({size_mb:.1f} MB, {success_df.shape[0]:,} rows)")

    # Write failures if requested
    if args.failed and failed_df.shape[0] > 0:
        failed_path = Path(args.failed)
        write_file(failed_df, failed_path)
        print(f"  ✓ Failed rows saved: {failed_path} ({failed_df.shape[0]:,} rows)")
    elif failed_df.shape[0] > 0:
        print(f"  ⚠ {failed_df.shape[0]:,} rows dropped (unparseable). Use --failed to save them.")

    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
