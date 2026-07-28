#!/usr/bin/env python
"""
Convert BioSNAP CSV files to PISA-compatible Parquet format.

Maps the BioSNAP column schema to the standard PISA format:
    SMILES  → smiles
    Protein → sequence
    Y       → target_type ("Positive" if Y==1, "Negative" if Y==0)
    (adds)  → data_src = "biosnap"

Usage:
    python biosnap/convert_to_parquet.py --input-dir biosnap/original --output-dir biosnap/converted

Input CSVs must have columns: SMILES, Protein, Y
"""

import argparse
import os
from pathlib import Path

import pandas as pd


def convert_file(input_path: Path, output_path: Path) -> None:
    """Convert a single BioSNAP CSV to PISA Parquet format."""
    print(f"  Processing {input_path.name}...")
    df = pd.read_csv(input_path)

    # Validate required columns
    required = {"SMILES", "Protein", "Y"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {input_path.name}: {missing}")

    new_df = pd.DataFrame({
        "smiles": df["SMILES"].astype(str),
        "sequence": df["Protein"].astype(str),
        "data_src": "biosnap",
        "target_type": df["Y"].apply(lambda x: "Positive" if x == 1.0 else "Negative"),
    })

    new_df.to_parquet(output_path, index=False)
    print(f"    → {output_path.name}: {len(new_df):,} rows "
          f"({(new_df['target_type'] == 'Positive').sum():,} pos, "
          f"{(new_df['target_type'] == 'Negative').sum():,} neg)")


def main():
    parser = argparse.ArgumentParser(
        description="Convert BioSNAP CSVs to PISA-compatible Parquet format.",
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory containing BioSNAP CSV files (train.csv, test.csv, val.csv)")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Output directory for Parquet files")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        raise SystemExit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    files = ["train.csv", "test.csv", "val.csv"]
    converted = 0

    for filename in files:
        input_path = input_dir / filename
        if not input_path.exists():
            print(f"  WARNING: {filename} not found, skipping.")
            continue
        output_path = output_dir / filename.replace(".csv", ".parquet")
        convert_file(input_path, output_path)
        converted += 1

    if converted == 0:
        print("ERROR: No CSV files found to convert.")
        raise SystemExit(1)

    print(f"\n✓ Converted {converted} files to {output_dir}/")


if __name__ == "__main__":
    main()
