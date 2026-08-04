#!/usr/bin/env python
"""
Prepare BioSNAP data for PISA evaluation.

Subcommands:
    convert   — Convert BioSNAP CSV files to PISA-compatible Parquet format.
    relabel   — Update the `data_src` column in existing Parquet files.

Usage:
    python biosnap/convert_to_parquet.py convert \
        --input-dir biosnap/original \
        --output-dir biosnap/converted

    python biosnap/convert_to_parquet.py relabel \
        --input-dir biosnap/converted \
        --output-dir biosnap/relabeled \
        --new-value BioSNAP
"""

import argparse
from pathlib import Path

import pandas as pd


# --------------------------------------------------------------------------- #
# Convert subcommand
# --------------------------------------------------------------------------- #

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
        "data_src": "BioSNAP",
        "target_type": df["Y"].apply(lambda x: "Positive" if x == 1.0 else "Negative"),
    })

    new_df.to_parquet(output_path, index=False)
    print(f"    → {output_path.name}: {len(new_df):,} rows "
          f"({(new_df['target_type'] == 'Positive').sum():,} pos, "
          f"{(new_df['target_type'] == 'Negative').sum():,} neg)")


def run_convert(args: argparse.Namespace) -> None:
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


# --------------------------------------------------------------------------- #
# Relabel subcommand
# --------------------------------------------------------------------------- #

def run_relabel(args: argparse.Namespace) -> None:
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)

    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {input_dir}")
        raise SystemExit(1)

    output_dir.mkdir(parents=True, exist_ok=True)

    for fname in args.files:
        src = input_dir / fname
        if not src.exists():
            print(f"  WARNING: {fname} not found, skipping.")
            continue

        df = pd.read_parquet(src)

        if "data_src" not in df.columns:
            raise KeyError(f"Column 'data_src' not found in {src}. Columns: {list(df.columns)}")

        before = df["data_src"].unique().tolist()
        df["data_src"] = args.new_value

        dst = output_dir / fname
        df.to_parquet(dst, index=False)
        print(f"  {fname}: {len(df):,} rows | {before} → [{args.new_value}] | saved to {dst}")

    print("\n✓ Done.")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main():
    parser = argparse.ArgumentParser(
        description="Prepare BioSNAP data for PISA evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- convert --
    p_convert = subparsers.add_parser(
        "convert",
        help="Convert BioSNAP CSVs (SMILES, Protein, Y) to PISA Parquet format.",
    )
    p_convert.add_argument("--input-dir", type=str, required=True,
                           help="Directory containing BioSNAP CSV files (train.csv, test.csv, val.csv)")
    p_convert.add_argument("--output-dir", type=str, required=True,
                           help="Output directory for Parquet files")

    # -- relabel --
    p_relabel = subparsers.add_parser(
        "relabel",
        help="Update the data_src column value in Parquet files.",
    )
    p_relabel.add_argument("--input-dir", type=str, required=True,
                           help="Directory with input Parquet files")
    p_relabel.add_argument("--output-dir", type=str, required=True,
                           help="Directory for output Parquet files")
    p_relabel.add_argument("--new-value", type=str, default="BioSNAP",
                           help="New value for the data_src column (default: BioSNAP)")
    p_relabel.add_argument("--files", type=str, nargs="+",
                           default=["test.parquet", "train.parquet", "valid.parquet"],
                           help="Parquet filenames to process")

    args = parser.parse_args()

    if args.command == "convert":
        run_convert(args)
    elif args.command == "relabel":
        run_relabel(args)


if __name__ == "__main__":
    main()
