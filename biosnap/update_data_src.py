#!/usr/bin/env python
"""
Update the `data_src` column in Parquet files.

Useful for relabeling filtered BioSNAP datasets after processing
(e.g., changing "stitch_direct" → "bioSNAP").

Usage:
    python biosnap/update_data_src.py \
        --input-dir biosnap/converted_filtered \
        --output-dir biosnap/converted_relabeled \
        --new-value bioSNAP
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    parser = argparse.ArgumentParser(
        description="Update the data_src column value in Parquet files.",
    )
    parser.add_argument("--input-dir", type=str, required=True,
                        help="Directory with input Parquet files")
    parser.add_argument("--output-dir", type=str, required=True,
                        help="Directory for output Parquet files")
    parser.add_argument("--new-value", type=str, default="bioSNAP",
                        help="New value for the data_src column (default: bioSNAP)")
    parser.add_argument("--files", type=str, nargs="+",
                        default=["test.parquet", "train.parquet", "valid.parquet"],
                        help="Parquet filenames to process")
    args = parser.parse_args()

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


if __name__ == "__main__":
    main()
