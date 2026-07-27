#!/usr/bin/env python3
"""
Convert CSV files to Parquet format with the required columns:
- smiles: SMILES notation
- sequence: Protein sequence
- data_src: Constant "biosnap"
- target_type: "Positive" for Y=1, "Negative" for Y=0
"""

import pandas as pd
import os

# Input and output directories
input_dir = "original"
output_dir = "converted"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# Files to convert
files = ["train.csv", "test.csv", "val.csv"]

for file in files:
    input_path = os.path.join(input_dir, file)
    output_path = os.path.join(output_dir, file.replace(".csv", ".parquet"))
    
    print(f"Processing {input_path}...")
    
    # Read CSV
    df = pd.read_csv(input_path)
    
    # Create new dataframe with required columns
    new_df = pd.DataFrame({
        "smiles": df["SMILES"].astype(str),
        "sequence": df["Protein"].astype(str),
        "data_src": "biosnap",
        "target_type": df["Y"].apply(lambda x: "Positive" if x == 1.0 else "Negative")
    })
    
    # Save as parquet
    new_df.to_parquet(output_path, index=False)
    
    print(f"  Saved to {output_path}")
    print(f"  Rows: {len(new_df)}")
    print(f"  Columns: {list(new_df.columns)}")
    print()

print("Conversion complete!")
