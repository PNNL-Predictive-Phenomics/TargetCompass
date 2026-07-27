"""Update the `data_src` column to "bioSNAP" in the filtered parquet files.

Reads from: converted_stitch_direct_filtered/{test,train,valid}.parquet
Writes to:  converted_stitch_direct_filtered_biosnap/{test,train,valid}.parquet
"""

from pathlib import Path

import pandas as pd

SRC_DIR = Path("/Users/abdullah.shouaib/workspace/pisa/biosnap/converted_stitch_direct_filtered")
DST_DIR = Path("/Users/abdullah.shouaib/workspace/pisa/biosnap/converted_stitch_direct_filtered_biosnap")
FILES = ["test.parquet", "train.parquet", "valid.parquet"]
NEW_VALUE = "bioSNAP"

DST_DIR.mkdir(parents=True, exist_ok=True)

for fname in FILES:
    src = SRC_DIR / fname
    dst = DST_DIR / fname

    df = pd.read_parquet(src)

    if "data_src" not in df.columns:
        raise KeyError(f"Column 'data_src' not found in {src}. Columns: {list(df.columns)}")

    before = df["data_src"].unique().tolist()
    df["data_src"] = NEW_VALUE
    after = df["data_src"].unique().tolist()

    df.to_parquet(dst, index=False)

    print(f"{fname}: rows={len(df)}  before={before}  after={after}  -> {dst}")

print("Done.")
