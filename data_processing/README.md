# Data Processing Scripts

Scripts for dataset analysis, splitting, and balancing — separate from model training code.

## Contents

| Script | Purpose |
|--------|---------|
| `dataset_stats.py` | Compute statistics on training data (class balance, source breakdown) |
| `make_balanced_splits.py` | Create balanced train/valid/test/cold-start splits |

## Usage

All scripts are designed to run locally and read from `data/processed/training/`.

```bash
# Example: Get dataset statistics
python data_processing/dataset_stats.py

# Example: Create balanced splits
python data_processing/make_balanced_splits.py
```
