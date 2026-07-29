# Data Processing

Scripts for analyzing and splitting PISA training data.

## Prerequisites

- Training data in **Parquet format** with columns: `smiles`, `sequence`, `target_type`, `data_src`
- Training data is derived from public sources (STITCH, TTD, DUD-E, MUV) and is **not included** in this repository due to size

## Scripts

### `dataset_stats.py` — Compute split statistics

```bash
python data_processing/dataset_stats.py --data-dir <path_to_splits>
```

Options:
| Flag | Default | Description |
|------|---------|-------------|
| `--data-dir` | (required) | Directory with `train.parquet`, `valid.parquet`, `test.parquet` |
| `--splits` | `train valid test` | Which splits to analyze |

### `make_coldstart_test.py` — Generate cold-start (overlap-minimized) test set

Creates a stringent cold-start evaluation set using a **double anti-join**: starting from an existing test set, it removes any pairs whose protein sequence OR compound SMILES appears in the training data. The surviving rows contain only pairs where *both* the protein and the compound are entirely unseen during training — approximating a true deployment scenario.

This approach imposes **no artificial size constraints**; the cold-start set size is determined entirely by the natural overlap between train and test.

```bash
python data_processing/make_coldstart_test.py \
    --train data/processed/training/scheme2_2025-07-16/train.parquet \
    --test  data/processed/training/scheme2_2025-07-16/test.parquet \
    --output data/processed/training/scheme2_2025-07-16/test_coldstart.parquet
```

Options:
| Flag | Default | Description |
|------|---------|-------------|
| `--train` | (required) | Path to training set Parquet file |
| `--test` | (required) | Path to test set Parquet file |
| `--output` | `<test_dir>/test_coldstart.parquet` | Output path for cold-start Parquet |

The script prints before/after row counts, unique entity counts, class balance, retention rate, and verifies zero overlap in both modalities.

## Data Sources

| Source | Type | URL |
|--------|------|-----|
| STITCH v5.0 | Protein–compound interactions | http://stitch.embl.de/ |
| TTD | Therapeutic Target Database | https://db.idrblab.net/ttd/ |
| DUD-E | Decoy compounds (negatives) | https://dude.docking.org/ |
| MUV | Maximum Unbiased Validation (negatives) | https://www.tu-braunschweig.de/pharmchem/forschung/baumann/muv |
