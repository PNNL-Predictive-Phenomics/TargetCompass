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

### `make_balanced_splits.py` — Create balanced train/valid/test with cold-start

Creates class-balanced splits with a cold-start test set where proteins and compounds are unseen during training.

```bash
python data_processing/make_balanced_splits.py \
    --input-dir <path_to_raw_splits> \
    --output-dir <path_to_output>
```

Options:
| Flag | Default | Description |
|------|---------|-------------|
| `--input-dir` | (required) | Directory with source parquet files |
| `--output-dir` | (required) | Where to write balanced splits |
| `--train-pos` | 1,000,000 | Positive samples in training |
| `--train-neg` | 1,000,000 | Negative samples in training |
| `--valid-size` | 200,000 | Validation set size (balanced) |
| `--test-size` | 200,000 | Test set size (balanced) |
| `--coldstart-frac` | 0.10 | Fraction of proteins for cold-start |
| `--seed` | 42 | Random seed |

## Data Sources

| Source | Type | URL |
|--------|------|-----|
| STITCH v5.0 | Protein–compound interactions | http://stitch.embl.de/ |
| TTD | Therapeutic Target Database | https://db.idrblab.net/ttd/ |
| DUD-E | Decoy compounds (negatives) | https://dude.docking.org/ |
| MUV | Maximum Unbiased Validation (negatives) | https://www.tu-braunschweig.de/pharmchem/forschung/baumann/muv |
