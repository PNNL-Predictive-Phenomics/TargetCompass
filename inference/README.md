# PISA Inference

Predict protein–small molecule interactions using a trained PISA model.

## Prerequisites

1. **Install the package** (from repo root):
   ```bash
   pip install -e .
   ```

2. **Download model weights** from PNNL DataHub:
   ```bash
   # Download from: https://data.pnnl.gov (TODO: update with exact dataset URL)
   # Place the checkpoint file at:
   mkdir -p weights/
   mv best_model.ckpt weights/
   ```

   On first run, ESM-2 and ChemBERTa base models are automatically downloaded
   from HuggingFace Hub and cached locally (~2.5 GB total).

## Quick Start

```bash
# Single prediction
python inference/inference.py \
    --smiles "CC(=O)Oc1ccccc1C(=O)O" \
    --sequence "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGYGSGCRGCG"

# Batch prediction from CSV
python inference/inference.py \
    --input inference/examples/example_batch.csv \
    --output predictions.csv
```

## Usage

### Single Pair

```bash
python inference/inference.py --smiles "<SMILES>" --sequence "<PROTEIN_SEQUENCE>"
```

### Batch Mode

Input file must be CSV or Parquet with columns: `smiles`, `sequence`.

```bash
python inference/inference.py --input my_data.csv --output results.csv
```

Any additional columns in the input are preserved in the output.

### Options

| Flag | Default | Description |
|------|---------|-------------|
| `--checkpoint` | `weights/best_model.ckpt` | Path to model checkpoint |
| `--batch_size` | 4 | Pairs per batch (increase for GPU) |
| `--device` | auto | Force `mps`, `cuda`, or `cpu` |
| `--output` | `predictions.csv` | Output file path |

## Input Format

CSV or Parquet with at minimum:

| Column | Type | Description |
|--------|------|-------------|
| `smiles` | str | Compound SMILES string |
| `sequence` | str | Protein amino acid sequence |

See `examples/example_batch.csv` for a sample.

## Output Format

The output CSV contains all input columns plus:

| Column | Type | Description |
|--------|------|-------------|
| `pisa_score` | float | Interaction probability (0–1) |
| `prediction` | str | `INTERACTS` (≥0.5) or `NO INTERACTION` (<0.5) |

## Device Support

The script automatically selects the best available device:
- **Apple Silicon (MPS)** — M-series Macs
- **CUDA** — NVIDIA GPUs
- **CPU** — fallback (slow for large batches)

Override with `--device cpu` if needed.
