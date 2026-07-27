# PISA Local Inference

Run protein–small molecule interaction predictions locally on Apple Silicon (M-series) Macs.

## Quick Start

```bash
# 1. Activate the environment
conda activate pisa

# 2. Run a single prediction
python inference.py \
    --smiles "CC(=O)Oc1ccccc1C(=O)O" \
    --sequence "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGYGSGCRGCG"

# 3. Run batch predictions from a CSV file
python inference.py --input examples/example_batch.csv --output predictions.csv
```

## Usage Modes

### Single Pair

Predict whether one compound interacts with one protein:

```bash
python inference.py --smiles "<SMILES_STRING>" --sequence "<PROTEIN_SEQUENCE>"
```

Optionally save the result to a CSV:

```bash
python inference.py --smiles "CC(=O)Oc1ccccc1C(=O)O" --sequence "MLARAL..." --output result.csv
```

### Batch Mode

Predict interactions for many pairs at once. Input can be CSV or Parquet:

```bash
python inference.py --input my_data.csv --output predictions.csv
```

**Required input columns:** `smiles`, `sequence`  
**Optional columns:** anything else (e.g., `compound_name`, `protein_name`) — they pass through to the output.

**Output columns added:** `pisa_score` (0–1 probability), `prediction` (INTERACTS / NO INTERACTION)

## Input File Format

Your CSV should look like this:

| compound_name | protein_name | smiles | sequence |
|---|---|---|---|
| Aspirin | COX-2 | CC(=O)Oc1ccccc1C(=O)O | MLARALLLCAV... |
| Imatinib | ABL1 | Cc1ccc(cc1Nc1nccc... | MGCILTLICAP... |

See `examples/example_batch.csv` for a complete 10-pair example.

## Model Checkpoints

Two trained checkpoints are available:

| Alias | Description | Path |
|---|---|---|
| `hard_label` (default) | Trained with hard labels (1.0/0.0) | `model_checkpoints/hard_label/best_model.ckpt` |
| `soft_label_09` | Trained with soft labels (0.9 for inferred positives) | `model_checkpoints/soft_label_09/best_model.ckpt` |

Switch checkpoints with `--checkpoint`:

```bash
python inference.py --input data.csv --checkpoint soft_label_09
python inference.py --input data.csv --checkpoint /absolute/path/to/model.ckpt
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--smiles` | — | SMILES string (single-pair mode) |
| `--sequence` | — | Protein sequence (required with `--smiles`) |
| `--input` | — | Path to input CSV/Parquet (batch mode) |
| `--output` | `predictions.csv` | Output CSV path |
| `--checkpoint` | `hard_label` | Checkpoint alias or path |
| `--batch_size` | `4` | Pairs per batch (lower = less memory) |
| `--device` | auto | Force `mps`, `cuda`, or `cpu` |

## Device Priority

The script auto-selects the best available device:
1. **MPS** — Apple Silicon GPU (M1/M2/M3/M4/M5)
2. **CUDA** — NVIDIA GPU (if available)
3. **CPU** — Fallback (slower)

## Tips

- **Memory:** The model is ~3.5 GB. It fits comfortably in Apple Silicon unified memory.
- **Batch size:** Default of 4 is conservative. You can try `--batch_size 8` if you have plenty of RAM.
- **Sequence length:** Proteins are truncated to 1024 amino acids max. Longer sequences will be clipped.
- **First run:** The first run downloads ESM-2 and ChemBERTa from HuggingFace (~2.5 GB). Subsequent runs use the cache.

---

## HPC Inference (H100)

For large-scale inference (tens of thousands of pairs), use the HPC script instead.

### Quick Start

```bash
# On the HPC login node:
cd /qfs/projects/pisa/pisa
sbatch inference/run_inference_hpc.sh
```

That's it! Defaults will:
- Score the OHSU compounds × human proteome dataset (~90K pairs)
- Use the best hard-label checkpoint
- Output to `/vast/projects/pisa/results/ohsu_inference_results.parquet`

### Custom Runs

Override any parameter via `--export`:

```bash
# Different input file
sbatch --export=ALL,INPUT_PATH=/path/to/my_data.parquet,OUTPUT_PATH=/vast/projects/pisa/results/my_results.parquet inference/run_inference_hpc.sh

# Larger batch size (H100 has 80GB VRAM)
sbatch --export=ALL,BATCH_SIZE=64 inference/run_inference_hpc.sh
```

### HPC Script Details

| File | Purpose |
|---|---|
| `inference_hpc.py` | Python inference script (CUDA, no MLflow) |
| `run_inference_hpc.sh` | SLURM sbatch wrapper |

### Default Configuration

| Parameter | Default |
|---|---|
| Partition | `h100_shared` |
| GPUs | 1 |
| Time limit | 1 hour |
| Batch size | 32 |
| Checkpoint | `/vast/projects/pisa/pisa/mlruns/.../best_model.ckpt` |
| Input | `/qfs/projects/pisa/pisa/data/processed/proteomes/ohsu_compounds_human_proteome_minimal_with_probs.parquet` |
| Output | `/vast/projects/pisa/results/ohsu_inference_results.parquet` |

### Input Requirements

Your parquet file must have these columns:
- `smiles` — compound SMILES string
- `sequence` — protein amino acid sequence

Any other columns (e.g., `Entry`, `Gene Names`, `probs`) are **preserved** in the output unchanged. The script adds:
- `pisa_score` — interaction probability (0–1)
- `pisa_prediction` — "INTERACTS" or "NO INTERACTION"

### Expected Performance

| Dataset Size | H100 (batch=32) | H100 (batch=64) |
|---|---|---|
| 20,000 pairs | ~5 min | ~3 min |
| 90,000 pairs | ~15–20 min | ~10 min |

### Logs

SLURM output goes to:
- `logs/inference_<jobid>.txt` — stdout
- `logs/inference_err_<jobid>.txt` — stderr
