# PISA — Protein Interaction with Small molecule Agent

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-TBD-lightgrey.svg)]()

**PISA** is a deep learning model for **protein–small molecule interaction prediction** designed to support **target deconvolution** in drug discovery. Given a protein amino acid sequence and a compound SMILES string, PISA predicts whether the pair interacts (binary classification).

## Key Results

| Metric | Value |
|--------|-------|
| **AUC-ROC** | 0.9472 |
| **Accuracy** | 91.01% |
| **Test set size** | 22,049 pairs |
| **Training set size** | ~4.01M pairs |

---

## Architecture

PISA uses a **dual-encoder + cross-attention** architecture:

1. **Protein Encoder**: [ESM-2](https://github.com/facebookresearch/esm) (`esm2_t33_650M_UR50D`, 650M params) fine-tuned with LoRA adapters (rank=8, alpha=32)
2. **Compound Encoder**: [ChemBERTa](https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1) (~85M params) with top layers unfrozen
3. **Fusion**: Cross-attention via `nn.TransformerDecoder` — protein embeddings attend over compound embeddings in a shared 768-dim space
4. **Classification Head**: MLP with sigmoid output; trained with focal loss + soft labels

### Training Data Sources

| Source | Type | Label |
|--------|------|-------|
| STITCH (Direct) | Positive | 1.0 |
| STITCH (Inferred) | Positive | 0.9 (soft) |
| TTD | Positive | 1.0 |
| DUD-E | Negative | 0.0 |
| MUV | Negative | 0.0 |
| Docking | Negative | 0.0 |

---

## Repository Structure

```
├── README.md                  ← This file
├── PISA_CONTEXT.md            ← Detailed architecture & project reference
├── pyproject.toml             ← Package metadata & dependencies
├── requirements.txt           ← Pinned dependencies
├── uv.lock                    ← Lock file (uv package manager)
├── Makefile                   ← Convenience commands
│
├── pisa/                      ← Python package (installable)
│   ├── modeling/
│   │   ├── combination.py     ← SeqSMILESWrapper (main model class)
│   │   ├── chem_model.py      ← ChemBERTa loader
│   │   ├── sequence_model.py  ← ESM-2 loader + LoRA
│   │   ├── loss.py            ← Focal loss with soft labels
│   │   └── device.py          ← GPU utilities
│   ├── train/
│   │   ├── train_ddp.py       ← DDP training entry point
│   │   ├── train_fsdp.py      ← FSDP training (large models)
│   │   ├── trainer.py         ← PISATrainer class
│   │   └── dataloader.py      ← Data loading & label creation
│   └── apis/
│       ├── pubchem.py          ← PubChem compound fetching
│       └── uniprot.py          ← UniProt sequence fetching
│
├── src/                       ← Scripts (training, eval, data prep)
│   ├── eval_model.py          ← Model evaluation
│   ├── train_h100_1node.sh    ← SLURM: 8×H100 DDP training
│   ├── train_biosnap.sh       ← SLURM: BioSNAP benchmark
│   ├── make_training_pairs_stitch.py  ← STITCH data processing
│   └── cfg/                   ← Config files (YAML)
│
├── inference/                 ← Inference & embedding scripts
│   ├── inference.py           ← Single/batch prediction
│   ├── inference_hpc.py       ← HPC-scale inference
│   ├── compute_esm_embeddings.py
│   ├── compute_chemberta_embeddings.py
│   └── examples/              ← Example input files
│
├── data_processing/           ← Dataset splitting & statistics
├── biosnap/                   ← BioSNAP benchmark utilities
├── results/                   ← Figures & evaluation reports
│   ├── PISA_Model_Report.md
│   ├── model_evaluation_summary.csv
│   ├── figs/                  ← ROC, PR, score distribution plots
│   └── figs/publication/      ← Publication-quality figures (PDF/SVG/PNG)
└── notebooks/                 ← Analysis notebooks
```

---

## Installation

We use [`uv`](https://docs.astral.sh/uv) for dependency management.

```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install all dependencies
make requirements

# Or manually:
uv sync --all-extras

# Or with pip:
pip install -e ".[dev]"
```

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- CUDA-capable GPU (training requires NVIDIA H100 or equivalent)
- Key dependencies: `transformers`, `peft`, `polars`, `mlflow`, `scikit-learn`

---

## Usage

### Training

Training uses Distributed Data Parallel (DDP) across multiple GPUs via SLURM:

```bash
# Submit training job (8×H100, 1 node)
sbatch src/train_h100_1node.sh

# Or run locally with torchrun
torchrun --nproc_per_node=<N_GPUS> pisa/train/train_ddp.py \
    --data_dir <path_to_parquet_data> \
    --batch_size 8 \
    --lr 5.5e-5 \
    --epochs 10 \
    --max_seq_len 1024
```

### Evaluation

```bash
python src/eval_model.py \
    --run_id <mlflow_run_id> \
    --ckpt_name <checkpoint_filename> \
    --test_path <path_to_test_parquet> \
    --batch_size 32 \
    --max_seq_len 1024
```

### Inference

```bash
# Single batch inference
python inference/inference.py \
    --input <csv_with_smiles_and_sequence_columns> \
    --checkpoint <path_to_checkpoint> \
    --output predictions.csv

# HPC-scale inference
sbatch inference/run_inference_hpc.sh
```

---

## Data Format

Training data is stored as Parquet files with the following required columns:

| Column | Type | Description |
|--------|------|-------------|
| `smiles` | str | Compound SMILES string |
| `sequence` | str | Protein amino acid sequence |
| `target_type` | str | "Positive" or "Negative" |
| `data_src` | str | Source database (e.g., "STITCH", "DUD-E", "TTD") |

---

## Model Weights

Model checkpoints (~3.3 GB) are not included in this repository due to size constraints. The best model checkpoint is:

- **Run ID**: `9876cfb8e53440b3a8e8eed193379a33`
- **Checkpoint**: `ckpt_epoch_9_valid_loss_0.1100.ckpt`

Contact the authors for access to pre-trained weights, or train from scratch using the provided scripts and data sources.

---

## BioSNAP Benchmark

PISA was benchmarked on the [BioSNAP](https://snap.stanford.edu/biodata/) protein-compound interaction dataset:

| Metric | PISA | GATv2-TransDTI (SOTA) |
|--------|------|----------------------|
| Test AUC-ROC | 0.83 | 0.919 |

The performance gap reflects an architectural trade-off: PISA's foundation-model approach excels at scale (0.9472 AUC on 4M+ pairs) while graph-based methods have stronger inductive biases for small benchmarks. See `PISA_CONTEXT.md` for detailed analysis.

---

## Citation

> Manuscript in preparation. Citation details will be added upon publication.

---

## Contact

For questions about the code, model weights, or collaboration opportunities, please open an issue or contact the authors.
