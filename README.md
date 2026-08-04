# PISA — Protein Interaction with Small molecule Agent

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)

**PISA** is a deep learning model for **protein–small molecule interaction prediction** designed to support **target deconvolution** in drug discovery. Given a protein amino acid sequence and a compound SMILES string, PISA predicts whether the pair interacts.

---

## Quick Start

```bash
# 1. Install
pip install -e .

# 2. Download model weights from PNNL DataHub (see weights/README.md)
mkdir -p weights/
# Place best_model.ckpt in weights/

# 3. Run inference
python inference/inference.py \
    --smiles "CC(=O)Oc1ccccc1C(=O)O" \
    --sequence "MLARALLLCAVLALSHTANPCCSHPCQNRGVCMSVGFDQYKCDCTRTGYGSGCRGCG"

# 4. Batch prediction
python inference/inference.py \
    --input inference/examples/example_batch.csv \
    --output predictions.csv
```

---

## Architecture

PISA uses a **dual-encoder + cross-attention** architecture:

1. **Protein Encoder**: [ESM-2](https://github.com/facebookresearch/esm) (`esm2_t33_650M_UR50D`, 650M params) fine-tuned with LoRA (rank=8, alpha=32)
2. **Compound Encoder**: [ChemBERTa](https://huggingface.co/seyonec/ChemBERTa-zinc-base-v1) (~85M params) with top layers unfrozen
3. **Fusion**: Cross-attention via `nn.TransformerDecoder` — protein embeddings attend over compound embeddings in a shared 768-dim space
4. **Classification Head**: MLP with sigmoid output; trained with focal loss + soft labels

---

## Repository Structure

```
├── README.md                  ← This file
├── PISA_CONTEXT.md            ← Detailed project reference
├── pyproject.toml             ← Package metadata & dependencies
├── requirements.txt           ← Pinned dependencies
├── Makefile                   ← Convenience commands
│
├── pisa/                      ← Python package (installable)
│   ├── modeling/
│   │   ├── combination.py     ← SeqSMILESWrapper (main model)
│   │   ├── chem_model.py      ← ChemBERTa loader
│   │   ├── sequence_model.py  ← ESM-2 + LoRA loader
│   │   ├── loss.py            ← Focal loss with soft labels
│   │   └── device.py          ← GPU utilities
│   ├── train/
│   │   ├── train_ddp.py       ← DDP training entry point
│   │   ├── trainer.py         ← PISATrainer class
│   │   └── dataloader.py      ← Data loading & labels
│   └── apis/
│       ├── pubchem.py          ← PubChem compound fetching
│       └── uniprot.py          ← UniProt sequence fetching
│
├── inference/                 ← Inference (user-facing)
│   ├── inference.py           ← Single/batch prediction script
│   ├── README.md              ← Quickstart guide
│   └── examples/              ← Example input files
│
├── src/                       ← Training & evaluation scripts
│   ├── eval_model.py          ← Model evaluation
│   ├── train_h100.slurm       ← SLURM: 8×H100 DDP training
│   ├── download_checkpoint.py ← Download weights from PNNL DataHub
│   ├── make_training_pairs_stitch.py
│   ├── stitch_to_parquet.py   ← Convert STITCH data to Parquet
│
├── weights/                   ← Model checkpoints (download from PNNL DataHub)
│   └── README.md              ← Download instructions
│
├── data_processing/           ← Data preprocessing & splitting
│   ├── canonicalize_smiles.py ← RDKit SMILES canonicalization
│   ├── build_training_set.py  ← Harmonize, dedup, split, filter
│   ├── make_coldstart_test.py ← Cold-start (novel entity) test split
│   ├── dataset_stats.py       ← Split statistics & overlap analysis
│   └── README.md              ← Full pipeline documentation
│
├── biosnap/                   ← BioSNAP benchmark utilities
│   ├── convert_to_parquet.py  ← Data prep (convert + relabel subcommands)
│   └── README.md
│
└── results/                   ← Figures & evaluation reports
    ├── PISA_Model_Report.md
    ├── model_evaluation_summary.csv
    ├── make_publication_figures.ipynb
    └── figs/                  ← Publication figures (PNG/SVG/PDF)
```

---

## Installation

```bash
# Using uv (recommended)
curl -LsSf https://astral.sh/uv/install.sh | sh
make requirements

# Or with pip
pip install -e .
```

### Requirements

- Python ≥ 3.10
- PyTorch ≥ 2.0
- CUDA GPU (training) or Apple Silicon/CPU (inference)
- Key dependencies: `transformers`, `peft`, `polars`, `mlflow`, `scikit-learn`

---

## Model Weights

Checkpoints (~3.3 GB) are hosted on **PNNL DataHub** (not in this repo):

> **URL:** https://data.pnnl.gov (TODO: update with exact dataset URL once published)

See [`weights/README.md`](weights/README.md) for download instructions.

On first run, ESM-2 and ChemBERTa base models are automatically downloaded from HuggingFace Hub.

---

## Training

Training uses Distributed Data Parallel across multiple GPUs via SLURM:

```bash
# Submit training job (8×H100)
sbatch src/train_h100.slurm

# Or run locally
torchrun --nproc_per_node=<N_GPUS> pisa/train/train_ddp.py \
    --data_dir <path_to_parquet_data> \
    --batch_size 8 --lr 5.5e-5 --epochs 10 --max_seq_len 1024
```

---

## Data

Training data is derived from **public sources** and is not redistributed here:

| Source      | Type      | URL                                                            |
| ----------- | --------- | -------------------------------------------------------------- |
| STITCH v5.0 | Positives | http://stitch.embl.de/                                         |
| TTD         | Positives | https://db.idrblab.net/ttd/                                    |
| DUD-E       | Negatives | https://dude.docking.org/                                      |
| MUV         | Negatives | https://www.tu-braunschweig.de/pharmchem/forschung/baumann/muv |

Processing scripts in `data_processing/` and `src/` handle conversion and splitting.

Input format (Parquet): columns `smiles`, `sequence`, `target_type`, `data_src`.

---

## BioSNAP Benchmark

| Metric       | PISA | GATv2-TransDTI (SOTA) |
| ------------ | ---- | --------------------- |
| Test AUC-ROC | 0.83 | 0.919                 |

See [`biosnap/README.md`](biosnap/README.md) for benchmark workflow.

---

## Citation

> Manuscript in preparation for *Bioinformatics* (Oxford). Citation details will be added upon publication.

---

## Contact

For questions about the code, model weights, or collaboration, please open an issue.
