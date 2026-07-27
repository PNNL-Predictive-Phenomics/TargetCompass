# PISA — AI Agent Reference Document

> **Purpose:** This document provides comprehensive context for AI/LLM agents working on the PISA project. Read this first to understand the project's architecture, data, codebase, current status, and conventions.

---

## 1. Project Overview

**PISA** (Protein Interaction with Small molecule Agent) is a machine learning model for **protein–small molecule interaction prediction**. The goal is **target deconvolution** — given a compound, predict which proteins it interacts with (and vice versa).

### Scientific Motivation
- Drug discovery requires understanding which proteins a compound binds to
- Traditional experimental screening is expensive and slow
- PISA uses foundation models (protein language models + chemical language models) to learn interaction patterns from large-scale public data
- The model predicts binary interactions: does this protein bind this compound?

### Current Status
- ✅ Model trained and evaluated (AUC-ROC: **0.9472**, Accuracy: **91.01%**)
- ✅ Manuscript in progress (Methods, Results, Discussion drafted)
- ✅ Benchmarking against BioSNAP dataset completed
- ✅ Soft-label ablation study completed (results on cluster)
- 🔄 Manuscript revisions ongoing
- 🔄 Additional validation experiments planned

---

## 2. Model Architecture

### Overview
A **dual-encoder + cross-attention** architecture that combines:
1. A protein sequence encoder (ESM-2)
2. A compound/SMILES encoder (ChemBERTa)
3. A cross-attention fusion layer
4. A binary classification head

### Protein Encoder: ESM-2
- **Model:** `facebook/esm2_t33_650M_UR50D` (650M parameters)
- **Fine-tuning:** LoRA adapters (rank=8, alpha=32, dropout=0.3)
- **Output:** Per-residue embeddings (dim=1280)
- **Max sequence length:** 1024 amino acids

### Compound Encoder: ChemBERTa
- **Model:** `seyonec/ChemBERTa-zinc-base-v1` (~85M parameters)
- **Fine-tuning:** Top layers unfrozen (configurable `freeze_base` parameter)
- **Input:** SMILES strings tokenized by RoBERTa tokenizer
- **Output:** Per-token embeddings (dim=768)

### Combination Layer
- **Method:** Cross-attention (`xattn`) using `nn.TransformerDecoder`
- Both encoders project into a **shared embedding space** (dim=768)
- Protein embeddings attend over compound embeddings via cross-attention
- Alternative: naive averaging (used for ablation comparisons)

### Classification Head
- MLP: `shared_dim → shared_dim → 1` with ReLU + Dropout
- Output: sigmoid probability of interaction
- **Loss function:** Focal loss with soft labels and optional class-balancing alpha

### Key Class: `SeqSMILESWrapper` (in `pisa/pisa/modeling/combination.py`)
```python
# Wraps both encoders + cross-attention + classifier
SeqSMILESWrapper(
    smiles_model,       # ChemBERTa
    seq_model,          # ESM-2
    combination='xattn', # or 'naive'
    shared_dim=768,
    seq_embed_dim=1280,
    smiles_embed_dim=768,
    base_dropout=0.3,
    top_dropout=0.2
)
```

---

## 3. Data Sources & Labeling

### Training Data Composition (~4.01M pairs)

| Source | Type | Label | Confidence | Notes |
|--------|------|-------|------------|-------|
| STITCH (Direct) | Positive | 1.0 | High | Experimentally verified interactions |
| STITCH (Inferred) | Positive | 0.9 (soft) | Medium | Text-mining, pathway co-occurrence, homology |
| TTD | Positive | 1.0 | High | Therapeutic Target Database, clinical targets |
| DUD-E | Negative | 0.0 | High | Property-matched decoys for known targets |
| MUV | Negative | 0.0 | High | Maximum Unbiased Validation datasets |
| Docking | Negative | 0.0 | Medium | Computationally docked non-binders |

### Soft Labeling Strategy
- STITCH inferred interactions use **0.9** instead of 1.0 to reflect uncertainty
- An **ablation study** was conducted testing different soft-label values (results on compute cluster, not in local workspace)
- Focal loss handles class imbalance with configurable gamma and alpha

### Data Format
- All data stored as **Parquet** files (read via **Polars**)
- Required columns: `smiles`, `sequence`, `target_type` ("Positive"/"Negative"), `data_src`
- Training data location: `data/processed/training/scheme2_2025-07-16/`

---

## 4. Data Splitting & Validation Strategy

### Scheme 2: Alternating Modality Sampling
The primary split strategy prevents data leakage by ensuring minimal overlap:
- Alternates between sampling unique proteins and unique compounds for the test set
- Test set: **22,049 pairs** (9,129 positive, 12,920 negative)
- Test set contains **400 unique proteins** and **19,901 unique compounds**

### Strict Unique Test Set
A separate, more rigorous test set where:
- **No proteins** in the test set appear in training
- **No compounds** in the test set appear in training
- Zero overlap in either modality — the hardest generalization test
- Located at: `results/splits/test_split_scheme2_2025-05-01.parquet`

### Data Split Sizes
| Split | Pairs |
|-------|-------|
| Train | 4,014,550 |
| Validation | 256,187 |
| Test | 22,049 |

---

## 5. Codebase Map

### Root: `/Users/abdullah.shouaib/workspace/pisa/`

```
pisa/                          ← Main package (installable)
├── pisa/
│   ├── modeling/
│   │   ├── combination.py     ← SeqSMILESWrapper, cross-attention, naive combo
│   │   ├── chem_model.py      ← load_smiles_model() → ChemBERTa
│   │   ├── sequence_model.py  ← load_sequence_model() → ESM-2
│   │   ├── loss.py            ← focal_loss() with soft labels
│   │   └── device.py          ← GPU device utilities
│   ├── train/
│   │   ├── train_ddp.py       ← Main DDP training script (ESM-2)
│   │   ├── train_fsdp.py      ← FSDP training (for very large models)
│   │   ├── trainer.py         ← PISATrainer class (training loop, checkpointing)
│   │   └── dataloader.py      ← BinaryLoader, ContrastiveLoader, make_labels()
│   └── apis/
│       ├── pubchem.py          ← fetch_pubchem_compound() by CID
│       └── uniprot.py          ← fetch_uniprot() protein sequences
├── src/
│   ├── train_h100_1node.sh    ← SLURM script: 8×H100 DDP training
│   ├── train_biosnap.sh       ← SLURM script: BioSNAP benchmark
│   ├── eval_model.py          ← Evaluation script (loads from MLflow)
│   ├── make_training_pairs_stitch.py  ← STITCH data processing
│   ├── stitch_to_parquet.py   ← Convert STITCH to parquet format
│   └── cfg/
│       ├── config.yaml         ← STITCH processing config
│       └── evo2_config.yaml    ← Training config template
├── model/
│   ├── meta.yaml              ← MLflow run metadata
│   ├── metrics/               ← Logged metrics
│   └── params/                ← Logged parameters
└── notebooks/                 ← Jupyter notebooks

biosnap/                       ← BioSNAP benchmark data & scripts
├── convert_to_parquet.py      ← CSV → Parquet conversion
├── update_data_src.py         ← Label data source
├── original/                  ← Raw CSVs
├── converted/                 ← Parquet (all data)
└── converted_filtered/        ← Parquet (filtered subset)

manuscript/                    ← Paper drafts
├── methods_section_improved.md
├── results_section.md
├── discussion_section.md
└── figure_legends.md

results/                       ← Evaluation outputs & figures
├── PISA_Model_Report.md       ← Comprehensive model report
├── model_evaluation_summary.csv
├── figs/                      ← ROC curves, distributions, Venn diagrams
└── splits/                    ← Test split parquet files
```

### Entry Points
| Task | Command/File |
|------|-------------|
| Train (DDP, 8×H100) | `sbatch pisa/src/train_h100_1node.sh` |
| Train (BioSNAP) | `sbatch pisa/src/train_biosnap.sh` |
| Evaluate | `python pisa/src/eval_model.py --run_id <ID> --ckpt_name <NAME>` |
| Process STITCH | `python pisa/src/make_training_pairs_stitch.py` |

---

## 6. Training Infrastructure

### Hardware
- **Cluster:** SLURM-managed HPC with NVIDIA H100 GPUs
- **Standard config:** 1 node × 8 H100 GPUs (DDP)
- **Storage:** `/vast/projects/pisa/` for large artifacts

### Distributed Training
- **DDP (DistributedDataParallel):** Used for ESM-2 (650M) — fits on single GPU with LoRA
- Launched via `torchrun --nproc_per_node=8`

### Optimizer & Scheduler
- **Optimizer:** AdamW (lr=5.5e-5, weight_decay from config)
- **Scheduler:** Linear warmup (1 epoch) → Cosine annealing
- **Epochs:** 10 (best checkpoint typically epoch 9)

### Experiment Tracking: MLflow
- All training runs logged to MLflow
- Tracks: loss, validation AUC-ROC, learning rate, hyperparameters
- Checkpoints saved as artifacts
- Run metadata in `pisa/model/meta.yaml`

### Key Hyperparameters (Current Best)
```yaml
batch_size: 8
learning_rate: 5.5e-5
epochs: 10
max_seq_len: 1024
lora_r: 8
lora_alpha: 32
lora_dropout: 0.3
base_dropout: 0.3
top_dropout: 0.2
n_warmup_epochs: 1
combination: xattn
shared_dim: 768
```

---

## 7. Current Best Model

| Metric | Value |
|--------|-------|
| **AUC-ROC** | 0.9472 |
| **Accuracy** | 91.01% |
| **Test samples** | 22,049 |
| **Positive samples** | 9,129 |
| **Negative samples** | 12,920 |

### Per-Source Accuracy
| Source | N Samples | Accuracy |
|--------|-----------|----------|
| DUD-E | 12,828 | 87.5% |
| STITCH (Direct) | 5,539 | 93.4% |
| STITCH (Inferred) | 3,550 | 100% |
| Docking | 92 | 83.7% |
| TTD | 40 | 100% |

### Model Identity
- **MLflow Run ID:** `9876cfb8e53440b3a8e8eed193379a33`
- **Run Name:** `classy-wasp-66`
- **Best Checkpoint:** `ckpt_epoch_9_valid_loss_0.1100.ckpt`
- **Training Data:** `scheme2_2025-07-16`
- **Artifact URI:** `file:///vast/projects/pisa/pisa/mlruns/214146516122887767/9876cfb8e53440b3a8e8eed193379a33/artifacts`

### Training Dynamics
| Epoch | Val AUC | Val Loss |
|-------|---------|----------|
| 1 | 0.933 | — |
| 4 | 0.970 (peak) | — |
| 9 | — | 0.110 (best) |

---

## 8. Benchmarking: BioSNAP

### What is BioSNAP?
- A public protein-compound interaction benchmark dataset (~25K pairs, 4,510 compounds, 218 proteins)
- Used to compare PISA against other published methods (e.g., GATv2-TransDTI, DrugBAN)
- Contains train/val/test splits with binary interaction labels

### PISA BioSNAP Results
- **Validation AUC-ROC:** 0.90
- **Test AUC-ROC:** 0.83
- **State-of-the-art (GATv2-TransDTI):** 0.919 test AUC
- **Conclusion:** PISA is competitive but below SOTA on this small benchmark

### Why BioSNAP Performance is Lower Than Our Full-Dataset Results
The performance gap is a deliberate architectural trade-off, not a model deficiency:
1. **Graph vs. SMILES:** GATv2-TransDTI uses explicit molecular graphs (atoms as nodes, bonds as edges) — a strong inductive bias for learning molecular structure from limited data. PISA uses ChemBERTa on SMILES strings, which must learn topology implicitly and needs more data to do so.
2. **Lightweight vs. Foundation model:** GATv2-TransDTI trains a small CNN-Transformer from scratch, well-suited to BioSNAP's narrow scope (218 proteins). PISA fine-tunes ESM-2 (650M params) via LoRA — massive capacity that shines at scale but yields diminishing returns when adapted to a tiny protein set.
3. **Data scale:** PISA achieves 0.9472 AUC on its own 4M-pair test set because foundation models excel when the task requires broad generalization across diverse proteomes and chemical libraries. BioSNAP is too small and narrow to fully exploit this advantage.

### MLP Classification Head Ablation (Not Moving Forward)
- **Experiment:** Replaced the single linear classification head with a 3-layer MLP (768→768→384→2 with LayerNorm, ReLU, Dropout)
- **Script:** `pisa/src/train_biosnap_mlp.sh`
- **Result:** Validation AUC improved marginally (0.89 → 0.90). Not a meaningful improvement.
- **Decision:** The classification head is not the bottleneck. The performance gap is upstream (data scale + molecular representation), not downstream. We will not use the MLP head going forward.
- **Code status:** The `--classification_head_type=mlp` flag remains available in `train_ddp.py` and `combination.py` for future ablation studies, but the default remains `linear`.

### PISA BioSNAP Setup
- Data converted from CSV to parquet (`biosnap/convert_to_parquet.py`)
- Filtered version available (removing STITCH-direct overlaps)
- Trained with separate SLURM script: `pisa/src/train_biosnap.sh`
- Config: batch_size=8, lr=4.5e-5, epochs=80, dropout (base=0.1, lora=0.05, top=0.2)

### Data Locations
- Original CSVs: `biosnap/original/`
- Converted parquets: `biosnap/converted/`
- Filtered (no STITCH overlap): `biosnap/converted_filtered/`
- Finalized (used for benchmark): `/vast/projects/pisa/pisa/data/processed/training/biosnap_finalized/`

---

## 9. Manuscript Status

### Drafted Sections
| Section | File | Status |
|---------|------|--------|
| Methods | `manuscript/methods_section_improved.md` | ✅ Complete |
| Results | `manuscript/results_section.md` | ✅ Complete |
| Discussion | `manuscript/discussion_section.md` | ✅ Complete |
| Figure Legends | `manuscript/figure_legends.md` | ✅ Complete |
| Abstract | `pisa_abstract.md` | ✅ Draft |
| Introduction | `pisa_introduction.md` | ✅ Draft |

### Key Claims (for consistency)
- AUC-ROC of 0.9472 on held-out test set
- 4M+ training pairs from 5+ public sources
- Scheme 2 splitting prevents data leakage
- Soft labeling improves handling of uncertain interactions
- Cross-attention outperforms naive combination

### Figures Available (`results/figs/`)
- ROC curves (overall + by source)
- Precision-recall curve
- Score distributions
- AUC by source bar chart
- Venn diagrams (pair/sequence/SMILES overlap between splits)
- LR schedule visualization
- Strict test set results

---

## 10. Open Questions & Roadmap

### Completed Experiments (results pending documentation)
- [x] Soft-label ablation study (grid search over label values; results on cluster)
- [x] BioSNAP benchmark comparison
- [x] Strict unique test set evaluation

### Potential Next Steps
- [ ] External validation on additional benchmarks (e.g., LIT-PCBA, MoleculeNet)
- [ ] Inference API/pipeline for batch predictions
- [ ] Protein family–stratified evaluation
- [ ] Compound scaffold–stratified evaluation
- [ ] Attention visualization / interpretability analysis
- [ ] Multi-task extensions (binding affinity regression)
- [ ] Domain-specific fine-tuning (e.g., kinase-focused)
- [ ] Model distillation for faster inference

---

## 11. Conventions & Preferences

### Code Style
- Python package managed with `pyproject.toml` + `uv`
- Formatting: Black
- Data I/O: **Polars** (not Pandas) for parquet reading
- Deep learning: PyTorch + HuggingFace Transformers
- LoRA: via `peft` library

### Data Conventions
- All training data as `.parquet` files
- Required columns: `smiles`, `sequence`, `target_type`, `data_src`
- `target_type`: "Positive" or "Negative" (string)
- `data_src`: one of "STITCH", "TTD", "DUD-E", "MUV", "Docking", "bioSNAP"

### Label Mapping (in `make_labels()`)
```python
# Source → label value
"STITCH" direct → 1.0
"STITCH" inferred → 0.9  (soft label)
"TTD" → 1.0
"Docking" → 0.0
"DUD-E" → 0.0
"bioSNAP" → depends on target_type
```

### Adding a New Data Source
1. Convert to parquet with columns: `smiles`, `sequence`, `target_type`, `data_src`
2. Add label logic in `pisa/pisa/train/dataloader.py` → `make_labels()`
3. Place in `data/processed/training/<scheme>_<date>/`
4. Update training script data path

### Running a Training Job
```bash
# Edit SLURM script with desired hyperparameters
# Submit to cluster:
sbatch pisa/src/train_h100_1node.sh
```

### Evaluating a Model
```bash
python pisa/src/eval_model.py \
    --run_id <mlflow_run_id> \
    --ckpt_name <checkpoint_filename> \
    --test_path <path_to_test_parquet> \
    --batch_size 32 \
    --max_seq_len 1024
```

---

## 12. Quick Reference for AI Agents

### When asked to modify the model:
- Core architecture: `pisa/pisa/modeling/combination.py`
- Protein encoder loading: `pisa/pisa/modeling/sequence_model.py`
- Compound encoder loading: `pisa/pisa/modeling/chem_model.py`
- Loss function: `pisa/pisa/modeling/loss.py`

### When asked about training:
- Training loop: `pisa/pisa/train/trainer.py` (PISATrainer class)
- DDP entry point: `pisa/pisa/train/train_ddp.py`
- Data loading: `pisa/pisa/train/dataloader.py`
- SLURM scripts: `pisa/src/train_*.sh`

### When asked about evaluation/results:
- Eval script: `pisa/src/eval_model.py`
- Model report: `results/PISA_Model_Report.md`
- Metrics CSV: `results/model_evaluation_summary.csv`
- Figures: `results/figs/`

### When asked about the manuscript:
- All sections: `manuscript/`
- Keep statistics consistent with Section 7 of this document

### When asked about data:
- Training data: `data/processed/training/scheme2_2025-07-16/`
- Test splits: `results/splits/`
- BioSNAP: `biosnap/`

---

*Last updated: 2025-07-26*
*For questions or updates, modify this file and commit.*
