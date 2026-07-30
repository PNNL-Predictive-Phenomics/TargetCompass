#!/bin/bash
# ==============================================================================
# PISA Training — SLURM Job Script (8× H100 80GB, single node)
# ==============================================================================
# Adapt the SBATCH directives below to your cluster's scheduler and partitions.
#
# Usage:
#   sbatch src/train_h100.slurm
# ==============================================================================

#SBATCH --job-name=pisa-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --time=24:00:00
#SBATCH --output=logs/train_%j.txt
#SBATCH --error=logs/train_err_%j.txt

# --- Adapt these to your environment ---
# #SBATCH --account=<YOUR_ACCOUNT>
# #SBATCH --partition=<YOUR_PARTITION>

set -euo pipefail

# Activate your Python environment (conda, venv, or module-based)
# Example:
#   source /path/to/conda/etc/profile.d/conda.sh && conda activate pisa
#   OR: source .venv/bin/activate

# Ensure the PISA package is importable
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$(pwd)"

# Create logs directory if it doesn't exist
mkdir -p logs

# ---------------------------------------------------------------------------
# Training hyperparameters (match manuscript: ESM-2 650M + ChemBERTa)
# ---------------------------------------------------------------------------
DATA_DIR="${DATA_DIR:?Set DATA_DIR to directory containing train.parquet and valid.parquet}"
BATCH_SIZE=${BATCH_SIZE:-8}
LR=${LR:-5.5e-5}
EPOCHS=${EPOCHS:-10}
MAX_SEQ_LEN=${MAX_SEQ_LEN:-1024}
WARMUP_EPOCHS=${WARMUP_EPOCHS:-2}
LORA_DROPOUT=${LORA_DROPOUT:-0.3}

# ---------------------------------------------------------------------------
# Launch DDP training via torchrun (one process per GPU)
# ---------------------------------------------------------------------------
torchrun \
    --nnodes=1 \
    --nproc_per_node=8 \
    --rdzv_backend=c10d \
    --rdzv_endpoint=localhost:29500 \
    pisa/train/train_ddp.py \
        --data_dir "$DATA_DIR" \
        --seq_model_name esm2_t33_650M_UR50D \
        --chem_model_name seyonec/ChemBERTa-zinc-base-v1 \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --epochs "$EPOCHS" \
        --max_seq_len "$MAX_SEQ_LEN" \
        --n_warmup_epochs "$WARMUP_EPOCHS" \
        --lora_dropout "$LORA_DROPOUT" \
        --use_lr_scheduler \
        --distributed
