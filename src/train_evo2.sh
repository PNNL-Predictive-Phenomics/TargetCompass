#!/bin/bash
#SBATCH --job-name=pisa-evo2
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=48:00:00
#SBATCH --output=logs/evo2_train_%j.out
#SBATCH --error=logs/evo2_train_%j.err

# =============================================================================
# PISA EVO-2 Training Script
# 
# This script trains the drug-target interaction model using EVO-2 7B
# as the protein encoder with FSDP for distributed training.
#
# Usage:
#   sbatch train_evo2.sh
#
# Or for interactive testing:
#   bash train_evo2.sh
# =============================================================================

set -e

# Create logs directory if it doesn't exist
mkdir -p logs

# =============================================================================
# Environment Setup
# =============================================================================

echo "=============================================="
echo "PISA EVO-2 Training"
echo "=============================================="
echo "Date: $(date)"
echo "Host: $(hostname)"
echo "Job ID: ${SLURM_JOB_ID:-interactive}"
echo "Nodes: ${SLURM_NNODES:-1}"
echo "GPUs per node: ${SLURM_GPUS_PER_NODE:-8}"
echo "=============================================="

# Load modules (adjust for your HPC environment)
# module load cuda/12.1
# module load python/3.10

# Activate conda/virtual environment
# source /path/to/your/env/bin/activate
# conda activate pisa

# =============================================================================
# Distributed Training Configuration
# =============================================================================

# For SLURM
if [ -n "$SLURM_JOB_ID" ]; then
    export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
    export MASTER_PORT=${MASTER_PORT:-29500}
    export WORLD_SIZE=${SLURM_NTASKS:-8}
    export RANK=${SLURM_PROCID:-0}
    export LOCAL_RANK=${SLURM_LOCALID:-0}
    NPROC_PER_NODE=${SLURM_GPUS_PER_NODE:-8}
else
    # For local testing
    export MASTER_ADDR=localhost
    export MASTER_PORT=29500
    export WORLD_SIZE=8
    NPROC_PER_NODE=8
fi

echo "Master Address: $MASTER_ADDR"
echo "Master Port: $MASTER_PORT"
echo "World Size: $WORLD_SIZE"
echo "Processes per node: $NPROC_PER_NODE"

# =============================================================================
# Training Configuration
# =============================================================================

# Paths - UPDATE THESE FOR YOUR ENVIRONMENT
DATA_DIR="/vast/projects/pisa/pisa/data/processed/training/scheme2_2025-05-28"
# DATA_DIR="/qfs/projects/pisa/pisa/data/processed/training/scheme2_2025-05-28"

# Model configuration
SEQ_MODEL="evo-2-7b"
CHEM_MODEL="seyonec/ChemBERTa-zinc-base-v1"

# Training hyperparameters (based on ESM-2 best params, adjusted for EVO-2)
BATCH_SIZE=4          # Per-GPU batch size (effective batch = 4 * 8 = 32)
EPOCHS=10
LR=4.5e-5
MAX_SEQ_LEN=1024
N_WARMUP_EPOCHS=1.0

# LoRA configuration
LORA_R=8
LORA_ALPHA=32
LORA_DROPOUT=0.3

# Model architecture
N_DECODER_BLOCKS=4
TOP_DROPOUT=0.2
BASE_DROPOUT=0.2

# Experiment tracking
EXPERIMENT_NAME="pisa-evo2-training"

# =============================================================================
# Run Training
# =============================================================================

echo ""
echo "Starting training with configuration:"
echo "  Model: $SEQ_MODEL"
echo "  Data: $DATA_DIR"
echo "  Batch size: $BATCH_SIZE (effective: $((BATCH_SIZE * NPROC_PER_NODE)))"
echo "  Learning rate: $LR"
echo "  Epochs: $EPOCHS"
echo "  LoRA: r=$LORA_R, alpha=$LORA_ALPHA, dropout=$LORA_DROPOUT"
echo ""

# Change to the pisa package directory
cd "$(dirname "$0")/.."

# Run with torchrun for distributed training
torchrun \
    --nproc_per_node=$NPROC_PER_NODE \
    --master_addr=$MASTER_ADDR \
    --master_port=$MASTER_PORT \
    -m pisa.train.train_fsdp \
    --seq_model_name $SEQ_MODEL \
    --chem_model_name $CHEM_MODEL \
    --data_dir $DATA_DIR \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LR \
    --max_seq_len $MAX_SEQ_LEN \
    --n_warmup_epochs $N_WARMUP_EPOCHS \
    --use_lr_scheduler \
    --use_lora \
    --lora_r $LORA_R \
    --lora_alpha $LORA_ALPHA \
    --lora_dropout $LORA_DROPOUT \
    --n_decoder_blocks $N_DECODER_BLOCKS \
    --top_dropout $TOP_DROPOUT \
    --base_dropout $BASE_DROPOUT \
    --use_bf16 \
    --experiment_name $EXPERIMENT_NAME \
    --mlflow_logging_frequency 100

echo ""
echo "=============================================="
echo "Training completed at $(date)"
echo "=============================================="
