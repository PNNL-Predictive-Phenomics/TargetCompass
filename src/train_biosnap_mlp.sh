#!/bin/bash

# BioSNAP training with MLP classification head.
# This is an ablation experiment to test whether a deeper classification head
# improves performance on the BioSNAP benchmark dataset.
#
# Key difference from train_biosnap.sh:
#   --classification_head_type=mlp  (768 → 768 → 384 → 2 with LayerNorm + ReLU + Dropout)
#
# Usage:
#   sbatch train_biosnap_mlp.sh
#   sbatch --export=ALL,EPOCHS=100,LR=1e-4 train_biosnap_mlp.sh  # override hyperparams

#SBATCH -A pisa
#SBATCH -t 1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH -p h100
#SBATCH -J pisa_biosnap_mlp
#SBATCH -o logs/biosnap_mlp_%j.txt
#SBATCH -e logs/biosnap_mlp_err_%j.txt

# ============================================================================
# Environment setup
# ============================================================================
source /etc/profile.d/modules.sh
module purge

source /people/shou626/.bashrc
module load python/miniconda25.5.1
source /share/apps/python/miniconda25.5.1/etc/profile.d/conda.sh
conda activate pisa_test

export PYTHONPATH=/qfs/projects/pisa/pisa
cd /vast/projects/pisa/pisa/

# ============================================================================
# MLflow configuration (file-based on shared filesystem)
# ============================================================================
export MLFLOW_TRACKING_URI="${MLFLOW_TRACKING_URI:-file:/vast/projects/pisa/pisa/mlruns}"

# ============================================================================
# Training hyperparameters (override via sbatch --export)
# ============================================================================
BATCH_SIZE="${BATCH_SIZE:-8}"
DATA_DIR="${DATA_DIR:-/vast/projects/pisa/pisa/data/processed/training/biosnap_finalized}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-biosnap-mlp-head}"
LR="${LR:-0.000055}"
LORA_DROPOUT="${LORA_DROPOUT:-0.2}"
TOP_DROPOUT="${TOP_DROPOUT:-0.2}"
BASE_DROPOUT="${BASE_DROPOUT:-0.2}"
N_WARMUP_EPOCHS="${N_WARMUP_EPOCHS:-1}"
EPOCHS="${EPOCHS:-80}"

# ============================================================================
# Single-node DDP setup (much simpler than multi-node!)
# ============================================================================
NGPUS=8
WORLD_SIZE=$NGPUS
MASTER_ADDR=localhost
MASTER_PORT=29500

export LOGLEVEL=INFO

echo "=============================================="
echo "BioSNAP MLP Head Experiment on $(hostname)"
echo "GPUs: $NGPUS"
echo "World size: $WORLD_SIZE"
echo "Data dir: $DATA_DIR"
echo "Experiment: $EXPERIMENT_NAME"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH_SIZE"
echo "Learning rate: $LR"
echo "Classification head: mlp"
echo "=============================================="

# ============================================================================
# Launch training with torchrun (single-node DDP)
# ============================================================================
torchrun \
    --standalone \
    --nnodes=1 \
    --nproc_per_node=$NGPUS \
    pisa/train/train_ddp.py \
    --batch_size=$BATCH_SIZE \
    --world_size=$WORLD_SIZE \
    --distributed \
    --data_dir="$DATA_DIR" \
    --experiment_name="$EXPERIMENT_NAME" \
    --lr=$LR \
    --lora_dropout=$LORA_DROPOUT \
    --top_dropout=$TOP_DROPOUT \
    --base_dropout=$BASE_DROPOUT \
    --n_warmup_epochs=$N_WARMUP_EPOCHS \
    --epochs=$EPOCHS \
    --classification_head_type=mlp
