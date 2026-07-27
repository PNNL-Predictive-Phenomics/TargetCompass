#!/bin/bash

# Single-node distributed training on H100 (or A100-80GB).
# Uses all 8 GPUs on one node via DDP - avoids multi-node NCCL complexity.
#
# Usage:
#   sbatch train_h100_1node.sh                    # defaults: h100 partition, 8 GPUs
#   sbatch -p a100_80 train_h100_1node.sh         # use A100-80GB partition instead
#   sbatch --export=ALL,EPOCHS=5,LR=1e-4 train_h100_1node.sh  # override hyperparams

#SBATCH -A pisa
#SBATCH -t 1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:8
#SBATCH -p h100
#SBATCH -J pisa_train_1node
#SBATCH -o logs/train_1node_%j.txt
#SBATCH -e logs/train_1node_err_%j.txt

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
EXPERIMENT_NAME="${EXPERIMENT_NAME:-biosnap-training}"
LR="${LR:-0.000055}"
LORA_DROPOUT="${LORA_DROPOUT:-0.2}"
TOP_DROPOUT="${TOP_DROPOUT:-0.2}"
BASE_DROPOUT="${BASE_DROPOUT:-0.2}"
N_WARMUP_EPOCHS="${N_WARMUP_EPOCHS:-1}"
EPOCHS="${EPOCHS:-6}"

# ============================================================================
# Single-node DDP setup (much simpler than multi-node!)
# ============================================================================
NGPUS=8
WORLD_SIZE=$NGPUS
MASTER_ADDR=localhost
MASTER_PORT=29500

export LOGLEVEL=INFO

echo "=============================================="
echo "Single-node training on $(hostname)"
echo "GPUs: $NGPUS"
echo "World size: $WORLD_SIZE"
echo "Data dir: $DATA_DIR"
echo "Experiment: $EXPERIMENT_NAME"
echo "Epochs: $EPOCHS"
echo "Batch size: $BATCH_SIZE"
echo "Learning rate: $LR"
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
    --epochs=$EPOCHS
