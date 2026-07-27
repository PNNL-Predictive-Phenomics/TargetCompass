#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 2-00:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH -p h100_shared
#SBATCH -J resume_train
#SBATCH -o logs/resume_train_%j.txt
#SBATCH -e logs/resume_train_err_%j.txt

# ============================================================================
# RESUME TRAINING SCRIPT
# ============================================================================
# This script resumes training from a checkpoint and continues logging to
# the same MLflow run.
#
# REQUIRED: Set these variables before running:
#   CHECKPOINT_PATH - Path to the checkpoint file (download from MLflow first)
#   MLFLOW_RUN_ID   - The MLflow run ID to continue logging to
#
# Example usage:
#   sbatch --export=ALL,CHECKPOINT_PATH=/path/to/ckpt.ckpt,MLFLOW_RUN_ID=abc123,EPOCHS=10 resume_train.sh
#
# To find your MLflow run ID:
#   1. Go to MLflow UI
#   2. Find your run
#   3. Copy the Run ID from the run details
#
# To download checkpoint from MLflow:
#   python -c "
#   import mlflow
#   client = mlflow.tracking.MlflowClient()
#   local_path = client.download_artifacts('YOUR_RUN_ID', 'checkpoints/ckpt_epoch_6_valid_loss_X.XXXX.ckpt', '/tmp/')
#   print(f'Downloaded to: {local_path}')
#   "
# ============================================================================

# First make sure the module commands are available.
source /etc/profile.d/modules.sh
module purge

module load cuda/12.3
source /people/clab683/.bashrc
source activate genai

export PYTHONPATH=/qfs/projects/pisa/pisa
cd /qfs/projects/pisa/pisa/

nodes=( $( scontrol show hostnames $SLURM_JOB_NODELIST) )
nodes_array=($nodes)
head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

echo CURRENT NODES: $nodes
echo Node IP: $head_node_ip

export LOGLEVEL=INFO

# ============================================================================
# REQUIRED ARGUMENTS - Must be set via --export
# ============================================================================
if [ -z "$CHECKPOINT_PATH" ]; then
    echo "ERROR: CHECKPOINT_PATH is not set. Please provide the path to the checkpoint file."
    echo "Example: sbatch --export=ALL,CHECKPOINT_PATH=/path/to/ckpt.ckpt,MLFLOW_RUN_ID=abc123 resume_train.sh"
    exit 1
fi

if [ -z "$MLFLOW_RUN_ID" ]; then
    echo "ERROR: MLFLOW_RUN_ID is not set. Please provide the MLflow run ID to continue logging to."
    echo "Example: sbatch --export=ALL,CHECKPOINT_PATH=/path/to/ckpt.ckpt,MLFLOW_RUN_ID=abc123 resume_train.sh"
    exit 1
fi

echo "Resuming from checkpoint: $CHECKPOINT_PATH"
echo "Continuing MLflow run: $MLFLOW_RUN_ID"

# ============================================================================
# TRAINING ARGUMENTS - Can be overridden via --export
# ============================================================================
BATCH_SIZE="${BATCH_SIZE:-8}"
DATA_DIR="${DATA_DIR:-/vast/projects/pisa/pisa/data/processed/training/scheme2_onlydirect_2025-07-24}"
LR="${LR:-0.000055}"
LORA_DROPOUT="${LORA_DROPOUT:-0.2}"
TOP_DROPOUT="${TOP_DROPOUT:-0.2}"
BASE_DROPOUT="${BASE_DROPOUT:-0.2}"
N_WARMUP_EPOCHS="${N_WARMUP_EPOCHS:-1}"
EPOCHS="${EPOCHS:-10}"  # New total epochs (e.g., 10 to continue from 7 to 10)
Y_SOFT_POS="${Y_SOFT_POS:-0.9}"
Y_SOFT_NEG="${Y_SOFT_NEG:-0.1}"

# fixed arguments
export NGPUS=$(echo $CUDA_VISIBLE_DEVICES | awk -F, '{print NF}')
export MASTER_ADDR=$head_node_ip
export MASTER_PORT=51708
export WORLD_SIZE=$(($SLURM_NNODES*$NGPUS))

echo "Training will run for $EPOCHS total epochs (resuming from checkpoint)"

srun hostname && \
srun echo "SLURM NODE ID: $SLURM_NODEID" && \
srun echo "SLURM PROC ID: $SLURM_PROCID" && \
srun echo "SLURM GPUS PER NODE:  $NGPUS" && \
srun echo "SLURM NUMBER OF NODES: $SLURM_NNODES" && \
srun echo "WORLD SIZE: $WORLD_SIZE" && \
srun torchrun \
--nnodes $SLURM_NNODES \
--nproc_per_node $NGPUS \
--rdzv_id $RANDOM \
--rdzv_backend c10d \
--rdzv_endpoint $head_node_ip:51708 \
--master_addr=$MASTER_ADDR \
--master_port=$MASTER_PORT \
pisa/train/train_ddp.py --batch_size=$BATCH_SIZE --world_size=$WORLD_SIZE --distributed \
--data_dir="$DATA_DIR" \
--lr=$LR \
--lora_dropout=$LORA_DROPOUT \
--top_dropout=$TOP_DROPOUT \
--base_dropout=$BASE_DROPOUT \
--n_warmup_epochs=$N_WARMUP_EPOCHS \
--epochs=$EPOCHS \
--checkpoint_path="$CHECKPOINT_PATH" \
--mlflow_run_id="$MLFLOW_RUN_ID" \
--use_lr_scheduler \
--y_soft_pos=$Y_SOFT_POS \
--y_soft_neg=$Y_SOFT_NEG
