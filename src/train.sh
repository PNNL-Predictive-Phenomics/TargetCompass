#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 4-00:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:8
#SBATCH -p h100_shared
#SBATCH -J train_model
#SBATCH -o logs/train_model_%j.txt
#SBATCH -e logs/train_model_err_%j.txt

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

# Default arguments, change with sbatch --export
BATCH_SIZE="${BATCH_SIZE:-8}"
DATA_DIR="${DATA_DIR:-/vast/projects/pisa/pisa/data/processed/training/scheme2_onlydirect_2025-07-24}"
LR="${LR:-0.000055}"
LORA_DROPOUT="${LORA_DROPOUT:-0.2}"
TOP_DROPOUT="${TOP_DROPOUT:-0.2}"
BASE_DROPOUT="${BASE_DROPOUT:-0.2}"
N_WARMUP_EPOCHS="${N_WARMUP_EPOCHS:-1}"
EPOCHS="${EPOCHS:-4}"
Y_SOFT_POS="${Y_SOFT_POS:-0.9}"
Y_SOFT_NEG="${Y_SOFT_NEG:-0.1}"

# fixed arguments
export NGPUS=$(echo $CUDA_VISIBLE_DEVICES | awk -F, '{print NF}')
export MASTER_ADDR=$head_node_ip
export MASTER_PORT=51708
export WORLD_SIZE=$(($SLURM_NNODES*$NGPUS))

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
--y_soft_pos=$Y_SOFT_POS \
--y_soft_neg=$Y_SOFT_NEG
