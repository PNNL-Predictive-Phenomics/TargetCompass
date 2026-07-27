#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -p h100_shared
#SBATCH -J pisa_chemberta_embed
#SBATCH -o logs/chemberta_embed_%j.txt
#SBATCH -e logs/chemberta_embed_err_%j.txt

# ============================================================================
# PISA — ChemBERTa CLS EMBEDDINGS — HPC (H100)
# ============================================================================
# Computes base (pretrained) ChemBERTa encoder CLS-token embeddings for all
# UNIQUE SMILES across the train/valid/test splits. Deduplicates SMILES before
# embedding, then writes a matrix + SMILES index that can be joined back to any
# split on the `smiles` column.
#
# Usage (simple, all defaults):
#   sbatch run_chemberta_embeddings_hpc.sh
#
# Usage (with overrides):
#   sbatch --export=ALL,BATCH_SIZE=128 run_chemberta_embeddings_hpc.sh
#   sbatch --export=ALL,DATA_DIR=/path/to/split_dir,OUTPUT_DIR=/path/to/out run_chemberta_embeddings_hpc.sh
#
# Defaults:
#   DATA_DIR    = scheme2_2025-07-16 train/valid/test splits
#   OUTPUT_DIR  = data/processed/embeddings/chemberta_zinc_base_cls
#   MODEL       = seyonec/ChemBERTa-zinc-base-v1 (base weights)
#   BATCH       = 64
#   MAX_LENGTH  = 512
# ============================================================================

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
cd /qfs/projects/pisa/pisa/

# Create logs directory if it doesn't exist
mkdir -p logs

# ============================================================================
# Configurable parameters (override via sbatch --export=ALL,VAR=value)
# ============================================================================
DATA_DIR="${DATA_DIR:-/qfs/projects/pisa/pisa/data/processed/training/scheme2_2025-07-16}"
OUTPUT_DIR="${OUTPUT_DIR:-/vast/projects/pisa/results/embeddings/chemberta_zinc_base_cls}"
MODEL_NAME="${MODEL_NAME:-seyonec/ChemBERTa-zinc-base-v1}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MAX_LENGTH="${MAX_LENGTH:-512}"

# ============================================================================
# Print configuration
# ============================================================================
echo "=============================================="
echo "  PISA ChemBERTa CLS Embeddings — HPC"
echo "=============================================="
echo "  Data dir:    $DATA_DIR"
echo "  Output dir:  $OUTPUT_DIR"
echo "  Model:       $MODEL_NAME"
echo "  Batch size:  $BATCH_SIZE"
echo "  Max length:  $MAX_LENGTH"
echo "  GPU:         $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "  Date:        $(date)"
echo "=============================================="

# ============================================================================
# Ensure output directory exists
# ============================================================================
mkdir -p "$OUTPUT_DIR"

# ============================================================================
# Run embedding computation
# ============================================================================
python inference/compute_chemberta_embeddings.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --batch_size "$BATCH_SIZE" \
    --max_length "$MAX_LENGTH"

echo ""
echo "=============================================="
echo "  Job complete: $(date)"
echo "  Output: $OUTPUT_DIR"
echo "=============================================="
