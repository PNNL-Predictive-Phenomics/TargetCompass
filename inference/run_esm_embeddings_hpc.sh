#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 4:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -p h100_shared
#SBATCH -J pisa_esm_embed
#SBATCH -o logs/esm_embed_%j.txt
#SBATCH -e logs/esm_embed_err_%j.txt

# ============================================================================
# PISA — ESM-2 CLS EMBEDDINGS — HPC (H100)
# ============================================================================
# Computes base (pretrained) ESM-2 CLS-token embeddings for all UNIQUE protein
# sequences across the train/valid/test splits. Deduplicates sequences before
# embedding, then writes a matrix + sequence index that can be joined back to
# any split on the `sequence` column.
#
# Usage (simple, all defaults):
#   sbatch run_esm_embeddings_hpc.sh
#
# Usage (with overrides):
#   sbatch --export=ALL,BATCH_SIZE=64 run_esm_embeddings_hpc.sh
#   sbatch --export=ALL,DATA_DIR=/path/to/split_dir,OUTPUT_DIR=/path/to/out run_esm_embeddings_hpc.sh
#
# Defaults:
#   DATA_DIR    = scheme2_2025-07-16 train/valid/test splits
#   OUTPUT_DIR  = data/processed/embeddings/esm2_t33_650M_cls
#   MODEL       = facebook/esm2_t33_650M_UR50D (base weights)
#   BATCH       = 32
#   MAX_SEQ_LEN = 1024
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
OUTPUT_DIR="${OUTPUT_DIR:-/vast/projects/pisa/results/embeddings/esm2_t33_650M_cls}"
MODEL_NAME="${MODEL_NAME:-facebook/esm2_t33_650M_UR50D}"
BATCH_SIZE="${BATCH_SIZE:-32}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"

# ============================================================================
# Print configuration
# ============================================================================
echo "=============================================="
echo "  PISA ESM-2 CLS Embeddings — HPC"
echo "=============================================="
echo "  Data dir:    $DATA_DIR"
echo "  Output dir:  $OUTPUT_DIR"
echo "  Model:       $MODEL_NAME"
echo "  Batch size:  $BATCH_SIZE"
echo "  Max seq len: $MAX_SEQ_LEN"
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
python inference/compute_esm_embeddings.py \
    --data_dir "$DATA_DIR" \
    --output_dir "$OUTPUT_DIR" \
    --model_name "$MODEL_NAME" \
    --batch_size "$BATCH_SIZE" \
    --max_seq_len "$MAX_SEQ_LEN"

echo ""
echo "=============================================="
echo "  Job complete: $(date)"
echo "  Output: $OUTPUT_DIR"
echo "=============================================="
