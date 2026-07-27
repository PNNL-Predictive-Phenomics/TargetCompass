#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -p h100_shared
#SBATCH -J pisa_inference
#SBATCH -o logs/inference_%j.txt
#SBATCH -e logs/inference_err_%j.txt

# ============================================================================
# PISA INFERENCE — HPC (H100)
# ============================================================================
# Runs standalone inference on protein-compound pairs. No MLflow required.
#
# Usage (simple, all defaults):
#   sbatch run_inference_hpc.sh
#
# Usage (with overrides):
#   sbatch --export=ALL,BATCH_SIZE=64 run_inference_hpc.sh
#   sbatch --export=ALL,INPUT_PATH=/path/to/my_data.parquet,OUTPUT_PATH=/path/to/results.parquet run_inference_hpc.sh
#
# Defaults:
#   INPUT   = OHSU compounds × human proteome (~90K pairs)
#   OUTPUT  = /vast/projects/pisa/results/ohsu_inference_results.parquet
#   CKPT    = Best hard-label model checkpoint
#   BATCH   = 32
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
CHECKPOINT="${CHECKPOINT:-/vast/projects/pisa/pisa/mlruns/214146516122887767/1bb2006e85a2470b8b000ce40e743f04/artifacts/best_ckpt/best_model.ckpt}"
INPUT_PATH="${INPUT_PATH:-/qfs/projects/pisa/pisa/data/processed/proteomes/ohsu_compounds_human_proteome_minimal_with_probs.parquet}"
OUTPUT_PATH="${OUTPUT_PATH:-/vast/projects/pisa/results/ohsu_inference_results.parquet}"
BATCH_SIZE="${BATCH_SIZE:-32}"

# ============================================================================
# Print configuration
# ============================================================================
echo "=============================================="
echo "  PISA Inference — HPC"
echo "=============================================="
echo "  Checkpoint:  $CHECKPOINT"
echo "  Input:       $INPUT_PATH"
echo "  Output:      $OUTPUT_PATH"
echo "  Batch size:  $BATCH_SIZE"
echo "  GPU:         $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || echo 'unknown')"
echo "  Date:        $(date)"
echo "=============================================="

# ============================================================================
# Ensure output directory exists
# ============================================================================
mkdir -p "$(dirname "$OUTPUT_PATH")"

# ============================================================================
# Run inference
# ============================================================================
python inference/inference_hpc.py \
    --input "$INPUT_PATH" \
    --output "$OUTPUT_PATH" \
    --checkpoint "$CHECKPOINT" \
    --batch_size "$BATCH_SIZE"

echo ""
echo "=============================================="
echo "  Job complete: $(date)"
echo "  Output: $OUTPUT_PATH"
echo "=============================================="
