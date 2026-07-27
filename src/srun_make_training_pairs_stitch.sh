#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 2-00:00:00
#SBATCH -N 1
#SBATCH -p all
#SBATCH -J make-training-pairs-stitch
#SBATCH -o logs/make_training_pairs_stitch.%j.log
#SBATCH -e logs/make_training_pairs_stitch.%j.log

#First make sure the module commands are available.
source /etc/profile.d/modules.sh
module purge

source /people/clab683/.bashrc
source activate genai

cd /qfs/projects/pisa/pisa/src

echo $(which python)

csv_path=${1:-/qfs/projects/pisa/data/STITCH/raw/protein_chemical.links.transfer.v5.0.tsv}
out_dir=${2:-/qfs/projects/pisa/pisa/data/processed/STITCH}

export PYTHONPATH=/qfs/projects/pisa/pisa
python make_training_pairs_stitch.py \
csv_path="$csv_path" \
out_dir="$out_dir" \
write_frequency=40000 \
n_batch=25 \
checkpoint="/qfs/projects/pisa/pisa/data/processed/STITCH/stitch-experimental_direct-experimental_transferred-2025-03-19:14:00.parquet" \
> logs/make-training-pairs-${SLURM_JOB_ID}-$(date +%Y-%m-%d).log 2>&1