#!/bin/bash

#SBATCH -A pisa
#SBATCH -t 1-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH -p h100_shared
#SBATCH -J eval_model
#SBATCH -o logs/eval/%j.log
#SBATCH -e logs/eval/%j_err.log

# First make sure the module commands are available.
source /etc/profile.d/modules.sh
module purge

module load cuda/12.3
source /people/clab683/.bashrc
source activate genai

export PYTHONPATH=/qfs/projects/pisa/pisa
cd /qfs/projects/pisa/pisa/

# Check for required arguments
if [ "$#" -ne 3 ]; then
    echo "Usage: $0 <run_id> <ckpt_name> <test_data_path>"
    exit 1
fi

# e.g.
# run_id=ea11b6d92e11405f8b314ddb237ae226 \
# ckpt_name="ckpt_epoch_5_valid_loss_0.4571.ckpt"

# vivians data:
# run_id=9876cfb8e53440b3a8e8eed193379a33
# ckpt=ckpt_epoch_9_valid_loss_0.1100.ckpt
# test_path=

RUN_ID="$1"
CKPT_NAME="$2"
TEST_PATH="$3"

srun python /vast/projects/pisa/pisa/src/eval_model.py \
--run_id="$RUN_ID" \
--ckpt_name="$CKPT_NAME" \
--test_path="$TEST_PATH" \
--inference # set this flag if you don't have labels, just the 'sequence' and 'smiles' column that you want predicted probabilities for.


