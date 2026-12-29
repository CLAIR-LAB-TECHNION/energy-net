#!/bin/bash
# H8, experiment B (README.md): prosumers that learn from their own bills, one PPO policy each.
# 8 prosumers x 3 rules x 3 levels of patience x 3 seeds = 216 learners. One CPU each, no GPU.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/h8_learning_prosumers/slurm/learners.sbatch
# Then copy results/ppo/ to the same folder on the PC and run there
#   python -m research.h8_learning_prosumers.learner --table
# A stopped or requeued task continues from its last model.
#SBATCH --job-name=h8-learners
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-215%40

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RULES=("announced days" "daily totals" "combined"); GAMMA=(0.3 0.79 0.99)
i=${SLURM_ARRAY_TASK_ID}
python -m research.h8_learning_prosumers.learner --setting new --share 0.3 --seed 0 \
    --rule "${RULES[$((i % 3))]}" --gamma "${GAMMA[$((i / 3 % 3))]}" --rl-seed $((i / 9 % 3)) \
    --who $((i / 27)) --steps "${STEPS:-2000000}"
