#!/bin/bash
# H8, experiment D (README.md): less noise, and a start from the day-by-day planner.
# 6 prosumers x 4 variants x 3 training seeds = 72 learners under the combined rule. One CPU each, no GPU.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/h8_learning_prosumers/slurm/bootstrap.sbatch
# Then copy results/bootstrap/ to the same folder on the PC (it has results/ceiling.jsonl) and run there
#   python -m research.h8_learning_prosumers.bootstrap --table
# A stopped or requeued task continues from its last model.
#SBATCH --job-name=h8-bootstrap
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=3G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-71%24

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
NOISE=(high low high low); START=(scratch scratch planner planner)
i=${SLURM_ARRAY_TASK_ID}
python -m research.h8_learning_prosumers.bootstrap --setting new --share 0.3 --seed 1 --rule combined --gamma 0.99 \
    --noise "${NOISE[$((i % 4))]}" --start "${START[$((i % 4))]}" --who $((i / 4 % 6)) --rl-seed $((i / 24)) \
    --steps "${STEPS:-2000000}"
