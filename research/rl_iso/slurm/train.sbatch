#!/bin/bash
# E-RL2: learning ISO (PPO + vector Lagrangian) tuning the personal-reference tariff.
# Array: 3 seeds x {with, without} the fairness constraint. CPU-bound: each env step
# solves the prosumers' LPs, so parallelism comes from 8 env processes per job.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/rl_iso/slurm/train.sbatch
#SBATCH --job-name=rl-iso
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-5

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

SEEDS=(0 1 2 0 1 2)
FAIR=("" "" "" "--no-fairness" "--no-fairness" "--no-fairness")
i=${SLURM_ARRAY_TASK_ID}

# Resumes from the latest checkpoint after preemption.
python -m research.rl_iso.train --steps "${STEPS:-60000}" --n-envs 8 --seed "${SEEDS[$i]}" ${FAIR[$i]}
