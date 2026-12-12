#!/bin/bash
# E-RL1: shared PPO prosumer policy, deployed on held-out fleets.
# Array: 3 seeds x 2 forecast-noise levels. CPU-bound (small MLPs): no GPU requested.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/rl_prosumers/slurm/train.sbatch
#SBATCH --job-name=rl-prosumers
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-5

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one LP / torch thread per env process

SEEDS=(0 1 2 0 1 2)
NOISE=(0.0 0.0 0.0 0.15 0.15 0.15)
i=${SLURM_ARRAY_TASK_ID}

# Re-running the same command after preemption resumes from the latest checkpoint.
python -m research.rl_prosumers.train --algo ppo --steps "${STEPS:-2000000}" --n-envs 8 \
    --seed "${SEEDS[$i]}" --forecast-noise "${NOISE[$i]}"
