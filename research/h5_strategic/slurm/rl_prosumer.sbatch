#!/bin/bash
# H5: does a prosumer that learns from its bills discover that readings move its baseline?
# Array: 3 seeds x measured every 10 or 30 days. CPU-bound, no GPU.
# From the energy-net repo root:   mkdir -p logs && sbatch research/h5_strategic/slurm/rl_prosumer.sbatch
#SBATCH --job-name=h5-rl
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
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
SEEDS=(0 1 2 0 1 2); EVERY=(10 10 10 30 30 30); i=${SLURM_ARRAY_TASK_ID}
DAYS=(60 60 60 120 120 120)
# Re-running after preemption resumes from the latest checkpoint.
python -m research.h5_strategic.rl_prosumer --steps "${STEPS:-20000000}" --n-envs 8 \
    --seed "${SEEDS[$i]}" --every "${EVERY[$i]}" --days "${DAYS[$i]}"
