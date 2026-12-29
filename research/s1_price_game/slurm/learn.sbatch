#!/bin/bash
# S1: PPO for the ISO against exact best responses, one market per task. CPU only.
# One episode takes about 0.5 s on one core, so 200,000 episodes take 1 to 2 hours on 24 cores.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/s1_price_game/slurm/learn.sbatch
# Then copy research/s1_price_game/results/ppo/*.json to the PC.
#SBATCH --job-name=s1-learn
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=24
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import numba" || { echo "numba is missing: conda install numba"; exit 1; }
python -m research.s1_price_game.learn --seed "${SLURM_ARRAY_TASK_ID}" --steps 200000 \
    --envs "${SLURM_CPUS_PER_TASK}"
