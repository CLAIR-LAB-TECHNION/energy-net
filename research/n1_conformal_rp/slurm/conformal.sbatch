#!/bin/bash
# N1: conformal revealed-preference sets for approximately optimal prosumers (THEORY.md N1.1-N1.3).
# Array: 5 seeds; each task runs every controller (exact, dayvary, mpc, rule) under the three test
# regimes (log, curv, peak) with 8 households, |D1| = |D2| = 40 days, 40 test days, 10 splits.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/n1_conformal_rp/slurm/conformal.sbatch
# Results: research/n1_conformal_rp/results/run_seed<S>.md
#SBATCH --job-name=n1-conformal
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m research.n1_conformal_rp.run --seed "${SLURM_ARRAY_TASK_ID}" --alpha 0.1
