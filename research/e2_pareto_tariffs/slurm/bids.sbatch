#!/bin/bash
# E2: Pareto-improving rounds with black-box equilibrium prices from bids (THEORY.md 3.1, 6.1).
# Array: 5 seeds (markets) x 2 status quos (tou, flat); each task runs 25 pre-day rounds at
# c in {0.03, 0.1, 0.3, 1} and checks Theorem C2.1 and Proposition C2.4 against the exact
# proximal step (validation with the true device models).
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/e2_pareto_tariffs/slurm/bids.sbatch
# Results: research/e2_pareto_tariffs/results/rounds_full_bids_seed<S>_<status>.md
#SBATCH --job-name=e2-bids
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-9

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

STATUSES=(tou flat)
i=${SLURM_ARRAY_TASK_ID}
SEED=$(( i / 2 ))
STATUS=${STATUSES[$(( i % 2 ))]}

python -m research.e2_pareto_tariffs.rounds --price bids --seed "${SEED}" --status "${STATUS}"
