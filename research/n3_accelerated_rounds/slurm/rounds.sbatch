#!/bin/bash
# N3: accelerated Pareto rounds (THEORY.md N3.1-N3.3): plain, FISTA, AP alpha=4, budget-safe,
# backtracking and gradient-restart references, each with exact per-round IR.
# Array: 5 seeds x 2 status quos (tou, flat); 30 prosumers, 40 rounds, curvature c in {0.1, 1, 3, 10}.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/n3_accelerated_rounds/slurm/rounds.sbatch
# Results: research/n3_accelerated_rounds/results/rounds_slurm_seed<S>_<status>.md
#SBATCH --job-name=n3-rounds
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=06:00:00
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

python -m research.n3_accelerated_rounds.rounds --seed "${SEED}" --status "${STATUS}" \
    --n 30 --rounds 40 --curvatures 0.1,1,3,10 --tag "slurm_seed${SEED}_${STATUS}"
