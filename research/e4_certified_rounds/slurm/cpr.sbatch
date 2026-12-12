#!/bin/bash
# E4: certified Pareto rounds across markets and reliability margins (THEORY.md section 4).
# Array: 5 seeds x 2 status quos (flat, tou) x 3 margins (0.25, 1, 4 kWh above the status-quo EUE).
# Each task runs every rule (cpr-exact, cpr-ball, oracle, oracle-w, fixed:0.1/1/10/100) for 30
# billed rounds; the exact cone programs run in parallel on the task's CPUs.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/e4_certified_rounds/slurm/cpr.sbatch
# Then:   python -m research.e4_certified_rounds.summarize_slurm
#SBATCH --job-name=e4-cpr
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-29

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1   # one solver thread per worker process

STATUSES=(flat tou)
MARGINS=(0.25 1 4)
i=${SLURM_ARRAY_TASK_ID}
SEED=$(( i / 6 ))
STATUS=${STATUSES[$(( (i % 6) / 3 ))]}
MARGIN=${MARGINS[$(( i % 3 ))]}

python -m research.e4_certified_rounds.cpr --seed "${SEED}" --status "${STATUS}" \
    --margin "${MARGIN}" --workers "${SLURM_CPUS_PER_TASK}" \
    --tag "slurm_seed${SEED}_${STATUS}_m${MARGIN}"
