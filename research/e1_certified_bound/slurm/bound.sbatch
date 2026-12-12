#!/bin/bash
# E1: certified bound for constrained storage control, across sample draws and model variants.
# Array: 5 seeds (new training and test paths) x 5 variants of the storage model
# (base, small_battery, large_battery, frequent_outages, noisy_demand; see VARIANTS in bound.py).
# Each task checks weak duality path by path and the certified gaps of all 13 policies.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/e1_certified_bound/slurm/bound.sbatch
# Results: research/e1_certified_bound/results/bound_slurm_<variant>_seed<S>.md
#SBATCH --job-name=e1-bound
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-24

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

VARIANTS=(base small_battery large_battery frequent_outages noisy_demand)
i=${SLURM_ARRAY_TASK_ID}
SEED=$(( i / 5 ))
VARIANT=${VARIANTS[$(( i % 5 ))]}

python -m research.e1_certified_bound.bound --seed "${SEED}" --variant "${VARIANT}" \
    --tag "slurm_${VARIANT}_seed${SEED}"
