#!/bin/bash
# S2, experiment 1: final check of the finished tariffs with 10,000 prosumers, 3 markets, 100 years. CPU only.
# My estimate from small local runs: 4 to 8 hours per task. Submit it after pilot.sbatch has worked.
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/fixed_10000.sbatch
#SBATCH --job-name=s2-large
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=48
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-2

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel" || { echo "missing: numba, scipy or clarabel"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
python -u -m research.s2_continuous_game.run --n 10000 --seed "${SLURM_ARRAY_TASK_ID}" --years 100 \
    --methods bounds "our tariff" "our tariff without a fee"
