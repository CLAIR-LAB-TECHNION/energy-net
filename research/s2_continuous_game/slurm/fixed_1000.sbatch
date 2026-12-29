#!/bin/bash
# S2, experiment 1: fixed population, 1,000 prosumers, 5 markets, all methods, judged on 100 years. CPU only.
# My estimate from small local runs: 3 to 5 hours per task. Submit it after pilot.sbatch has worked.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/fixed_1000.sbatch
# Then copy research/s2_continuous_game/results/ to the PC, and there:
#   python -m research.s2_continuous_game.run --table
# Finished methods are kept, so a stopped task continues where it was.
#SBATCH --job-name=s2-fixed
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel" || { echo "missing: numba, scipy or clarabel"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
python -u -m research.s2_continuous_game.run --n 1000 --seed "${SLURM_ARRAY_TASK_ID}" --years 100
