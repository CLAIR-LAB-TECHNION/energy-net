#!/bin/bash
# S2, experiment 2: sudden changes with 1,000 prosumers. CPU only.
# Task 0 to 4: two years, fast electrification. 5 to 9: five times as many changes. 10 to 14: how far can the
# population move? Market = task modulo 5.
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/changes_1000.sbatch
# Then on the PC: python -m research.s2_continuous_game.changes --table
#SBATCH --job-name=s2-changes
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-14

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy" || { echo "missing: conda install numba scipy"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
k=${SLURM_ARRAY_TASK_ID}; s=$((k % 5))
case $((k / 5)) in
  0) python -m research.s2_continuous_game.changes --n 1000 --seed "$s" --months 24 --years 10 --scenario "fast electrification" ;;
  1) python -m research.s2_continuous_game.changes --n 1000 --seed "$s" --months 24 --years 10 --scenario "five times as many" ;;
  2) python -m research.s2_continuous_game.changes --n 1000 --seed "$s" --years 50 --far ;;
esac
