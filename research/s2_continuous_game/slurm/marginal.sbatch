#!/bin/bash
# S2, addition to experiment 1: prices equal to marginal cost when everybody has to take part. In the first run only
# 0.1% took part, so it did not show what such prices do. 5 markets of 1,000 prosumers, CPU only.
# The runs of 30 December needed about 14 minutes per tariff with 1,000 prosumers. My estimate: 25 minutes per task.
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/marginal.sbatch
#SBATCH --job-name=s2-marginal
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel" || { echo "missing: numba, scipy or clarabel"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
python -u -m research.s2_continuous_game.run --n 1000 --seed "${SLURM_ARRAY_TASK_ID}" --years 100 \
  --methods "price = marginal cost, everybody"
