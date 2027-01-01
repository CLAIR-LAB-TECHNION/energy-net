#!/bin/bash
# S3: the tests, and the yardstick for the comparison (computed plans for 6 validation and 20 test tariffs). CPU only.
# My estimate: 15 to 30 minutes. compare.sbatch needs its results.
#   mkdir -p logs && sbatch research/s3_prosumer_network/slurm/prepare.sbatch
# Results: research/s3_prosumer_network/results/val.pkl and test.pkl
#SBATCH --job-name=s3-prepare
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, torch, stable_baselines3, sb3_contrib" || { echo "a package is missing"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
python -m pytest -q research/s3_prosumer_network
python -u -m research.s3_prosumer_network.computed --build
