#!/bin/bash
# S3: four algorithms learn to play a prosumer. 4 algorithms x 3 discount factors x 3 seeds = 36 tasks, CPU only.
# Every task trains for exactly 2 hours on 8 CPUs, plus about 15 minutes of tests. Needs prepare.sbatch:
#   S=research/s3_prosumer_network/slurm
#   P=$(sbatch --parsable $S/prepare.sbatch)
#   sbatch --dependency=afterok:${P%%;*} --kill-on-invalid-dep=yes $S/compare.sbatch
# A task that was stopped starts again from the beginning. A finished task is not repeated.
# Results: research/s3_prosumer_network/results/compare/*.json, 36 files. Table:
#   python -m research.s3_prosumer_network.train --table        # results/compare.md
#SBATCH --job-name=s3-compare
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=05:00:00
#SBATCH --requeue
#SBATCH --array=0-35

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, torch, stable_baselines3, sb3_contrib" || { echo "a package is missing"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
ALGOS=(ppo td3 sac crossq); GAMMAS=(0.99 0.999 0.9999); k=${SLURM_ARRAY_TASK_ID}
python -u -m research.s3_prosumer_network.train --algo "${ALGOS[$((k % 4))]}" --gamma "${GAMMAS[$((k / 4 % 3))]}" \
  --seed "$((k / 12))" --minutes 120 --threads "${SLURM_CPUS_PER_TASK}"
