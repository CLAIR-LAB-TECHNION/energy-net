#!/bin/bash
# H7: announced days, secret checks and a fine. 10 markets, both settings, with and without a
# drifting profile, all rules. One task per market, 344 cases, about 1 hour. CPU only.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/h7_checked_days/slurm/run.sbatch
# When all tasks are done:
#   python -m research.h7_checked_days.run --table        # writes results/summary.md
# Finished cases are kept, so a stopped or requeued task continues where it was.
#SBATCH --job-name=h7-checked
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-9%4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=${SLURM_ARRAY_TASK_ID}
python -m research.h7_checked_days.run --settings year new --profiles 0.25 0 --shares 0.3 0.6 \
    --seeds "$s" --extra --workers "${SLURM_CPUS_PER_TASK}" --file "runs_seed$s.jsonl"
