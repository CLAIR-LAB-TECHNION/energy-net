#!/bin/bash
# H6: secret measuring days, all cases with 10 markets per setting. CPU only.
# From the energy-net repo root:   mkdir -p logs && sbatch research/h6_secret_days/slurm/run.sbatch
# It writes results/runs.jsonl and results/summary.md. Finished cases are kept and skipped.
#SBATCH --job-name=h6-secret
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m research.h6_secret_days.run --part main trust --seeds 10 --workers "${SLURM_CPUS_PER_TASK}"
