#!/bin/bash
# E3: revealed-preference certificates on new markets, with sound noisy sets (THEORY.md 4-5).
# Array: 5 seeds (markets); each task runs every section (certificates, local steps, more data,
# bounded net-load errors at delta in {0.01, 0.02, 0.05, 0.1} kWh, the deployment loop).
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/e3_rp_certificate/slurm/certificate.sbatch
# Results: research/e3_rp_certificate/results/certificate_slurm_seed<S>.md
#SBATCH --job-name=e3-certificate
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

SEED=${SLURM_ARRAY_TASK_ID}

python -m research.e3_rp_certificate.certificate --seed "${SEED}" \
    --deltas 0.01,0.02,0.05,0.1 --tag "slurm_seed${SEED}"
