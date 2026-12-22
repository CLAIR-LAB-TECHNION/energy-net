#!/bin/bash
# R2: re-evaluate trained policies on the held-out shifts (base, outage x1.5, adoption
# share 0.45, 5% forecast error), e.g. after plugging in MPAC or changing the shifts.
# Same array layout as train.sbatch; tasks without a trained model fail fast.
# Submit from the energy-net repo root:   sbatch research/r2_rp_shield/slurm/eval.sbatch
#SBATCH --job-name=r2-eval
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-39

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

METHODS=(ppo_lagrangian ppo_shield mpac mpac_shield)
DAYS=(stationary drift)
i=${SLURM_ARRAY_TASK_ID}
python -m research.r2_rp_shield.train --method "${METHODS[$(( i % 4 ))]}" \
    --days "${DAYS[$(( i / 20 ))]}" --seed "$(( (i / 4) % 5 ))" --eval-only
