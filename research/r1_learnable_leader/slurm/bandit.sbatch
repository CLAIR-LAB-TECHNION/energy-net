#!/bin/bash
# R1: bandit leader (grid-UCB over curvature x price shrink) against eta-optimal followers,
# plus the gap check on random instances. Array: 5 seeds x 3 fleet sizes = 15 tasks.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/r1_learnable_leader/slurm/bandit.sbatch
#SBATCH --job-name=r1-leader
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=06:00:00
#SBATCH --array=0-14

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

SIZES=(5 10 20)
i=${SLURM_ARRAY_TASK_ID}
seed=$(( i % 5 ))
n=${SIZES[$(( i / 5 ))]}

python -m research.r1_learnable_leader.bandit --seed "${seed}" --n "${n}" --pulls "${PULLS:-20000}" \
    --eta 0,1e-4,1e-3,1e-2,1e-1
if [ "${n}" = "10" ]; then
    python -m research.r1_learnable_leader.gap --seed "${seed}" --n "${n}"
fi
