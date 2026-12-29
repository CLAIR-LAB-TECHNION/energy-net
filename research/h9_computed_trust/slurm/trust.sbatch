#!/bin/bash
# H9: trust computed from the battery size. 10 markets, all new and half new, two flexible shares,
# 8 rules. One task per market, 32 cases of 2 to 5 minutes, so roughly 10 to 20 minutes. CPU only.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/h9_computed_trust/slurm/trust.sbatch
# When all tasks are done, copy results/runs_seed*.jsonl to the same folder on the PC, and there:
#   python -m research.h9_computed_trust.run --table
# Finished cases are kept, so a stopped or requeued task continues where it was.
#SBATCH --job-name=h9-trust
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=12
#SBATCH --mem=12G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-9%5

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=${SLURM_ARRAY_TASK_ID}
python -m research.h9_computed_trust.run --seeds "$s" --workers "${SLURM_CPUS_PER_TASK}" \
    --file "runs_seed$s.jsonl"
