#!/bin/bash
# H8, experiments A and A2 (README.md): planners with different patience, against Theorem 1.
# 10 markets, both settings, both shares: 80 + 36 cases per market. CPU only.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/h8_learning_prosumers/slurm/patience.sbatch
# Then copy results/patience_seed*.jsonl and results/threshold_seed*.jsonl to the same folder on the
# PC and run there
#   python -m research.h8_learning_prosumers.patience --table
#   python -m research.h8_learning_prosumers.threshold --table
# Finished cases are kept, so a stopped or requeued task continues where it was.
#SBATCH --job-name=h8-patience
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=12
#SBATCH --mem=12G
#SBATCH --time=06:00:00
#SBATCH --requeue
#SBATCH --array=0-9%5

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
s=${SLURM_ARRAY_TASK_ID}
python -m research.h8_learning_prosumers.patience --settings new year --shares 0.3 0.6 \
    --seeds "$s" --workers "${SLURM_CPUS_PER_TASK}" --file "patience_seed$s.jsonl"
python -m research.h8_learning_prosumers.threshold --settings new year --shares 0.3 0.6 \
    --seeds "$s" --workers "${SLURM_CPUS_PER_TASK}" --file "threshold_seed$s.jsonl"
