#!/bin/bash
# H5: the full grid of settings, one seed per task. CPU only.
# From the energy-net repo root:   mkdir -p logs && sbatch research/h5_strategic/slurm/run.sbatch
# Afterwards:  cat research/h5_strategic/results/seed_*/runs.jsonl >> research/h5_strategic/results/runs.jsonl
#              python -m research.h5_strategic.run --table
#SBATCH --job-name=h5-grid
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-9

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1
s=${SLURM_ARRAY_TASK_ID}
for n in 20 60; do
  python -m research.h5_strategic.run --first-seed "$s" --seeds 1 --n "$n" --days 30 120 360 \
      --shares 0.3 0.6 --drifts 0.25 0.5 --behaviours day rule alone whole half coalition \
      --workers 16 --out "research/h5_strategic/results/seed_$s"
done
