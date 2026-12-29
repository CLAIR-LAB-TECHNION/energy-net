#!/bin/bash
# H7, README 5b: the average of all program days instead of announced or secret days.
# 10 markets, both settings, 9 rules, prosumers that plan the program. One task per market,
# 36 cases, roughly 15 to 30 minutes. CPU only.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/h7_checked_days/slurm/open.sbatch
# When all tasks are done, copy results/runs_open_seed*.jsonl to the same folder on the PC (it has
# the older runs that the table compares with), and there:
#   python -m research.h7_checked_days.open_table         # writes results/summary_open.md
# Finished cases are kept, so a stopped or requeued task continues where it was.
#SBATCH --job-name=h7-open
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
python -m research.h7_checked_days.run --open --settings year new --profiles 0.25 --shares 0.3 0.6 \
    --seeds "$s" --workers "${SLURM_CPUS_PER_TASK}" --file "runs_open_seed$s.jsonl"
