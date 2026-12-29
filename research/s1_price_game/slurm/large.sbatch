#!/bin/bash
# S1: experiments E1 and E2 with 200 prosumers and with the present chances of changes. CPU only.
# Task 0 to 4: E1 on market 0 to 4. Task 5 to 9: E2 on market 0 to 4, three scenarios, two years.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/s1_price_game/slurm/large.sbatch
# Then copy research/s1_price_game/results/e?_large*.jsonl to the PC, and there:
#   python -m research.s1_price_game.run --table
#   python -m research.s1_price_game.changes --table
#SBATCH --job-name=s1-large
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --array=0-9

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -c "import numba" || { echo "numba is missing: conda install numba"; exit 1; }
k=${SLURM_ARRAY_TASK_ID}
if [ "$k" -lt 5 ]; then
  python -m research.s1_price_game.run --n 200 --seeds "$k" --workers 12 --file "e1_large$k.jsonl"
else
  python -m research.s1_price_game.changes --n 200 --months 24 --seeds "$((k - 5))" --workers 3 \
      --scenarios "as today" "five times as many" "fast electrification" --file "e2_large$((k - 5)).jsonl"
fi
