#!/bin/bash
# S2, pilot: SUBMIT THIS FIRST. Experiment 1 with 100 prosumers, 5 markets, all tariffs, judged on 10 years.
# It checks that everything runs on the cluster, and gives first results. My estimate: 20 to 40 minutes per task.
# From the energy-net repo root:
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/pilot.sbatch
# Then copy research/s2_continuous_game/results/ to the PC, and there:
#   python -m research.s2_continuous_game.run --table
#SBATCH --job-name=s2-pilot
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel" || { echo "missing: numba, scipy or clarabel"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
if [ "${SLURM_ARRAY_TASK_ID}" = 0 ]; then       # tests once, and the error of the best responses
  python -m pytest research/s2_continuous_game/test_continuous.py -q -p no:cacheprovider
  python -m research.s2_continuous_game.check_solver --people 12 --days 60
fi
python -u -m research.s2_continuous_game.run --n 100 --seed "${SLURM_ARRAY_TASK_ID}" --years 10
