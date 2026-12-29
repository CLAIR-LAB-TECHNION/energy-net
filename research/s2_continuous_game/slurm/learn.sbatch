#!/bin/bash
# S2, experiment 3: PPO for the ISO against best responses, 60 prosumers per episode, 8 episodes at a time, 5 seeds. CPU only.
# At the end, 20 new groups of 60 prosumers are tested. The final test with 1,000 prosumers is learn_test_1000.sbatch.
# My estimate from small local runs: 6 to 12 hours per task. Submit it after pilot.sbatch has worked.
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/learn.sbatch
# Results in research/s2_continuous_game/results/ppo/: seed*_final.zip (policy), seed*_base.npz (tariff it starts from),
# groups_60_*.jsonl (tests), seed*.monitor.csv (learning curves). A finished training is not repeated. A training that
# was stopped starts again from the beginning.
#SBATCH --job-name=s2-learn
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel" || { echo "missing: numba, scipy or clarabel"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
python -u -m research.s2_continuous_game.learn --seed "${SLURM_ARRAY_TASK_ID}" --episodes 4000 --n 60 --envs 8
