#!/bin/bash
# S2, experiment 3, second run: PPO for the ISO against best responses, 60 prosumers per episode, 8 episodes at a time,
# 5 seeds, 12,000 episodes. CPU only. What changed after the first run is written at the top of learn.py.
# At the end, 20 new groups of 60 prosumers are tested. The final test with 1,000 prosumers is learn_test_1000.sbatch.
# The first run needed 20 to 23 hours for 4,096 episodes. In a local test with 12 prosumers,
# an episode took 12 s, and its search for best responses alone took 30 to 55 s before. My estimate is 12 to 18 hours
# per task. A training that was stopped continues from its last checkpoint: submit the same task again.
#   mkdir -p logs && sbatch research/s2_continuous_game/slurm/learn.sbatch
# Results in research/s2_continuous_game/results/ppo_2/: seed*_final.zip (policy), seed*_base.npz (tariff it starts
# from), seed*_pool*.pkl (populations of the training), groups_60_*.jsonl (tests), seed*.monitor.csv (learning curves).
# The results of the first run stay in results/ppo.
#SBATCH --job-name=s2-learn
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel" || { echo "missing: numba, scipy or clarabel"; exit 1; }
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_CACHE_DIR="${SLURM_TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
python -u -m research.s2_continuous_game.learn --seed "${SLURM_ARRAY_TASK_ID}" --episodes 12000 --n 60 --envs 8
