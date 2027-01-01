#!/bin/bash
# S2, experiment 3, final test: the policies trained by learn.sbatch, unchanged, on new groups of 1,000 prosumers.
# 5 policies x 5 groups. CPU only. My estimate from small local runs: 3 to 6 hours per task.
# Task k needs the finished training of task k. Submit both together, from the energy-net repo root:
#   id=$(sbatch --parsable research/s2_continuous_game/slurm/learn.sbatch)
#   sbatch --dependency=aftercorr:$id --kill-on-invalid-dep=yes research/s2_continuous_game/slurm/learn_test_1000.sbatch
# Results: research/s2_continuous_game/results/ppo_2/groups_1000_*.jsonl. Finished groups are kept.
# Table: python -m research.s2_continuous_game.learn --table
#SBATCH --job-name=s2-learn-test
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=24
#SBATCH --mem=48G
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
python -u -m research.s2_continuous_game.learn --seed "${SLURM_ARRAY_TASK_ID}" --test 1000 --tests 5
