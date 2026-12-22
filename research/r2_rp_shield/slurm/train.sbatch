#!/bin/bash
# R2: safe RL with a revealed-preference shield (billed-day certified Pareto rounds).
# Array: 4 methods x 5 seeds x {identical, drifting} days = 40 tasks.
#   methods: ppo_lagrangian (no shield), ppo_shield, mpac (no shield), mpac_shield
# MPAC tasks need the lab's implementation: export MPAC_IMPL=<module>:<Class> (and its
# PYTHONPATH) before sbatch; without it they write results/<tag>/SKIPPED.txt and exit 0.
# CPU-bound (each step solves the prosumers' QPs and the certificates): 8 env processes.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/r2_rp_shield/slurm/train.sbatch
#SBATCH --job-name=r2-shield
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --requeue
#SBATCH --array=0-39

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

METHODS=(ppo_lagrangian ppo_shield mpac mpac_shield)
DAYS=(stationary drift)
i=${SLURM_ARRAY_TASK_ID}
method=${METHODS[$(( i % 4 ))]}
seed=$(( (i / 4) % 5 ))
days=${DAYS[$(( i / 20 ))]}

# Resumes from the latest checkpoint after preemption (PPO); evaluates on held-out
# markets and shifts at the end (results/<method>_<days>_s<seed>/evaluation.json).
python -m research.r2_rp_shield.train --method "${method}" --days "${days}" --seed "${seed}" \
    --steps "${STEPS:-500000}" --n-envs 8
