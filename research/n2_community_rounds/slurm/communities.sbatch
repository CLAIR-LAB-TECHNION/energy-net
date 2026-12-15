#!/bin/bash
# N2: community Pareto rounds (THEORY.md N2.1-N2.2): one net-billing community (smooth and
# polyhedral private costs) and the three-level ISO -> aggregator -> member market.
# Array: 5 seeds (markets), 40 rounds each.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/n2_community_rounds/slurm/communities.sbatch
# Results: research/n2_community_rounds/results/communities_seed<S>.md
#SBATCH --job-name=n2-communities
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --requeue
#SBATCH --array=0-4

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

python -m research.n2_community_rounds.communities --seed "${SLURM_ARRAY_TASK_ID}" --rounds 40
