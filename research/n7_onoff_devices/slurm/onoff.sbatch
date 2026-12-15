#!/bin/bash
# N7: on/off appliances (THEORY.md N7.1-N7.4): Shapley-Folkman personal references vs uniform prices
# vs lagged-price rounds, exact (enumerated) best responses.
# Array: 10 seeds; each task runs N in {25, 50, 100, 200, 400, 800} x {all distinct, 5 types} and the
# N7.3 worst cases up to N = 1000.
# Submit from the energy-net repo root:   mkdir -p logs && sbatch research/n7_onoff_devices/slurm/onoff.sbatch
# Results: research/n7_onoff_devices/results/onoff_slurm_seed<S>.md
#SBATCH --job-name=n7-onoff
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --requeue
#SBATCH --array=0-9

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Activate your environment (override CONDA_ENV / CONDA_SH if yours differ).
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

S=${SLURM_ARRAY_TASK_ID}
python -m research.n7_onoff_devices.onoff --seeds "${S}" --sizes 25,50,100,200,400,800 \
    --tag "slurm_seed${S}"
