#!/bin/bash
# H5 with thousands of prosumers that all plan (rules: research/h5_strategic/LARGE_MARKET.md).
# CPU only. large_market.sh submits a reduced set of these tasks. The full design, from the
# energy-net repo root, after mkdir -p logs:
#   sbatch --export=ALL,PART=pilot     --array=0-79  research/h5_strategic/slurm/large_market.sbatch
#   sbatch --export=ALL,PART=main      --array=0-39  research/h5_strategic/slurm/large_market.sbatch
#   sbatch --export=ALL,PART=huge      --array=0-7   research/h5_strategic/slurm/large_market.sbatch
#   sbatch --export=ALL,PART=spread    --array=0-5   research/h5_strategic/slurm/large_market.sbatch
#   sbatch --export=ALL,PART=coalition --array=0-5   research/h5_strategic/slurm/large_market.sbatch
# Afterwards:  python -m research.h5_strategic.large_market --table
# Finished cases are kept, so a stopped or requeued task continues where it was.
#SBATCH --job-name=h5-large
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --requeue

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
conda activate "${CONDA_ENV:-energy-net}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

i=${SLURM_ARRAY_TASK_ID}
grids=(tight standard); scenarios=(stay move); shares=(0.3 0.6)
run() { python -m research.h5_strategic.large_market --workers "${SLURM_CPUS_PER_TASK}" "$@"; }
setting() {   # the 8 settings, numbered 0-7
  echo --grid "${grids[$(($1 / 4))]}" --scenario "${scenarios[$(($1 / 2 % 2))]}" --share "${shares[$(($1 % 2))]}"
}

case "${PART:?set PART to pilot, main, huge, spread or coalition}" in
  pilot)     run $(setting $((i / 10))) --n 1000 --seed $((100 + i % 10)) ;;
  main)      run $(setting $((i / 5))) --n 10000 --seed $((i % 5)) ;;
  huge)      extra=(); [ $((i / 2 % 2)) -eq 1 ] && extra=(wait:whole)
             run $(setting "$i") --n 50000 --seed 0 --cases known:day frozen:whole own30:whole ${extra[@]+"${extra[@]}"} ;;
  spread)    sizes=(100 1000 10000)
             run --grid "${grids[$((i / 3))]}" --scenario stay --share 0.6 --days 60 --seed 0 \
                 --n "${sizes[$((i % 3))]}" --private $(seq 0 19) --cases frozen:whole own30:whole ;;
  coalition) run --grid "${grids[$((i / 3))]}" --scenario stay --share 0.6 --n 10000 --seed $((i % 3)) --coalition ;;
  *)         echo "unknown PART=$PART" >&2; exit 2 ;;
esac
