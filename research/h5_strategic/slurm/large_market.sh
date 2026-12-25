#!/bin/bash
# Submit and follow the large-market experiment. Run from the energy-net repo root:
#   bash research/h5_strategic/slurm/large_market.sh COMMAND
#
#   check      environment and cluster limits (seconds, on the login node)
#   test       the H5 tests, as one short job
#   first      one pilot task, to measure the speed
#   pilot      the other 79 pilot tasks        \  both are needed for the verdict
#   main       40 markets of 10,000 prosumers  /
#   huge       8 markets of 50,000 prosumers
#   spread     redrawn prosumers, against Theorem H5.6
#   coalition  coalitions when prices react, against Theorem H5.8
#   rl         prosumers that learn with PPO (separate experiment)
#   status     queue, finished cases, errors
#   table      write and print results/large_summary.md
#
# Extra sbatch options go into OPTS, for example smaller nodes or a partition:
#   OPTS="--cpus-per-task=16 --partition=NAME" bash research/h5_strategic/slurm/large_market.sh first
# DRY=1 prints the sbatch commands and submits nothing.
set -euo pipefail
[ -f research/h5_strategic/large_market.py ] || { echo "run this from the energy-net repo root" >&2; exit 2; }
mkdir -p logs
here=research/h5_strategic
read -r -a opts <<< "${OPTS:-}"

submit() { if [ -n "${DRY:-}" ]; then echo sbatch "$@"; else sbatch "$@"; fi; }
part()   { submit --export=ALL,PART="$1" --array="$2" ${opts[@]+"${opts[@]}"} $here/slurm/large_market.sbatch; }
use_env() {
  source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
  conda activate "${CONDA_ENV:-energy-net}"
}

case "${1:-}" in
  check)
    use_env
    python -c "import sys, numpy, scipy, clarabel; print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| clarabel', clarabel.__version__)"
    python -c "import research.h5_strategic.large_market; print('experiment code imports')"
    sinfo -o "%P %a %l %D %c %m" ;;
  test)
    submit --job-name=h5-test --output=logs/%x_%j.out --cpus-per-task=4 --mem=16G --time=01:00:00 ${opts[@]+"${opts[@]}"} \
      --wrap ". \"\${CONDA_SH:-\$HOME/miniconda3/etc/profile.d/conda.sh}\" && conda activate \"\${CONDA_ENV:-energy-net}\" && python -m pytest $here -q" ;;
  first)     part pilot 0 ;;
  pilot)     part pilot 1-79 ;;
  main)      part main 0-39 ;;
  huge)      part huge 0-7 ;;
  spread)    part spread 0-5 ;;
  coalition) part coalition 0-5 ;;
  rl)        submit ${opts[@]+"${opts[@]}"} $here/slurm/rl_prosumer.sbatch ;;
  status)
    squeue -u "$USER" -n h5-large,h5-test,h5-rl || true
    done_in() { find $here/results/large -name "$1" 2>/dev/null | wc -l; }
    echo "finished cases: pilot $(done_in '*_n1000_d360_*_s1[0-9][0-9]_*.npz') of 960, main $(done_in '*_n10000_d360_*_p0_*[a-z].npz') of 480, huge $(done_in '*_n50000_*.npz') of 28"
    echo "logs with an error:"; grep -lE "Traceback|Killed|oom|CANCELLED|DUE TO TIME" logs/h5-*.err 2>/dev/null || echo "  none" ;;
  table)     use_env; python -m research.h5_strategic.large_market --table ;;
  *)         sed -n '2,22p' "$0"; exit 2 ;;
esac
