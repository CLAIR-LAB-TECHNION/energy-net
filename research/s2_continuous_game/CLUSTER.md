# Running all S2 jobs on the cluster

Instructions for a Claude Code session that works on the SLURM cluster over SSH. Written on 30 December 2026.

**Your task:** run the tests and all experiments of this folder, check that every result is complete, write the tables, and report. You may submit every job named here, in the order given, without asking again. Stop and report at each point marked **STOP**.

Read first: [README.md](README.md) (decisions and what we expect), then this file. You need [THEORY.md](THEORY.md) and [FORMULATION.md](FORMULATION.md) only for questions about the content.

## Rules

- **Nothing heavy on the login node.** Tests and experiments run as SLURM jobs. Only imports, `--table` and file commands may run there.
- **Do not change code, settings, seeds or job sizes** because of a result or an error. Finished cases are kept without checking the code version, so changed code would mix two experiments. If you find a bug, **STOP** and report it with the full error.
- **Do not commit, push, or delete results.** If something is in the way, rename it.
- **Never let the same task run twice at the same time.** Both copies would write to the same file.
- Do not touch jobs that you did not submit.

## Step 1: code and environment

All commands run from the `energy-net` repo root.

```bash
git status --short -uno            # changed files that git tracks? STOP, do not overwrite them
git pull --ff-only
ls research/s2_continuous_game/slurm/learn_test_1000.sbatch      # missing: the newest version was not pushed. STOP
squeue -u "$USER"                  # is an s2 job already running?
sinfo -o "%P %a %l %D %c %m"       # partitions, time limits, CPUs and memory (MB) per node
mkdir -p logs
```

**Old results.** Look at `ls -l research/s2_continuous_game/results`. Results are valid only if their job started with commit `369719f` or a later one. Compare the file times with `git reflog --date=iso`. If they are older, or if you are not sure, and no s2 job is running, move them aside:

```bash
mv research/s2_continuous_game/results "research/s2_continuous_game/results_before_$(date +%F_%H-%M)"
```

**Environment.** The job scripts load `$HOME/miniconda3/etc/profile.d/conda.sh` and activate `energy-net`. Check it:

```bash
source "${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}" && conda activate "${CONDA_ENV:-energy-net}"
python -c "import numba, scipy, clarabel, gymnasium, stable_baselines3, torch, pytest, energy_net; print('numba', numba.__version__)"
```

If a package is missing, do not change the existing environment, because other jobs may use it. Make a new one and use it for every job:

```bash
conda env create -n energy-net-s2 -f environment.yml
export CONDA_ENV=energy-net-s2     # in the same shell, before every sbatch
```

If conda is in another place, set `export CONDA_SH=/path/to/conda.sh` in the same way.

**Node size.** The jobs ask for 16 to 48 CPUs and 24 to 120 GB. If the nodes are smaller, add for example `--cpus-per-task=16` after `sbatch`. The scripts use what they get, and the results do not depend on it, apart from rounding. If a time limit in `sinfo` is shorter than 24 hours, **STOP** and report.

## Step 2: tests and pilot

```bash
sbatch research/s2_continuous_game/slurm/pilot.sbatch
```

Task 0 runs the 15 tests and measures the error of the best responses. Then all five tasks compare all tariffs with 100 prosumers. My estimate is 20 to 40 minutes per task.

Continue only if all of this holds, otherwise **STOP**:
1. `logs/s2-pilot_*_0.out` says `15 passed`.
2. `sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,ExitCode` shows `COMPLETED` for all five tasks.
3. The five files `results/fixed_100_*.jsonl` have 11 lines each, and none contains `NaN`.
4. No task took longer than 80 minutes, twice my estimate.

Then write the first table with `python -m research.s2_continuous_game.run --table`, and send a short report (Step 5). Do not wait for an answer.

## Step 3: all other jobs

```bash
S=research/s2_continuous_game/slurm
F=$(sbatch --parsable $S/fixed_1000.sbatch)
sbatch --dependency=afterok:${F%%;*} $S/fixed_10000.sbatch
L=$(sbatch --parsable $S/learn.sbatch)
sbatch --dependency=aftercorr:${L%%;*} --kill-on-invalid-dep=yes $S/learn_test_1000.sbatch
sbatch --array=0-14%5 $S/changes_1000.sbatch        # at most 5 tasks at once, to leave room for others
```

| Job | What it does | Tasks | My estimate per task | Complete when (in `results/`) |
|---|---|---|---|---|
| `fixed_1000` | experiment 1, all tariffs, 1,000 prosumers | 5 | 3 to 5 hours | `fixed_1000_*.jsonl`: 5 files, 11 lines each |
| `fixed_10000` | experiment 1, final check | 3 | 4 to 8 hours | `fixed_10000_*.jsonl`: 3 files, 3 lines each |
| `changes_1000` | experiment 2, sudden changes | 15 | 5 to 12 hours | `changes_1000_*.jsonl`: 5 files, 2 lines each. `far_1000_*.jsonl`: 5 files, 9 lines each |
| `learn` | experiment 3, second run, PPO with groups of 60 | 5 | 12 to 18 hours | `ppo_2/seed*_final.zip`: 5 files. `ppo_2/groups_60_*.jsonl`: 5 files, 20 lines each |
| `learn_test_1000` | experiment 3, the trained policies on groups of 1,000 | 5 | 3 to 6 hours | `ppo_2/groups_1000_*.jsonl`: 5 files, 5 lines each |

Together about 4,100 to 8,800 core hours. All estimates come from small runs on a PC, so compare them with the first finished lines. Every line in a log of `fixed`, and every line about a group, contains its seconds.

**While they run**
- Look at most every 30 minutes: `squeue -u "$USER"`, `sacct`, `tail -n 3 logs/s2-*.out`, and `find logs -name "s2-*.err" -size +0` for errors. Warnings in `.err` files are not errors.
- `changes_1000` saves a year of changes only at the end. Its log prints one line per month. If task 0 to 9 will not finish 12 months within 24 hours, report it early.

## Step 4: if a task fails

| What you see | What to do |
|---|---|
| `missing: numba, scipy or clarabel` | environment, Step 1 |
| `OUT_OF_MEMORY` in `sacct` | submit only this task again with twice the memory, for example `sbatch --array=3 --mem=96G SCRIPT` |
| `TIMEOUT`, `NODE_FAIL` or `PREEMPTED` | submit only this task again, `sbatch --array=3 SCRIPT`. Finished cases are skipped. A stopped PPO training continues from its last checkpoint. A stopped year of changes starts again from the beginning. After two failures of the same task, **STOP** |
| `DependencyNeverSatisfied`, or `learn_test_1000` was cancelled | first repair the job it waits for, then submit the waiting tasks again |
| a Python error, a failed test, or `NaN` | **STOP**. Report the last 30 lines of the `.err` and `.out` files |

## Step 5: tables and report

```bash
wc -l research/s2_continuous_game/results/*.jsonl research/s2_continuous_game/results/ppo_2/groups_*.jsonl
python -m research.s2_continuous_game.run --table           # results/fixed.md
python -m research.s2_continuous_game.changes --table       # results/changes.md
python -m research.s2_continuous_game.learn --table         # results/learn_2.md
tar czf "$HOME/s2_results.tgz" research/s2_continuous_game/results logs/s2-*
```

`results/` is not in git, so the user copies `s2_results.tgz` to the PC, for example with `scp`. Give the full path of the file.

**The report contains, in this order**
1. What is complete, what failed, what was repeated, and how long the jobs really took.
2. The tables.
3. Every numbered expectation of the README next to the result: met, not met, or not clear. **Report expectations that were not met first**, as plainly as the others.
4. Every tariff and group with more than 0.0020% unserved energy. "Without the rising weight" is expected to be above it. In the pilot, single values above it can be chance, because 10 years contain only about 10 shortages.
5. The line `mean distance to the bound` from the log of pilot task 0.

Do not explain a surprising result with a guess. Say that it is surprising, and what could be checked.

**Style:** short plain sentences, "prosumer" and never "household", every number with its unit, no semicolons and no em-dashes. Money has a free unit. The project ignores all regulation and uses no linear prices, so do not suggest either.
