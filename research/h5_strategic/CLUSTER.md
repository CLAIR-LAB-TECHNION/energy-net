# Handoff: running the large-market experiment on the cluster

For the person or the Claude Code session that runs the jobs. Written on 2026-12-25.

## Goal

Decide whether one simple tariff keeps all five guarantees when 10,000 prosumers plan a whole year. The five guarantees are protection of prosumers, ISO revenue, reliability, efficiency, and robustness of these four to planning.

An earlier verdict, "the trade-off is too easy", came from 20 and 60 prosumers and was **rejected**. It is accepted only with a proof for many prosumers and this experiment. The proof is in [THEORY.md, Section 7](THEORY.md). It is conditional, so the experiment decides.

Read first: [LARGE_MARKET.md](LARGE_MARKET.md) (design and rules), then [THEORY.md](THEORY.md) Section 7, then [large_market.py](large_market.py).

## Steps

All commands run from the `energy-net` repo root. `J` stands for `bash research/h5_strategic/slurm/large_market.sh`.

1. `J check` prints package versions and the partitions. A task asks for 32 cores and 48 GB. If nodes are smaller, set for example `OPTS="--cpus-per-task=16"` before every submit command.
2. `J test` runs the H5 tests in a job. All must pass. Read `logs/h5-test_*.out`.
3. `J first` runs one pilot task. Read `logs/h5-large_*_0.out`. Each line ends with the seconds of one case. Add them up and compare with the estimate of about 9 core hours for this task.
4. Report the measured speed and the corrected total, and wait for approval before submitting more. The estimate for `pilot` and `main` together is about 4,450 core hours.
5. `J pilot` and `J main`. They can run at the same time.
6. `J status` shows the queue, finished cases and errors. A task that was stopped can be submitted again. Finished cases are skipped.
7. `J table` writes `results/large_summary.md`. The verdict at 10,000 prosumers needs all of `pilot` and `main`.
8. After the verdict: `J huge`, `J spread`, `J coalition`, and separately `J rl`.

## Rules

- **Do not change the pass or fail rule** in LARGE_MARKET.md, and do not add seeds, settings or designs because of what the results look like. Extra runs are fine if they are labelled exploratory.
- **Nothing heavy on the login node.** Every run goes through SLURM.
- **Do not commit or push** unless asked. The user commits.
- `results/` is ignored by git. Copy `results/large_summary.md` and `results/large/` back by hand.
- **Do not edit the proposal.** It is rewritten only after the verdict is accepted.
- Report failures and rows marked "not settled" as they are.

## What to look at in the results

- **The reliable grid (`standard`) is the critical case.** In a pilot with 200 prosumers and 60 days, the ISO kept 0.29 and 0.16 cu per prosumer and day after protection (flexible share 0.3 and 0.6). A full year needs a larger discount.
- **A baseline updated from own readings (`own30`) probably fails.** In a pilot with 1,000 prosumers and 120 days, ISO profit was -0.02 cu before any discount.
- **Prices must settle.** The column "Last price change" should be at most 0.01 cu/kWh. If many rows are not settled, stop and report. More rounds (`--rounds`) would be a change of the design.

## Writing style for reports and notes

- "Prosumer", never "household". Prosumers minimize cost. Do not call them malicious, and do not write "cheating", "gaming" or "attack".
- Short itemized text, every symbol explained with units, no semicolons, no em-dashes.
