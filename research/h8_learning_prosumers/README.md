# H8: prosumers that learn from their own bills

**Question.** What does a prosumer that looks ahead do to its baseline, and does Theorem 1 predict it? The theorems and proofs are in [THEORY.md](THEORY.md). They are the ones of the proposal (`Research proposal/`).

Nothing outside this folder is needed to delete it. It imports `h5_strategic` and `h7_checked_days`. In `h7_checked_days/model.py` the exact planner got two optional arguments: `gamma` (patience, default 1 = as before) and, in `_battery`, `end` (lowest energy at the end, default = the energy at the start, as before).

| File | What it does |
|---|---|
| [adjusted.py](adjusted.py) | the adjusted price for every baseline rule, exact |
| [planner.py](planner.py) | the best plan of a prosumer with patience $\gamma$ |
| [threshold.py](threshold.py) | experiment A2: when does moving the baseline pay? |
| [patience.py](patience.py) | experiment A: four rules, five levels of patience |
| [learner.py](learner.py) | experiment B: one PPO policy per prosumer |
| [diagnose.py](diagnose.py) | experiment C: why do learners save so little? |
| [bootstrap.py](bootstrap.py) | experiment D: less noise, and a start from a planner |
| [test_theory.py](test_theory.py), [test_learner.py](test_learner.py), [test_diagnose.py](test_diagnose.py), [test_bootstrap.py](test_bootstrap.py) | 160 tests |

**Patience** is the weight of tomorrow's costs against today's. In the files of experiments A and A2 it is given per hour, and $\gamma=(\text{per hour})^{24}$: 0.95 → 0.29, 0.99 → 0.79, 0.999 → 0.98.

**Prices** are the same for all rules and levels of patience: those after three rounds in which planners face the combined rule. So a difference between two rows comes from the rule and not from the prices.

## Experiment A2: when does moving the baseline pay? (Corollary 1a)

- **Setup.** 3 markets of new prosumers, flexible share 0.3, 53 prosumers with a battery, nine levels of patience, one measuring day in ten with full trust. The battery ends every day where it started, as the corollary assumes.
- **Both sides of (5) are computed exactly** for the best schedule that rests on all measuring days. *Ratio* = reward divided by cost, largest value over the measuring days.
- **Prediction.** Below 1 nobody uses the battery on a measuring day. Above 1 everybody does.
- **Result.** Correct for 476 of 477 plans. The exception has a ratio of 1.009 and moves 0.008 kWh, below what we count as a move (0.01 kWh). Table: [results/summary_threshold.md](results/summary_threshold.md).
- **How long must a reading count?** 0.49 full days in the median, 0.09 to 2.33 for the middle 90%. **This corrects an older note.** `h7_checked_days/README.md` said 0.2 to 0.3 full days. That estimate left out the quadratic charge.

## Experiment A: four rules, five levels of patience

- **Setup.** The same markets. Batteries may carry energy from one day to the next. We measure what the moved baseline earns a prosumer, compared with an idle battery under the same rule (cu per day).

| Patience $\gamma$ per day | 0.08 | 0.29 | 0.79 | 0.98 | 1 |
|---|---|---|---|---|---|
| Measuring days, trust 1 | +0.01 | +0.03 | +1.71 | +1.96 | +1.98 |
| Average of all days, trust 0.37 | −0.59 | −0.59 | −0.58 | −0.52 | −0.47 |
| Daily totals | −0.10 | −0.10 | −0.13 | +0.17 | +0.33 |
| Combined rule, trust 0.37 | −0.71 | −0.71 | −0.71 | −0.41 | −0.19 |

**Expected before the run, and what came out**
1. *Measuring days pay from about 0.99 per hour (0.79 per day), and not at 0.9.* Held.
2. *The average of all days and the combined rule never pay.* Held on average. The largest single value under the combined rule is +0.29.
3. *Daily totals stay near zero.* **Did not hold** for patient prosumers: +0.33 cu. The theory assumes a battery without losses that ends each day where it started. Real batteries break both.
4. *No adjusted price is negative under daily totals and the combined rule, so wasting energy never pays.* **Did not hold.** In one of three markets the lowest price is −0.21 and −0.16 cu, in about 2% of the hours, on days before a very high price (4.71 cu). An earlier check without such days had found no case.

All 212 plans with $\gamma=1$ are best at their own adjusted prices (difference below 0.0001 cu per day), as Theorem 1 says.

## Experiment B: learners

- **Setup.** One PPO policy per prosumer. A step is one day. The learner sees its battery, today's prices, its expected usage against its baseline, and what its meter has shown in this block. It chooses the battery schedule of the day. Its reward is what it saves against an idle battery. It repeats its own program many times. Nobody tells it that readings move the baseline.
- **Compared with** the exact planner of the same patience, which no learner can beat.
- **Expected**
  1. Under measuring days, patient learners ($\gamma=0.99$) move their baseline and earn from it, and impatient ones ($\gamma=0.3$) do not.
  2. Under the combined rule and under daily totals, the moved baseline earns learners nothing.
  3. Learners earn less than planners.
- **First try, dropped.** With one decision per hour, learners earned at most a third of the planner's saving after 3 million steps. A reading then pays only after up to 700 steps.

**First result (27 December 2026): market 1, new prosumers, share 0.3, the first six prosumers with a battery, 200,000 days each** (about 1,700 repetitions of the program), one seed. Table: [results/summary_learners.md](results/summary_learners.md).

| Rule | Patience | Moved baseline earns, learner / planner | Saving against an idle battery, learner / planner | Battery use (kWh), learner / planner |
|---|---|---|---|---|
| Measuring days, trust 1 | 0.99 | +1.53 / +1.68 | 1.18 / 1.66 | 2.7 / 6.2 |
| Measuring days, trust 1 | 0.3 | 0.00 / +0.04 | 0.31 / 0.55 | 5.5 / 9.5 |
| Combined rule, trust 0.37 | 0.99 | −0.06 / −0.26 | 0.08 / 0.42 | 1.7 / 10.1 |

1. *Expectation 1 held for all six prosumers.* Each patient learner found out that its readings matter (0.79 to 2.84 cu per day), and no impatient one did.
2. *Expectation 2 held* for the combined rule. Daily totals were not run.
3. *Expectation 3 held.* Learners reach 71%, 55% and 18% of the planner's saving.
4. **Not good enough yet:** under the combined rule the learners hardly use their battery. The saving there is small and the quadratic charge punishes noisy actions. This has to be solved before RQ2, for example with less noise late in training or more steps. So "no harm under the combined rule" is not shown yet, because these learners do little of anything.
5. The patient learners under measuring days use less than half of the planner's energy. They learn to move their baseline first and to help the grid hardly at all.

## Experiment C: why do learners save so little under the combined rule?

No training. The same market and the same six prosumers as in experiment B.

**C1, a fair ceiling.** The planner of experiment B knows all prices and net loads of the program. We compare it with two planners that know less.

| Planner | What it knows | Later baselines |
|---|---|---|
| foresight | all prices and net loads of the program | counts them |
| seen | today, its own past, the mean prices of the next block, the rule. It replans every day, at most 40 days ahead | counts them |
| today | today only. The battery ends each day where it started | ignores them |

- For later days, *seen* expects the mean price of the next block and the mean surprise so far.
- *Today* uses nothing that the learner does not see, so a good learner should reach it.
- With $\gamma<1$, *seen* can come out slightly above *foresight*, because the table weights all days equally.

**C2, the price of exploring.** The trained policy, the foresight planner and an idle battery each repeat the program 32 times with the random actions of PPO, once with the noise after training (0.20 to 0.30 of the power limit) and once with the noise at the start (0.37). The planner is a fixed list of actions here and does not react to the noise.

**Expected before the full run** (prosumer 0 was seen while testing the code)
1. *Today* reaches more than half of *foresight* under the combined rule, and the learner less than half of *today*. Then missing knowledge does not explain the gap, and training does.
2. Under measuring days with $\gamma=0.99$, *today* reaches less than half of *foresight*, because it never moves its baseline.
3. The trained noise costs more than the 0.42 cu per day that a perfect plan saves. Then PPO mostly learns to limit the damage of its own noise.

**Accounting.** Energy that is missing at the end is bought back, as in the learner's reward. The table of experiment B leaves this out, which favors a learner by up to 0.02 cu per day.

**Result (27 December 2026).** Full tables: [results/summary_diagnose.md](results/summary_diagnose.md). Saving against an idle battery in cu per day, mean of six prosumers.

| Rule | Patience | Foresight | Seen | Today | Learner | Learner / today |
|---|---|---|---|---|---|---|
| Combined rule, trust 0.37 | 0.99 | 0.420 | 0.411 | 0.284 | 0.064 | 23% |
| Measuring days, trust 1 | 0.99 | 1.665 | 1.650 | 0.454 | 1.172 | 258% |
| Measuring days, trust 1 | 0.3 | 0.543 | 0.544 | 0.454 | 0.296 | 65% |

| Combined rule, patience 0.99 | No noise | Noise after training | Noise at the start | Hours with an empty battery (no noise) |
|---|---|---|---|---|
| Learner | 0.064 | −0.430 | −1.098 | 84% |
| Foresight planner | 0.420 | −1.098 | −2.004 | 11% |
| Idle battery | 0 | −1.629 | −2.561 | 0% |

1. *Expectation 1 held on average.* *Today* reaches 68% of *foresight*, and the learner 23% of *today*. For two of the six prosumers *today* reaches less than half (40% and 23%). Missing knowledge costs only 2% (*seen* against *foresight*).
2. *Expectation 2 held.* *Today* reaches 27%.
3. *Expectation 3 held.* The noise after training costs an idle battery 1.63 cu per day, about four times what a perfect plan saves.
4. **The learners block their own noise.** They keep the battery empty in 84% of the hours. Then random discharging does nothing. With noise they lose less than the planner's actions for all six prosumers, so they are good at what PPO trains, and bad at what we test without noise. Under measuring days, two of the six patient learners keep the battery almost full instead (87% and 89% on average).
5. **Not shown here:** that less noise repairs the training. Experiment D tests it.

## Experiment D: does less noise repair the training, and does a start from a planner help?

- **Setup.** The market, the six prosumers and the learner of experiment B, combined rule, $\gamma=0.99$. Four variants, 3 training seeds each, 2 million days: 72 learners.

| | Starts as a random network | Starts by imitating the day-by-day planner |
|---|---|---|
| **High noise**, 0.37 of the power limit at the start | about experiment B | bootstrapping alone |
| **Low noise**, 0.05 at the start | less noise alone | both |

- **Why this planner?** The day-by-day planner ignores later baselines. So it does not show the learner that readings move them, which RQ1 wants the learner to find out by itself.
- **Imitation.** The network learns the planner's action in 7,680 situations, reached with different noise. Then only the critic learns for 10 rollouts (38,400 days, counted in the 2 million), because an untrained critic would spoil the policy.
- **Two changes against experiment B**, chosen on market 0, prosumer 0. The learning rate is in proportion to the noise at the start. With low noise and the old rate, the first PPO update destroyed the policy (0.12 to −0.05 cu on market 1). And PPO stops an update that changes the policy too much, in all four variants.
- **Success, fixed before the run.** A variant repairs the training if its mean saving is at least 80% of the planner *seen*, 0.33 of 0.411 cu per day.
- **Expected**
  1. Low noise saves more than high noise, with both starts.
  2. With high noise, the start from the planner is lost: these learners end below the day-by-day planner (0.284).
  3. Only low noise with the start from the planner repairs the training.
- **Limit.** The low-noise variants also take smaller steps. A low result from a random start can mean slow learning and not a wrong goal, so the curves matter (`results/bootstrap/*/curve.jsonl`).

**Result (27 December 2026).** All 72 learners finished, 28 core hours. Full table: [results/summary_bootstrap.md](results/summary_bootstrap.md). Saving against an idle battery in cu per day, mean of six prosumers and three training seeds. For comparison: *seen* 0.411, *today* 0.284.

| Noise | Start | Saving after 200,000 days | Saving after 2 million days | Share of *seen* | At least 80%? | Hours with an empty battery |
|---|---|---|---|---|---|---|
| High | random | 0.071 | 0.185 | 45% | no | 84% |
| High | planner | 0.173 | 0.303 | 74% | no | 60% |
| Low | random | 0.123 | 0.364 | 89% | **yes** | 42% |
| Low | planner | 0.324 | 0.374 | 91% | **yes** | 23% |

1. *Expectation 1 held.* Low noise saves more than high noise with both starts. The training seeds agree: the means of one variant differ by at most 0.011 cu.
2. *Expectation 2 did not hold.* With high noise the start from the planner is lost at first (0.282 to 0.173 after 200,000 days), but the learners recover and end slightly above *today*.
3. *Expectation 3 did not hold.* Low noise repairs the training from a random start too. The start from the planner adds only 0.01 cu at the end. Its value is speed: 80% of *seen* after about 0.24 million days instead of 0.89 million.
4. **More steps alone do not repair it.** With high noise and a random start, three of the six prosumers save nothing after 2 million days, for all three seeds.
5. **Moving the baseline earns no learner anything** under the combined rule (largest value +0.002 cu per day). Unlike in experiment B, the low-noise learners do use their battery, about as much as the planners (11 to 12 kWh against 10 to 12).
6. **Weakest case.** Prosumer 3 reaches 70% of *seen* with low noise and the start from the planner, and 49% from a random start. It has little to save (0.09 cu per day).

**Not shown**
- *Noise or step size?* The low-noise variants also have a learning rate about 7 times smaller. High noise with the small rate was not run, so the repair belongs to both changes together.
- *Can low-noise learners still find out that readings move the baseline?* Only the combined rule was run, where moving never paid. Before RQ1 the same learners have to run under measuring days.
- One market, six prosumers, tested on the program they were trained on.

## Commands (from the energy-net repo root)

```
python -m pytest -q research/h8_learning_prosumers
python -m research.h8_learning_prosumers.threshold                 # about 10 minutes, 4 workers
python -m research.h8_learning_prosumers.patience --settings new --shares 0.3 --seeds 0 1 2
sbatch research/h8_learning_prosumers/slurm/patience.sbatch        # experiments A and A2, 10 markets
sbatch research/h8_learning_prosumers/slurm/learners.sbatch        # experiment B
python -m research.h8_learning_prosumers.patience --table          # after copying results back
python -m research.h8_learning_prosumers.threshold --table
python -m research.h8_learning_prosumers.learner --table
python -m research.h8_learning_prosumers.diagnose --ceiling --workers 4   # C1, a few minutes on a PC
python -m research.h8_learning_prosumers.diagnose --noise --workers 4     # C2, needs the policies in results/ppo
sbatch research/h8_learning_prosumers/slurm/bootstrap.sbatch       # experiment D
python -m research.h8_learning_prosumers.bootstrap --table         # after copying results/bootstrap back
```

## Limits

- Prices do not react to the learners.
- A learner is tested on the program on which it was trained. New weather comes later.
- Experiments A and A2 ran for new prosumers at flexible share 0.3 only. The cluster job covers both settings and both shares.
