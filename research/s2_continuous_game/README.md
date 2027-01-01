# S2: the continuous price game, at scale

**Aim.** A safe and robust grid in which every participant is close to its optimum: the ISO in revenue, each prosumer in cost.

**The game.** In every half hour, the ISO posts two prices: what it charges and what it pays, which is always less. Prosumers with batteries, solar panels and electric cars respond. **Every tariff contains a quadratic penalty** on the change from a personal baseline, so that batteries do not all act in the same moment. A **base tariff** with fixed prices (0.64 and 0.48 per kWh) and the same penalty always stays open. All results are compared with it. Money is in units without a real counterpart. We ignore all regulation.

The exact decision problems are in [FORMULATION.md](FORMULATION.md), all assumptions in [ASSUMPTIONS.md](ASSUMPTIONS.md), the proofs in [THEORY.md](THEORY.md).

## Decisions agreed with the user (29 December 2026)

| Topic | Decision |
|---|---|
| Time | steps of half an hour |
| Continuous | battery use, car charging, prices, weather, shortage, energy levels |
| Who sees what | Everybody: time, weather, prices. Only the ISO: the shortage and all meters. Future weather and shortages are known only by their distribution (decided on 1 January 2027, prosumers saw the shortage before) |
| Prices react to | stage 1: time, weather, shortage. Stage 2: also recent total demand and forecasts, with the full method of Oracles & Followers: one prosumer network learns to respond to any tariff, and is checked against stage 1. Then the ISO learns against this network |
| Panels | The ISO knows the weather. It never sees real production, and estimates the panels from the meter and the weather. Real production varies randomly, and only the prosumer sees it |
| Data | synthetic for now, a London data set follows |
| Prices | The ISO pays less than it charges and chooses the gap, from 0.02 to 0.16. Nobody is forbidden to sell |
| Choice | between two contracts, the new tariff and the base tariff. Both have the penalty |
| Shortages | At most 0.002% of all energy may stay unserved. One kWh that is not served costs 25.6 (40 home prices). The weight of unserved energy in the generation plan rises until the limit holds |
| Growth | Power plants grow with the real demand. The ISO is not told who buys what, and plans from the meter readings of the month before |
| Battery wear | 0.06 per kWh charged and per kWh discharged, one test with 0.15 |
| Size | design with 1,000 prosumers, final check with 10,000. RL trains with groups of 60, because every episode needs new best responses, and is then tested on new groups of 1,000 (agreed on 30 December 2026) |

**Fee and participation, decided on 1 January 2027:** the ISO takes the most profitable flat amount. How many prosumers take part is a measure of how worthwhile the new tariff is for them. It is reported, and is not a condition. In the runs with 1,000 prosumers, 69% took part. 81% own a battery, and in the market that we checked nobody without a battery gains enough to pay the fee of about 1.50 per day, so this is about 85% of the battery owners. (An earlier rule asked for 80% of all prosumers. It was dropped before its results were known. They are in `results/fee_80_2027-01-01`: with 1,000 prosumers, ISO +0.44, prosumers +0.51, 78% of the planner, and with 10,000 prosumers +0.45, +0.55, 84%.)

## What is computed how

| Part | Method | Error |
|---|---|---|
| What prices tell about the shortage | exact calculation from all prices posted so far (`game.believed`). Where several shortages fit a price, each counts with its probability | planning assumes that the next price will show the shortage. Cost against prosumers that see it: below 0.0001 per day for three designed tariffs, where the price shows the shortage exactly in 92% of the steps. 0.08 for marginal cost prices (43% of the steps), which nobody chose |
| Best response of a prosumer | value function at 21 battery levels, 5 weathers, 6 shortage values, interpolated in between. Decisions are continuous and computed at the real state of every step | `check_solver.py` compares it with a bound that knows the whole future. The pilot job writes the numbers for the present game |
| Unserved energy | simulation of many years | about 100 shortages in 100 years |
| Lowest possible cost | linear program with known future, 120 days | none, a true lower bound for these days |
| Tariff | prices are moved until the prosumers together do what a planner without foresight would do | nobody knows the best tariff. The certificate bounds the distance |

**Approximations to remember**
- The search for a best response does not know the noise of its own production in advance, and plans with its mean.
- The baseline is fitted over many years. A real ISO would use one or a few months, with more random error.
- Prices are interpolated between 5 weather points and 6 shortage points for each half hour.

## Experiment 1: a fixed population

**Expected, written on 29 December 2026 before the run,** after the changes of that evening
1. Our tariff reaches 40 to 70% of the planner's benefit.
2. If the ISO knew the size of the panels, it would reach at least 10 points more, because then prosumers cannot influence this part of their baseline.
3. Prices equal to marginal cost, even with the penalty, lose most of the benefit.
4. Without the rising weight, more than 0.002% of all energy stays unserved in at least one market.
5. Not knowing the batteries costs the ISO less than 15% of its profit.
6. Without a joining fee, prosumers save more and the ISO earns much less, maybe nothing.
7. With battery wear of 0.15, the grid benefit falls by more than half.
8. Homes with only a battery sell little, less than 0.5 kWh per day.

## Experiment 2: sudden changes

**Expected, written before the run**
1. With many changes, never designing again costs at least 5% of the ISO's profit. (In the proof of concept it cost nothing. There, prosumers could not influence their baselines, and 20 prosumers were too few to see a shift of the whole population.)
2. The certificate rule reaches at least 95% of the profit of a new design every month, with at most a third of the designs.
3. The more the population moves away, the larger the gain from a new design.

## Experiment 3: RL for the ISO

**Expected, written before the run**
1. PPO starts from our tariff and improves the ISO's profit on new populations by less than 10%.
2. It comes closer to a new design for each population than the fixed tariff does.
3. Final test on groups of 1,000 prosumers, expected on 30 December 2026 before the run: the learned tariff keeps its advantage. How much more the ISO earns with it than with the fixed tariff differs by less than 0.05 per prosumer and day from the result on groups of 60.

If PPO brings nothing here, this is a result too: then stage 1 does not need RL, and RL has to show its value in stage 2.

**Result of the first run (31 December 2026):** PPO ended below the fixed tariff for all five seeds (ISO +0.61 against +0.88 on groups of 1,000, `results/learn.md`). Expectations 1 to 3 were not met.

**Second run, expected on 1 January 2027 before the run.** The changes are listed at the top of `learn.py`: less noise by a fixed schedule, three times as many episodes, the fee follows from the prices, and the ISO sees estimated panels.
1. The learned tariff is not worse than the fixed tariff: the difference in the ISO's profit on groups of 1,000 is above -0.05.
2. It is also not clearly better: below +0.05. A new design for each group brought nothing either, so there is little to learn in this market.
3. At least 65% of the prosumers take part with each of the three tariffs.
If the difference stays below -0.05, noise was not the reason, and we look at the learning method itself.

## Run

Only tests and tiny trials run on the PC. Everything else is a job for the cluster. **[CLUSTER.md](CLUSTER.md) has the full instructions for a Claude Code session on the cluster.**

```
python -m pytest research/s2_continuous_game                              # tests
python -m research.s2_continuous_game.check_solver                        # error of the best responses
python -m research.s2_continuous_game.check_solver --prices               # cost of seeing only prices, not the shortage
sbatch research/s2_continuous_game/slurm/pilot.sbatch                     # first: tests and 100 prosumers, 20 to 40 minutes
sbatch research/s2_continuous_game/slurm/fixed_1000.sbatch                # experiment 1
# slurm/marginal.sbatch: do not run. The price search of run.marginal does not settle (checked on 1 January 2027 with 60
# prosumers): the posted price differs by 5.2 per kWh on average from the marginal cost of the load that it causes. So its
# results (-68.5 for the ISO, 3 to 5% unserved energy) say nothing about marginal cost prices.
sbatch research/s2_continuous_game/slurm/changes_1000.sbatch              # experiment 2
sbatch research/s2_continuous_game/slurm/learn.sbatch                     # experiment 3, second run, training with groups of 60
sbatch research/s2_continuous_game/slurm/learn_test_1000.sbatch           # experiment 3, final test with 1,000, after learn
sbatch research/s2_continuous_game/slurm/fixed_10000.sbatch               # final check, after experiment 1
python -m research.s2_continuous_game.run --table                         # tables
python -m research.s2_continuous_game.changes --table
python -m research.s2_continuous_game.learn --table
```
