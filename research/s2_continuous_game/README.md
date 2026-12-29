# S2: the continuous price game, at scale

**Aim.** A safe and robust grid in which every participant is close to its optimum: the ISO in revenue, each prosumer in cost.

**The game.** In every half hour, the ISO posts a buying and a selling price. Prosumers with batteries, solar panels and electric cars respond. Bills also contain a quadratic penalty on the change from a personal baseline. The reference tariff (0.64 per kWh bought, 0.48 per kWh sold) always stays open. Money is in units without a real counterpart. We ignore all regulation.

## Decisions agreed with the user (29 December 2026)

| Topic | Decision |
|---|---|
| Time | steps of half an hour |
| Continuous | battery use, car charging, prices, weather, shortage, energy levels |
| Prices react to | stage 1: time, weather, shortage. Stage 2: also recent total demand and forecasts, with the full method of Oracles & Followers: one prosumer network learns to respond to any tariff, and is checked against stage 1. Then the ISO learns against this network |
| Panels | The ISO knows the weather. It never sees real production, and estimates the panels from the meter and the weather. Real production varies randomly, and only the prosumer sees it |
| Data | synthetic for now, a London data set follows |
| Shortages | 0.002% of all energy is not served under the reference tariff |
| Size | design with 1,000 prosumers, final check with 10,000 |

**Open, both versions are computed:** may the ISO take a joining fee? Does the ISO know who has panels?

## What is computed how

| Part | Method | Error |
|---|---|---|
| Best response of a prosumer | value function at 21 battery levels, 5 weathers, 6 shortage values, linear in between. Decisions are continuous and computed at the real state of every step | `check_solver.py`: 0.23 per day above a bound that knows the whole future, for savings of 1.56 per day (7 prosumers, 40 days). With the reference tariff 0.06 |
| Unserved energy | simulation of many years | about 100 shortages in 100 years |
| Lowest possible cost | linear program with known future, 120 days | none, a true lower bound for these days |
| Tariff | prices are moved until the prosumers together do what a planner without foresight would do | nobody knows the best tariff. The certificate bounds the distance |

**Approximations to remember**
- The search for a best response does not know the noise of its own production in advance, and plans with its mean.
- The baseline is fitted over many years. A real ISO would use one or a few months, with more random error.
- Prices are linear between 5 weather points and 6 shortage points for each half hour.

## Experiment 1: a fixed population

**Expected, written before the run** (after seeing one market with 60 prosumers)
1. Our tariff reaches 40 to 60% of the planner's benefit, less than in the proof of concept (81%), because prosumers influence their baselines.
2. If the ISO knew the size of the panels, it would reach at least 10 points more.
3. If the ISO does not know who has panels, it loses little more, because most of the loss comes from homes with panels.
4. Without the penalty, and with prices equal to marginal cost, most of the benefit is lost.
5. Without the reliability limit, more energy goes unserved than under the reference tariff in at least one market.
6. Not knowing the batteries costs the ISO less than 15% of its profit.
7. (Added after one market showed 0.55 against 0.88 when the panels are known.) Prices with the same average on every day repair part of the loss, because carrying energy between cloudy and sunny days then earns nothing by itself.

A first local run was stopped and deleted. The ISO had chosen its fee with less careful best responses than those used to judge it, so its fee was wrong.

## Experiment 2: sudden changes

**Expected, written before the run**
1. With many changes, never designing again costs at least 5% of the ISO's profit. (In the proof of concept it cost nothing. There, prosumers could not influence their baselines, and 20 prosumers were too few to see a shift of the whole population.)
2. The certificate rule reaches at least 95% of the profit of a new design every month, with at most a third of the designs.
3. The more the population moves away, the larger the gain from a new design.

## Experiment 3: RL for the ISO

**Expected, written before the run**
1. PPO starts from our tariff and improves the ISO's profit on new populations by less than 10%.
2. It comes closer to a new design for each population than the fixed tariff does.

If PPO brings nothing here, this is a result too: then stage 1 does not need RL, and RL has to show its value in stage 2.

## Run

```
python -m pytest research/s2_continuous_game                              # tests
python -m research.s2_continuous_game.check_solver                        # error of the best responses
python -m research.s2_continuous_game.run --n 100 --seed 0 --years 10     # small, local
sbatch research/s2_continuous_game/slurm/fixed_1000.sbatch                # experiment 1
sbatch research/s2_continuous_game/slurm/changes_1000.sbatch              # experiment 2
sbatch research/s2_continuous_game/slurm/learn.sbatch                     # experiment 3
sbatch research/s2_continuous_game/slurm/fixed_10000.sbatch               # final check, after experiment 1
python -m research.s2_continuous_game.run --table                         # tables
python -m research.s2_continuous_game.changes --table
```
