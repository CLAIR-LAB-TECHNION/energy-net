# S1: a price game between the ISO and prosumers that change (proof of concept)

> **Proof of concept only.** Weather, shortage and battery levels have a few fixed values, markets have 20 prosumers, and unserved energy is more than ten times higher than on a real grid. The continuous game for many prosumers will be in `s2_continuous_game/`. Some reasons in ASSUMPTIONS.md use laws, permits and Israeli numbers. The research ignores all regulation, so these reasons do not carry over.

**Aim.** A safe and robust grid in which every participant is close to its optimum: the ISO in revenue, each prosumer in cost.

**The game.** In every half-hour step, the ISO posts a buying and a selling price. Prosumers with batteries, solar panels and electric cars respond. Bills also contain a quadratic penalty on the change from a personal baseline, and today's tariff always stays open. Sometimes a prosumer buys a car, installs panels, or moves.

| File | Content |
|---|---|
| [THEORY.md](THEORY.md) | what we can guarantee, with proofs and earlier work |
| [ASSUMPTIONS.md](ASSUMPTIONS.md) | all assumptions, their reasons, and what breaks without them |
| `game.py`, `prosumers.py` | the market, the bills, exact best responses |
| `planner.py`, `certificate.py` | the best control without knowing the future, and the upper bound |
| `iso.py` | how the ISO finds its tariff |
| `run.py`, `changes.py`, `learners.py` | experiments E1, E2 and E3 |
| `learn.py`, `slurm/` | RL for the ISO, and jobs for the cluster |

## How the ISO finds its tariff (without RL)

1. **Plan.** A planner that controls all batteries, but does not know the future, says how much energy they should use in each public state.
2. **Steer.** Prices are adjusted until the prosumers' best responses use this much energy on average. The quadratic penalty makes this possible: one unit of price moves a prosumer by about $1/c$.
3. **Secure.** The generation plan is made more cautious until unserved energy is at most 90% of today's.
4. **Share.** The flat discount (or fee) that gives the ISO the highest profit is chosen.

The ISO does all this for **typical** batteries, because it does not know the real ones.

## What we learned on the way

These failures changed the model. They are the reason for some of the assumptions.
- **Prices equal to marginal cost fail.** They jump between 0, 1.80 and 10 NIS. All batteries react in the same step and create the next shortage. The plan had called these prices "a strong competitor", which was wrong.
- **A battery can imitate solar panels.** We first let the ISO estimate the panels from daily sums and sunshine. Best responses charged on cloudy days and discharged on sunny ones. Panels now have to be registered.
- **120 days are too few to judge reliability.** On short paths our tariff looked safer than today's. On 1,500 days, up to 11 times as much energy went unserved. The reason was a generation plan that had become too tight. The ISO now also decides how cautious this plan is (THEORY.md, Lemma 2).
- **The ISO must use its own records of today.** We first compared unserved energy with what the ISO *believes* it is today, computed with typical batteries. In one market this was twice the real number, and the tariff was less reliable than today.

## Expectations, written before the runs

**E1, a fixed population.** How close to its optimum is each side, and which parts of the tariff matter? 20 prosumers, half of them new, 5 markets. The ISO designs its tariff on its own 1,500 days, with typical batteries, and is judged on 1,500 other days, with the real ones.
1. Prices equal to marginal cost fail. (Known from first trials.)
2. Without the penalty, the grid benefit falls by a third or more.
3. If both sides learn at once, prices do not settle on a useful pattern.
4. With today's tariff as an option nobody pays more, and the ISO loses less than a quarter of its profit.
5. A choice of three penalties, or a lower selling price, does not raise the ISO's profit.
6. Not knowing the batteries costs the ISO less than 15% of its profit.
7. A direct search on top of our tariff raises the profit by less than 10%.

**E2, sudden changes.** When must the ISO compute its policy again? One year, five markets, two scenarios with many more changes than today.
1. Without recomputing, the loss grows with the number of changes.
2. The certificate rule keeps at least 95% of the profit of monthly training with at most a third of the trainings.

**E2, how far can the population move?** (Added after a first run of E2 showed no loss without recomputing.) One old policy is used for populations with more cars, or with smaller and larger batteries.
1. Up to half of the prosumers with a car, training again gains less than 0.05 NIS.
2. With batteries of half or twice the size, it gains more than 0.05 NIS, because the same prices then move too little or too much energy.
3. The certificate of the old policy grows where the loss grows.

**E3, prosumers that learn.** 80% of the prosumers have a battery. Here they learn from their own bills (tabular Q-learning) instead of planning. The plan had PPO on the cluster. The game is small enough for this simpler learner.
1. Protection becomes weaker: some learners pay more than today.
2. After 100 years of experience they reach most of the savings of an exact planner.

## Results (29 December 2026)

Tables: [results/e1.md](results/e1.md), [results/e2.md](results/e2.md), [results/e3.md](results/e3.md). NIS per prosumer and day, compared with today's tariff. Five markets.

**E1, a fixed population**

| Tariff | ISO profit | Prosumers save | Part of the planner's benefit | Pay more than today | Unserved energy (today = 1), worst market |
|---|---|---|---|---|---|
| our tariff | 0.82 | 0.11 | 81% | 0% | 0.94 |
| our tariff without fees | 0.40 | 0.57 | 85% | 0% | 0.96 |
| without the penalty | 0.15 | 0.00 | 13% | 0% | 1.00 |
| without the reliability limit | 0.83 | 0.11 | 82% | 0% | 3.31 |
| price = marginal cost | -0.11 | 0.00 | -10% | 0% | 1.05 |

- Expectations 1 to 3 and 5 to 7 held. Not knowing the batteries costs the ISO 9% of its profit. Three penalties to choose from and a lower selling price bring nothing.
- Expectation 4 held in its first half: nobody pays more. Its second half cannot be judged, because the tariff without a way back has no fees, so the two rows differ in two things.
- **The direct search found nothing better** than the tariff designed without RL.

**E2, sudden changes**
- **Expectation 1 did not hold.** Never recomputing costs nothing that we can measure: -0.009 ± 0.030 and +0.005 ± 0.026 NIS against monthly recomputing. So the threshold rule has nothing to gain in these markets.
- How far can the population move? With larger or smaller batteries, training again gains 0.06 to 0.15 NIS on average, but all intervals include zero. With many cars, the grid itself is too small, and results differ a lot between markets.
- One change moves the certificate of the market by 0.5 NIS per day (median), at most 2.9.

**E3, prosumers that learn**
- Learners pay more than today, even after 100 simulated years (99% of them). An idle battery also costs more than today's tariff in 76% of the cases. **Protection needs prosumers that plan well.** Expectation 2 did not hold.

