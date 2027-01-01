# Stage 2: decisions to agree on before anything is built

Written on 1 January 2027, and corrected on the same day after a test on the simulator (market 0, the designed tariff, 80 prosumers, 730 days). Nothing here is built yet. The method is fixed (Section 5.4 of the proposal): the two phases of Gerstgrasser and Parkes (2023). First one network learns to play all prosumers against any tariff. Then the ISO learns against this network. Our rule for the baseline stays.

This list contains only choices that change what the results mean. Each has a recommendation.

**State on 1 January 2027:** 1, 2, 3, 5, 6, 7 and the comparison of four algorithms are agreed. 4 is open.

## 1. What do the prices react to?

| | |
|---|---|
| **Recommendation** | Time, weather, shortage (as in stage 1), and two new numbers: the mean total demand of the last 3 hours and of the last 24 hours, each compared with the usual demand for this time, weather and shortage. |
| **What they tell** | How full the batteries are. Measured: recent demand explains 32% of the surprise in the demand of the next 3 hours, and 18% during large shortages. |
| **How much this can bring** | Probably little. The surprise itself is small: 0.036 kWh per prosumer and step, a tenth of the usual ups and downs (0.357). |
| **Forecasts** | In the present market they add nothing: the weather of the day is known, tomorrow's weather is independent of today's, and the best forecast of the shortage follows from the present shortage. So forecasts come with the richer market (several cloudy days in a row). |
| **Control experiment** | The same ISO is also trained without the two new numbers. Only the difference shows what reacting to demand is worth. |

## 2. How long is an episode, and what happens to the baseline?

In stage 1, the baseline is a fit over many years, and we compute exactly how a prosumer uses this. A network has to experience it.

| | |
|---|---|
| **Recommendation** | Episodes of **112 days**, $\gamma=1$. The baseline of a day is the fit of the 28 days before. Days 1 to 28 only fill the fit. Days 29 to 84 count. Days 85 to 112 are played so that the decisions of the counted days have all their consequences. |
| **Correction** | The first version said 84 days. Then a trade on day 80 would move baselines that are never billed, and the network would learn to ignore this. |
| **Is a fit of 28 days good enough?** | Yes. Measured: it makes the daily baseline wrong by 0.21 kWh on average, which costs 0.008 per day. With 90 days it would be 0.10 kWh and 0.002, but episodes would be three times as long. |
| **Fair check** | In 5, the computed best response is judged with the same 28-day rule. |

## 3. Which questions do the prosumers ask?

| | |
|---|---|
| **Recommendation** | **2,304 fixed questions:** all 48 times of the day, 4 kinds of weather, 4 shortages, 3 levels of recent demand. The answers are both prices. |
| **Correction** | The first version had 324 questions (12 times, 3 weathers, 3 shortages, 3 demands). On a tariff of stage 1, the answers then miss the true price by 0.042 on average, with prices around 0.64. With all 48 times and 4 by 4 points, they miss it by 0.001. |
| **Cost** | Almost none. A question is one evaluation of the ISO's network. A small network compresses the answers before the prosumer network reads them. |
| **What a prosumer sees** | Time, weather, the prices of the last 3 hours, its own load, battery and baseline, and the answers. Not the present shortage and not the total demand. It asks "what would you charge if ...", but learns only from prices which case it is in. |
| **The ISO must not recognize a question** | Its network has no memory and does not see the day of the episode. All questions are situations that also occur in the market. |

## 4. Against which tariffs does the prosumer network train?

| | |
|---|---|
| **Recommendation** | In each episode, a random tariff of stage 1 (25 random numbers) plus a random reaction to recent demand, from none to strong. |
| **What is strong?** | If demand is 3% of the peak above usual, the price rises by up to 0.20. This is about four times the reaction of our designed tariff to a shortage of the same size (0.055). |
| **Why** | Without the second part it would never see prices that react to demand, and its answers to the learning ISO would be guesses. |
| **Algorithm** | Off the shelf, from Stable-Baselines3 and its contrib package, both installed: PPO, TD3, SAC and CrossQ, each with the same small budget and 3 seeds. The best one in the check of 5 gets the full training. Only the market, the inputs and the random tariffs are our own. |
| **For TD3** | It learns a policy without noise. Noise is only used to collect data. Our PPO learners suffered from their own noise (H8). |
| **Against TD3** | In the battery comparison of the lab ([Ginzburg et al. 2025](https://arxiv.org/abs/2506.00459), Table 1), TD3 was furthest from the classical solution in 2 of 3 cases and as good as PPO in the third. |
| **Hard for all of them** | A trade changes bills up to 28 days, or 1,344 steps, later. [Wan et al. 2025](https://arxiv.org/abs/2501.06937) found that DDPG, TD3, SAC and PPO all get worse when the discount factor rises from 0.99 to 0.999. So the sums behind the baseline are an input of the network, and we test training with 0.99, 0.999 and 0.9999. The game itself and all tests keep $\gamma=1$. |
| **Newer methods** | SimbaV2 reports the best results among the ones we found (57 movement tasks, by its own authors). It is not in our library. We use it only if all four fail. |
| **Start** | The network first copies computed best responses to tariffs of stage 1, then learns. In H8, this start needed about a quarter of the training days to reach 80% of the possible saving. |
| **Later check** | If the ISO's final tariff lies far outside the random tariffs, the prosumers are trained again against tariffs around it. |

## 5. When is the prosumer network good enough?

| | |
|---|---|
| **Recommendation** | Two conditions on 20 new tariffs of stage 1. (a) It costs a prosumer at most 0.10 per day more than the computed best response, on average. (b) The ISO's profit differs between tariffs as with computed responses: the difference between two tariffs is wrong by at most 0.03 per prosumer and day, on average. |
| **Why (b) is new** | The ISO learns from differences between tariffs. An error that is the same for all tariffs does no harm. An error that favours one kind of tariff would teach the ISO the wrong thing. |
| **Where 0.10 comes from** | It is 7% of what the designed tariff saves without a fee (1.36). The computed response itself is at most 0.13 above a bound that knows the whole future. |
| **If it fails** | We do not start phase 2. In H8, prosumers that learned with PPO needed very little noise, so the noise follows a fixed schedule from the start. |

## 6. Who chooses between the two tariffs?

| | |
|---|---|
| **Recommendation** | Each prosumer takes the tariff with the lower cost. Every market is played twice with the same weather and shortages. In the first run, everybody is on the new tariff. This gives the cost of each prosumer. It is compared with the computed cost on the base tariff. The ISO takes the most profitable flat amount, and those who would pay more go back to the base tariff. Only the second run counts. |
| **Correction** | The first version took the cost from the network's own estimate of future cost. Such estimates are often wrong by more than the differences that decide here. |
| **What this misses** | When some leave, demand and so prices change a little for the others. We report how many would choose differently after the second run. If it is more than 2%, we repeat the first run. |
| **Participation** | Reported, not required. |
| **Is it new?** | Not as a method: using the same random numbers for both alternatives is textbook simulation, and repeating until nobody wants to change is a usual fixed-point search. Three quick searches found no paper with this procedure for learned tariffs, which proves nothing. Possible small result for later: if the prices of the two runs differ by at most $\delta$, nobody who joins pays more than $\delta E$ above the base tariff, with $E$ as in Lemma 3. |

## 7. What does the ISO learn with?

| | |
|---|---|
| **Recommendation** | First PPO with one reward: profit, with a rising weight for unserved energy. Then MPAC with three rewards: savings of the prosumers, profit, unserved energy. |
| **Why in this order** | The result of Gerstgrasser and Parkes covers one reward. If PPO already fails, we know that the reason is not MPAC. |
| **Start** | The ISO's network first copies the designed tariff. So training starts from about three quarters of the planner's benefit, and not from random prices. |
| **Rare shortages** | About one shortage with unserved energy happens per year, so most episodes contain none. In training, large shortages are drawn more often, and each episode is weighted by how likely it really is. In tests, shortages have their real frequency. The generation plan still comes from the mechanism and keeps the limit of 0.002%. |
| **Weight of savings in MPAC** | Three runs, with 0, 0.5 and 1. With 0 the goal is the same as for PPO. With 1, a unit of savings counts as much as a unit of profit, so the ISO only cares about the total benefit. |

## Size and cost

60 prosumers per episode in training, tests with 1,000, as in stage 1. An episode needs computed best responses only for the base tariff, so it should be much cheaper than in stage 1. I will measure this before I write the cluster jobs.
