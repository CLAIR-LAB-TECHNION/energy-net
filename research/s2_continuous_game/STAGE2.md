# Stage 2: decisions to agree on before anything is built

Written on 1 January 2027. Nothing here is built yet. The method is fixed (Section 5.4 of the proposal): the two phases of Gerstgrasser and Parkes (2023). First one network learns to play all prosumers against any tariff. Then the ISO learns against this network. Our rule for the baseline stays.

This list contains only choices that change what the results mean. Each has a recommendation.

## 1. What do the prices react to?

| | |
|---|---|
| **Recommendation** | Time, weather, shortage (as in stage 1), and two new numbers: the mean total demand of the last 3 hours and of the last 24 hours, each compared with the usual demand at this time. |
| **Forecasts** | In the present market they add nothing: the weather of the day is known, tomorrow's weather is independent of today's, and the best forecast of the shortage follows from the present shortage. So forecasts come later, with the richer market (several cloudy days in a row). |
| **Consequence** | Until then, the only new information is recent demand. If it does not help the ISO, stage 2 cannot beat the designed tariff in this market, and we will say so. |

## 2. How long is an episode, and what happens to the baseline?

In stage 1, the baseline is a fit over many years, and we compute exactly how a prosumer uses this. A network has to experience it.

| | |
|---|---|
| **Recommendation** | Episodes of 84 days, $\gamma=1$. The baseline of a day is the fit of the 28 days before. The sums for this fit are part of the state. The first 28 days fill the fit and do not count. |
| **Why** | A prosumer then feels what today's trade does to its later bills. With short episodes it would not, and it would look better behaved than a real one. |
| **Price** | 28 days give a noisier baseline than many years. To keep the check in 5 fair, the computed best response is judged with the same 28-day rule. |

## 3. Which questions do the prosumers ask?

| | |
|---|---|
| **Recommendation** | 324 fixed questions: 12 times of the day, 3 kinds of weather, 3 shortages, 3 levels of recent demand. The answers are both prices. |
| **What this misses** | The ISO's prices between these points. We measure this: after the training, prosumers that ask 4 times as many questions are trained against the final ISO. If they save more than 0.02 per day in addition, the list was too short. |
| **The ISO must not recognize a question** | Its network has no memory and does not see the day of the episode. All questions are situations that also occur in the market. |

## 4. Against which tariffs does the prosumer network train?

| | |
|---|---|
| **Recommendation** | In each episode, a random tariff of stage 1 (25 random numbers) plus a random reaction to recent demand, from none to strong. |
| **Why** | Without the second part it would never see prices that react to demand, and its answers to the learning ISO would be guesses. |

## 5. When is the prosumer network good enough?

| | |
|---|---|
| **Recommendation** | On 20 new tariffs of stage 1, it may cost at most 0.10 per prosumer and day more than the computed best response, on average. The computed response itself is at most 0.13 above a bound that knows the whole future. |
| **If it fails** | We do not start phase 2. In H8, prosumers that learned with PPO needed very little noise, so the noise follows a fixed schedule from the start. |

## 6. Who chooses between the two tariffs?

| | |
|---|---|
| **Recommendation** | Once per episode, each prosumer takes the tariff with the lower expected cost. The cost on the new tariff comes from the network (its estimate of future cost), the cost on the base tariff from the computed best response, which exists because the base tariff never changes. The ISO takes the most profitable flat amount, as in stage 1. How many take part is reported, not required. |
| **Alternative** | The network also learns this choice. It is one decision in 84 days, so it would learn it slowly. |

## 7. What does the ISO learn with?

| | |
|---|---|
| **Recommendation** | First PPO with one reward (profit, with a rising weight for unserved energy), because the result of Gerstgrasser and Parkes covers one reward. Then MPAC with three rewards: savings of the prosumers, profit, unserved energy. |
| **Open point for MPAC** | How much one unit of savings counts against one unit of profit. Recommendation: three runs, with 0, 0.5 and 1. With 0 it is the same goal as PPO. |

## Size and cost

60 prosumers per episode in training, tests with 1,000, as in stage 1. An episode needs no computed best responses, except once for the base tariff, so it should be much cheaper than in stage 1. I will measure this before I write the cluster jobs.
