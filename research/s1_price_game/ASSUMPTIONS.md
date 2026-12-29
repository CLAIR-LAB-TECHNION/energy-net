# S1: all assumptions about the environment

Each line says what we assume, why, and what breaks without it. **Theory** means that a proof uses it. **Simulation** means that only the experiments use it.

## Who knows what

| # | Assumption | Why | Used in | Without it |
|---|---|---|---|---|
| 1 | Nobody knows future weather, failures or demand. Everybody knows their exact distribution | your choice | theory and simulation | With wrong distributions, best responses and prices are only approximately right |
| 2 | In each step, prosumers see the weather, the shortage level and both prices before they act | as in Energy-Net | theory and simulation | They would act on expected prices |
| 3 | The ISO does not tell how it sets prices. The strongest prosumers have found out the rule | your choice. We train against the strongest ones | theory and simulation | Prosumers that still learn the rule can pay more than today (experiment E3) |
| 4 | The ISO reads the net trade of every meter in every step | smart meters | simulation | No baselines |
| 5 | **Batteries and electric cars are not registered** | your choice | simulation | The ISO designs prices for typical batteries. E1 measures what this costs |
| 6 | **Solar panels are registered** (this changes the plan) | A prosumer needs a permit to sell. We also found that a battery can imitate panels: it charges on cloudy days and discharges on sunny ones | theory (Corollary 1) and simulation | Prosumers can move their baselines |

## Prosumers

| # | Assumption | Why | Used in | Without it |
|---|---|---|---|---|
| 7 | Prosumers are rational: they minimize the expected cost of bills and battery wear over the whole program | your choice | theory (all results) and simulation | No protection, see E3 |
| 8 | One prosumer cannot change prices. In our game this follows from 14: prices depend only on the public state | needed for the adjusted price. You deleted this sentence twice from the proposal, but the proof uses it | theory (Theorem 4) | A large prosumer or a coalition would also plan its effect on prices |
| 9 | No coalitions, for now | your choice, later extension | theory and simulation | 8 fails first |
| 10 | Only batteries and electric cars respond to prices. Other consumption is fixed | keeps the best response exact | simulation | More flexibility, more ways to move the average consumption |
| 11 | Batteries: 80% of prosumers, 5, 10 or 13.5 kWh, full charge in 2 hours or at most 5 kW, 5% loss in each direction, wear of 0.01 NIS per kWh | the lab's population model | simulation | |
| 12 | Cars: 10 kWh per day, home from 18:00 to 7:00, at most 6 kW, full by 7:00, hours chosen by the prosumer. Cars do not supply energy | 57.8 km per day ([Central Bureau of Statistics](https://www.cbs.gov.il/he/mediarelease/DocLib/2024/150/27_24_150b.pdf)) times about 0.2 kWh per km is 11.6 kWh, and most of it is charged at home | simulation | |
| 13 | Panels: 60% of prosumers have 3 to 8 kW at the start. New ones get 5 to 15 kW. One kW produces 1,660 kWh per year | sources give [1,500](https://hasolari.com/en/solar-panels-israel-cost/) to [1,750](https://iea-pvps.org/wp-content/uploads/2020/01/NSR_Israel_2018.pdf). Above 15 kW the home price ends | simulation | |

## The ISO and its tariff

| # | Assumption | Why | Used in | Without it |
|---|---|---|---|---|
| 14 | The ISO posts one buying and one selling price per step, the same for all. They depend only on the public state: step of the day (48), weather (3) and shortage level (5), so 720 cases. **Changed against the plan:** prices do not react to the total demand of the last steps | one kWh is worth the same to the grid whoever trades it | theory and simulation | Prices that react to single meters could be influenced |
| 15 | The posted buying price is never below the selling price, and their difference is at most today's 0.16 NIS | bills stay convex | theory (Theorem 4) | A prosumer can gain by jumping between two very different baselines |
| 16 | Today's tariff stays open to everybody: 0.64 NIS per kWh bought and 0.48 per kWh sold | [regulator, 2026](https://www.gov.il/BlobFolder/generalpage/idkun_medadim/he/Files_nisp_2_idkun_tar_01.2027.pdf) (53.83 agorot before tax) and [decision 75705](https://www.gov.il/BlobFolder/policy/75705/he/Files_Hachlatot_75705.pdf) (48 agorot up to 15 kW) | theory (Theorems 1 to 3) and simulation | No protection, and no ceiling for the ISO's profit |
| 17 | A prosumer chooses its tariff once a month | keeps the choice simple | simulation | |
| 18 | The baseline takes the average daily consumption from the meter, its hours from a first estimate, and production from the registered panels. The first estimate is the prosumer's own pattern, or the average pattern for new prosumers | a battery hides the hours, but not the average | theory (Corollary 1) and simulation | Baselines that can be moved |
| 19 | The ISO maximizes its profit, and unserved energy may not rise | "ISO in revenue" and "safe grid" | theory and simulation | See the open question in the README on how to share the gain |

## The grid

| # | Assumption | Why | Used in | Without it |
|---|---|---|---|---|
| 20 | One point in the grid, no limits of power lines | as in Energy-Net | theory and simulation | Prices would differ by place |
| 21 | The ISO plans generation once a day, for each step and kind of weather, without knowing the failures of the day. The plan is as cheap as possible for a given weight of unserved energy (at least its true cost of 10 NIS), and the ISO raises this weight until unserved energy is below today's | the day-ahead market of Energy-Net, whose simple version plans exactly the forecast. **Changed against our plan,** because a plan without this caution was not safe | theory (Theorem 3) and simulation | |
| 22 | Generators cost 0.12, 0.25, 0.32 and 0.90 NIS per kWh, reserves 1.80, energy that is not served 10. Reserves cover at most 10% of the peak | the lab's market model. The cost of reserves (twice the most expensive generator) is our choice | simulation | |
| 23 | Shortage level: failures and other customers change the energy that is needed by -6%, 0, +6%, +14% or +25% of the peak. These levels occur 20%, 45%, 20%, 10% and 5% of the time. In every half hour, a new level is drawn with a chance of 5%, so a level usually lasts many hours | our simplification of the lab's failure model. The numbers are our choice, not measured data | simulation | |
| 24 | Three kinds of weather (cloudy, mixed, sunny), equally likely, independent from day to day | keeps best responses exact | simulation | Several cloudy days in a row would be harder |
| 25 | The prosumers use 30% of all energy. The others do not respond | as in our earlier experiments | simulation | |
| 26 | Meters are exact, and bills are paid | | theory and simulation | |

## Sudden changes

| # | Assumption | Why | Used in | Without it |
|---|---|---|---|---|
| 27 | Between changes, habits stay exactly the same | your choice | theory and simulation | |
| 28 | Chance per prosumer and year: new car 2%, new panels 1%, moving out and a new prosumer moving in 7% | Cars: [154,871](https://www.cbs.gov.il/he/mediarelease/DocLib/2025/130/27_25_130b.pdf) private electric cars at the end of 2024 and 90,273 a year earlier, for [2.98 million](https://www.cbs.gov.il/he/mediarelease/DocLib/2025/304/11_25_304e.pdf) homes, gives 2.2%. Moving: [6 to 9%](https://www.taubcenter.org.il/wp-content/uploads/2026/05/Housing-tenure-2026-HEB.pdf). Panels: [8,400](https://www.bizportal.co.il/general/news/article/20033090) systems in 2025 are 0.3% of all homes. We take 1%, because prosumers are more likely buyers. **The 3% in the plan was too high** | simulation | |
| 29 | The change of a prosumer depends only on what it owns now, not on prices | keeps the game a Markov game | theory (Proposition 1) | Good prices would attract batteries |
| 30 | The ISO learns about a change one month later, from the readings. New prosumers start on today's tariff | it needs a month of readings | simulation | |

## Simplifications of the computation

- **The game is finite:** half-hour steps, 41 battery levels, cars charge whole kWh. In this game, best responses are exact up to one number per prosumer, the value of one more kWh for later baselines (THEORY.md, Section 5).
- **Weather and failures of 1,500 random days** measure profit and unserved energy. Bills are exact averages.
- **The upper bound of the grid benefit** knows the weather in advance, so no real policy can reach it.
