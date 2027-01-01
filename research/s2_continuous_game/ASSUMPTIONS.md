# S2: all assumptions of the continuous game

We ignore all regulation. Reasons are technical, come from the game, or a number is a **free parameter** that we chose. **T** means that a proof uses the assumption, **S** that only the simulation uses it. **Agreed** means that the user decided it.

## Who knows what

| # | Assumption | Reason | Used | Without it |
|---|---|---|---|---|
| 1 | Everybody knows the weather of the day. Nobody knows the weather of later days or future shortages. Everybody knows how likely each weather is, and the ISO also how likely shortages are | agreed (1 January 2027) | T, S | Best responses and prices would only be approximately right |
| 2 | Only the ISO sees the shortage of the present step. Prosumers see both prices of a step before they act, and know how likely future prices are, given the weather and the prices so far | agreed (1 January 2027). In the code, they use what the posted prices so far reveal about the shortage (`game.believed`) | T, S | With a designed tariff, seeing the shortage too would save them less than 0.0001 per day (`check_solver.py --prices`) |
| 3 | The ISO does not tell how it sets prices. The strongest prosumers have found out the rule | agreed | T, S | Prosumers that still learn can pay more than on the base tariff |
| 4 | The ISO reads the net trade of every meter in every step, and nothing else about a prosumer | agreed | T, S | |
| 5 | The ISO does not know batteries and cars | agreed | S | It designs tariffs for typical batteries. Experiment 1 measures the cost |
| 6 | The ISO never sees what panels really produce. It estimates their size from the meter and the weather | agreed | T, S | A battery could not imitate panels |
| 7 | The ISO knows **who** has panels, but not their size | agreed: selling pays mostly for homes with panels, so the ISO sees who sells | T (Corollary 1), S | Homes with only a battery could imitate panels too |

## Prosumers

| # | Assumption | Reason | Used | Without it |
|---|---|---|---|---|
| 8 | They are rational: they minimize the expected cost of bills and battery wear over a long time | agreed | T, S | No protection |
| 9 | One prosumer cannot change prices. This follows from 14 | needed for the adjusted price | T | Large prosumers would also plan their effect on prices |
| 10 | No coalitions for now | agreed, later extension | T, S | Assumption 9 fails first |
| 11 | Only batteries and cars respond. Other consumption is the same every day | until the London data is used | S | |
| 12 | 80% have a battery of 5, 10 or 13.5 kWh (sizes of products, so not continuous), at most 5 kW, 5% loss in each direction, wear 0.06 per kWh charged and per kWh discharged | free parameters. The wear is at the low end of rough estimates (0.03 to 0.08 dollars per stored kWh). One test uses 0.15 | S | |
| 13 | 60% have panels of 3 to 8 kW. Real production differs from the weather's value by about 15% in each half hour, at random. Cars need 10 kWh per night, are home from 18:00 to 7:00, charge with up to 7 kW, and do not supply energy | free parameters | S | |

## The ISO and its tariff

| # | Assumption | Reason | Used | Without it |
|---|---|---|---|---|
| 14 | One buying and one selling price per step for all prosumers. They depend only on the half hour, the weather and the shortage (stage 1) | agreed. One kWh is worth the same to the grid whoever trades it | T, S | In stage 2, prices also react to recent demand and forecasts |
| 15 | For each half hour, both prices are given at 5 weather points and 6 shortage points and are interpolated in between | prosumers can then know the whole price function from a finite list of numbers | T (Proposition 1), S | Lemma 3 gives the cost of small errors |
| 16 | The ISO always pays less than it charges. It chooses the gap between 0.02 and 0.16, the gap of the base tariff. Nobody is forbidden to sell | agreed. The upper limit keeps bills convex | T (Theorem 4) | Jumping between baselines can pay |
| 17 | **Every tariff has the quadratic penalty.** The base tariff (0.64 for a kWh bought, 0.48 for a kWh sold, curvature 0.2) always stays open | agreed: no choice may allow herding. The base tariff gives protection | T, S | No protection, and no ceiling for the ISO's profit |
| 18 | Every prosumer has its own baseline. The curvature of the penalty and the flat fee or discount are the same for all | a choice between three curvatures brought nothing in the proof of concept | S | |
| 19 | The baseline is fitted over many years | simpler to compute | S | With one month, estimates of the panels would be more random |
| 20 | The ISO maximizes its profit. At most 0.002% of all energy may stay unserved. The weight of unserved energy in the generation plan rises until this holds | agreed aim | T, S | |

## The grid

| # | Assumption | Reason | Used | Without it |
|---|---|---|---|---|
| 21 | One point, no power lines | first version | T, S | Prices would differ by place |
| 22 | Generation is planned once a day for the weather of the day, without knowing the shortage. The ISO chooses how cautious the plan is | as the dispatch in Energy-Net | T, S | |
| 23 | Generators cost 0.12, 0.25, 0.32 and 0.90 per kWh, reserves 1.80. Reserves cover at most 10% of the size of the power plants. Energy that is not served costs 25.6 per kWh, 40 home prices | free parameters. The 40 is agreed. Studies give 20 (Europe) to 200 (Texas) | S | |
| 24 | The size of the shortages is chosen so that **0.002%** of all energy is not served when everybody is on the base tariff | agreed after a survey of US and European data | S | |
| 24b | Power plants grow with the real demand, so that this also holds later. The ISO is not told who buys what. It plans generation from the meter readings of the month before | agreed | S | Many cars would make the grid collapse whatever the prices are |
| 25 | The shortage changes smoothly. Its correlation from one half hour to the next is 0.95, so it lasts for hours | free parameter | S | |
| 26 | The weather is one number per day, drawn independently every day | free parameter | S | Several cloudy days in a row would be harder |
| 27 | The prosumers consume 30% of all energy. The others do not respond | free parameter | S | |

## Sudden changes

| # | Assumption | Reason | Used | Without it |
|---|---|---|---|---|
| 28 | Between changes, habits stay the same | agreed | T, S | |
| 29 | Chance per prosumer and year: new car 2%, new panels of 5 to 15 kW 1%, moving 7%. Two more scenarios have many more changes | free parameters | S | |
| 30 | The ISO learns about a change when the month is over. New prosumers start on the base tariff | it needs a month of readings | S | |
