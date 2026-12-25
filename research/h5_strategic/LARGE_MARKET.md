# Experiment: does one simple tariff keep all five guarantees with 10,000 prosumers that plan?

Fixed on 2026-12-25, before any run that counts. Local pilots only tested the code, with market seed 100.

## Question

With 20 and 60 prosumers, one simple tariff met all five guarantees. That tariff freezes the baseline before the program and adds a flat discount. This experiment asks whether the result holds in a market closer to a real one. The theory is in [THEORY.md, Section 7](THEORY.md).

- **What theory settles.** With a frozen baseline, neither planning ahead nor a coalition can change prices or baselines. With many prosumers, chance among them averages out.
- **What theory cannot settle.** Whether the averages are on the good side of their limits. Proposition H5.7 shows that this depends on the population. The experiment measures it.

## What is closer to a real market

| Part | Before | Now | Source |
|---|---|---|---|
| Prosumers | 20 and 60 | 10,000, with a check at 50,000 | |
| Shortages under the old tariff | about 140 hours per year | also a grid with about 2 hours per year | Great Britain requires at most [3 hours](https://legislation.gov.uk/uksi/2014/2043/part/2/made/data.pdf) |
| New prosumers | none | also a market where 10% per year are replaced | [8.7% of people moved in 2022](https://www.census.gov/library/stories/2023/09/why-people-move.html) in the United States |
| Shared change in consumption | none | also 5% per year (one standard deviation) | assumption |
| Prices | from forecasts only | also prices that react to observed load | |
| Discount | chosen with hindsight | chosen on separate pilot markets | |

The number of shortage hours is an estimate from 40 simulated days per grid.

## Prosumers

Every prosumer minimizes its own cost with an exact optimizer. No prosumer is malicious.

| Behaviour | What the prosumer does |
|---|---|
| `day` | plans one day at a time, the reference |
| `rule` | plans one day at a time, but values a measuring day at past prices |
| `whole` | plans all 360 days at once, with prices and net loads known in advance |
| `mix` | one third of the prosumers follow each of the three plans above |
| coalition | 1%, 10% or 50% of all prosumers plan together to move the price (separate part) |

`whole` is the strongest planner for given prices. Learned policies follow in a separate experiment, [rl_prosumer.py](rl_prosumer.py).

## Tariffs

All use one whole-home meter, except the reference.

| Design | Baseline |
|---|---|
| `known` | true net load from a separate battery meter, the reference |
| `frozen` | readings from before the program |
| `learn` | the same, and the ISO corrects its load forecast with the average error of the last 7 days |
| `own30` | follows the prosumer's own readings, taken on one day in every 30 |
| `wait` | frozen, and a new prosumer spends 28 days on the old tariff to get its own baseline |

## Settings

There are 8 settings: two grids, two scenarios and two flexible shares. Every program lasts 360 days, the hardest length so far.

- **Grid.** `tight` is the earlier grid. `standard` meets a real reliability standard.
- **Scenario.** In `stay`, every prosumer has a history. In `move`, 10% per year are replaced and all consumption drifts together.
- **Flexible share.** The prosumers use 0.3 or 0.6 of all energy.

## The rule

**Discount.** For each setting and design, the discount is the smallest one with at most 3% of prosumers worse off in 10 pilot markets of 1,000 prosumers, under every behaviour. It is then fixed and tested on other markets.

**All five guarantees hold in a setting** if, under every behaviour, averaged over the test markets:
- at most 5% of prosumers have a higher total cost than under the old tariff, by more than 0.01 cu per day
- the ISO's profit after the discount is not negative
- unserved energy does not rise
- the welfare gain is at least 90% of the reference gain.

**Verdict, from the 10,000-prosumer markets:**

| Outcome | Verdict |
|---|---|
| One one-meter design holds in all 8 settings | The trade-off is too easy, now supported by theory and scale |
| Every one-meter design fails in 4 or more settings | The trade-off is real and becomes the centre of the thesis |
| Anything else | Inconclusive. The table shows where it is hard |

**Reported next to the verdict, without changing it:**
- the share of single markets in which all guarantees hold
- the last change of the price loop. Above 0.01 cu/kWh, the row is marked as not settled
- the same table at 50,000 prosumers
- the spread between markets when only the prosumers are drawn again, against the $1/\sqrt N$ of Theorem H5.6
- what coalitions save when prices react to usage, against the $k/N$ of Theorem H5.8.

## Runs

| Part | Prosumers | Markets | Tasks | Estimated core hours |
|---|---|---|---|---|
| `pilot` | 1,000 | 10 per setting | 80 | 750 |
| `main` | 10,000 | 5 per setting | 40 | 3,700 |
| `huge` | 50,000 | 1 per setting | 8 | 1,100 |
| `spread` | 100, 1,000 and 10,000 | 20 redraws | 6 | 150 |
| `coalition` | 10,000 | 3 per grid | 6 | 900 |

The estimates assume about one second of one core per prosumer, year and round. The first pilot task will show the true speed.

```bash
mkdir -p logs
sbatch --export=ALL,PART=pilot     --array=0-79 research/h5_strategic/slurm/large_market.sbatch
sbatch --export=ALL,PART=main      --array=0-39 research/h5_strategic/slurm/large_market.sbatch
sbatch --export=ALL,PART=huge      --array=0-7  research/h5_strategic/slurm/large_market.sbatch
sbatch --export=ALL,PART=spread    --array=0-5  research/h5_strategic/slurm/large_market.sbatch
sbatch --export=ALL,PART=coalition --array=0-5  research/h5_strategic/slurm/large_market.sbatch
python -m research.h5_strategic.large_market --table     # writes results/large_summary.md
```

Each task asks for 32 cores and 48 GB. A stopped task continues where it was.

## Limits

- `whole` knows the future, so it gains more than a real planner could at the same prices.
- Prosumers take prices as given, except in the coalition part. There, a coalition only tries four ways to distort its plan, so the result is a lower bound on what it can gain.
- Loads, weather and grid are synthetic. The drift of consumption is an assumption.
- All prosumers join on the first day.
