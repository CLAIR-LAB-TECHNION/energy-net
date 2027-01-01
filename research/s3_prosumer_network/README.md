# S3: a network that plays prosumers

**Aim.** Phase 1 of stage 2 (`../s2_continuous_game/STAGE2.md`): one network learns to respond to any tariff. Later the ISO learns against it. This folder first compares four ready-made learning algorithms.

**This folder can be deleted** without effects on other experiments. It imports the rules of the game from `../s2_continuous_game`.

## The practice market (`market.py`)

| | |
|---|---|
| Size | 8 markets side by side, each with 60 prosumers, 48 of them with a battery |
| Episode | 112 days of 48 steps. Each one brings a new tariff, new prosumers, new weather and shortages |
| Tariff | one of 5 designed tariffs, changed at random. The size of the change is itself random, so some tariffs stay close to a designed one. Two thirds of them also react to recent demand: by up to 0.20 if demand is 3% of the peak above usual |
| Usual demand | for each time of day a linear function of weather and shortage, fitted to the 28 days before |
| Baseline | fit of the daily sums of the 28 days before |
| A prosumer sees | time, weather, its own load, battery and baseline, the price, the prices of the last 3 hours, and the ISO's answers to 2,304 questions. Not the shortage, and not the demand |
| A prosumer decides | how much to charge or discharge, any amount within the limits of its battery |
| Reward | what it saves against a twin with an idle battery, plus the change in the value of its stored energy (0.55 per kWh) |

**Why the stored energy counts in the reward.** In a first trial without it, TD3 learned to sell all stored energy and never to buy again, because selling pays at once. With it, TD3 reached 51% of the possible savings after 28 seconds instead of 0%. This term does not change which plan is best (Ng, Harada and Russell 1999). All four algorithms get it, and no test contains it.

## The yardstick (`computed.py`)

For tariffs that do not react to demand, we can compute the best plan of a prosumer. It is played in the same markets, with the same 28-day baseline, and like the network it sees only prices. The validation set has 6 tariffs, the test set 20, for 4 groups of prosumers and 336 counted days.

## The comparison (`train.py`)

PPO, TD3, SAC and CrossQ from Stable-Baselines3 and sb3-contrib, with discount factors 0.99, 0.999 and 0.9999, three seeds each. All have two layers of 256 and train for 2 hours on 8 CPUs. Equal time means unequal data: PPO sees many more days than the others, because they learn more from each day.

**Conditions** (agreed on 1 January 2027): (a) at most 0.10 per battery owner and day more than the computed plan, (b) the ISO's profit difference between two tariffs is wrong by at most 0.03 per prosumer and day.

**Expected, written on 1 January 2027 before the run**
1. No algorithm meets (a) or (b) after 2 hours. The best one reaches 85 to 95% of the computed savings. (a) needs about 95%.
2. PPO or SAC is best. CrossQ is last, because its steps are about three times as slow on a CPU as those of TD3.
3. The discount 0.9999 is worse than 0.99 for every algorithm.
4. TD3 differs more between seeds than PPO.

**Trials on the PC** (75 seconds each, discount 0.99, 4 tariffs, one seed, so no basis for a choice): PPO 61%, TD3 42% (51% earlier on), SAC 45%, CrossQ 17% of the computed savings.

## Differences from STAGE2.md, agreed on 1 January 2027

- **No appliances yet.** Only batteries decide, as in the markets of experiment 1.
- **No start from computed plans yet.** Otherwise the comparison would show who copies best. The winner gets this start afterwards.
- **No days are thrown away in training.** At the end of an episode, the algorithm continues with its own estimate of the future. Tests count from day 29 on.

## Run

```
python -m pytest research/s3_prosumer_network                    # 11 tests, half a minute
S=research/s3_prosumer_network/slurm
P=$(sbatch --parsable $S/prepare.sbatch)
sbatch --dependency=afterok:${P%%;*} --kill-on-invalid-dep=yes $S/compare.sbatch
python -m research.s3_prosumer_network.train --table             # results/compare.md
```
