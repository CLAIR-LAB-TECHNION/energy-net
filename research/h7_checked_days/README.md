# H7: announced measuring days, secret checks and a fine

**Question.** Announced days set the baseline. Secret days check it, and a prosumer pays a fine when the two disagree. Which chance of a check and which fine stop prosumers from moving their baseline, still pay for real flexibility, and leave honest prosumers alone although their usage slowly changes?

Nothing outside this folder is changed. `h5_strategic` is only imported.

## 1. Symbols

| Symbol | Meaning | Value here (flexible share 0.3 / 0.6) |
|---|---|---|
| $L$ | days in a block, with one announced day (old tariff) and $L-1$ program days | 30 (new prosumers: 10) |
| $N$, $\pi=N/(L-1)$ | secret days per block, chance that a program day is checked | 4, 14% |
| $\Delta$ | value of moving 1 kWh for one day: highest hourly price difference minus $\eta$ times the lowest, monthly average (cu/kWh) | 0.25 / 0.16 |
| $C$ | cost of one battery cycle per kWh, $p^0(1-\eta)+\omega(1+\eta)$ (cu/kWh) | 0.053 |
| $\kappa$ | number of full days for which a reading counts | up to 29 for one announced day |
| $\rho$, $\lambda$ | trust and decay factor (per reading) of the proposal | |
| $\varphi$ | fine rate, $\tau$ tolerance (cu per day) | see 3 |

$\eta=0.90$ is the round-trip efficiency, $\omega$ the wear cost, $p^0=0.30$ cu/kWh the old price. $\Delta$ and $C$ were measured in 3 markets.

## 2. What theory says about the simple versions

**Known or secret, and how much trust.**
- *Announced day:* showing 1 kWh more costs $C$ once and returns $\kappa\Delta$. It does not pay only if $\kappa\le C/\Delta$, which is 0.2 / 0.3 full days. One announced day in 30 gives up to $29\rho$ full days. So trust would have to stay near 1%, and it does not matter if trust is constant or grows.
- *Secret days:* the prosumer does not know the day, so 1 kWh more costs $\Delta$ on that day and returns about $\rho\Delta$ later. It does not pay. But real flexibility earns only $(1-\rho)\Delta$, so it stops when $\rho>1-C/\Delta$, which is 0.79 / 0.66. This explains H6: $\rho=1$ failed and $\rho=0.5$ passed.
- *Growing trust* $\rho\,k/(k+3)$ after $k$ readings does two things. It lowers trust on average (0.61 instead of 1 over 11 blocks), and it spreads it evenly. With $\lambda=0.65$, each of the first readings counts for 20 full days. With constant trust 1, the first counts for 55 and the tenth for 17, because a normalized average gives the first reading all the weight at the start. Both are far above the limit of 0.2 to 0.3 full days, so theory predicts that growing trust weakens the incentive and does not remove it. The fair comparison is constant trust 0.61.

**Proposition 1 (a fine on the hourly distance cannot work).** Let every checked program day carry a fine $f$ per kWh of distance between usage and baseline, in expectation over the draw. If $f$ is large enough that raising the baseline on an announced day with $\kappa=L-1$ does not pay, then real flexibility does not pay either.

*Proof.* Look at 1 kWh taken from the hour with the highest price difference and $\eta$ kWh returned in the hour with the lowest. If the baseline is raised by this pattern, each program day pays $\Delta$ and costs the expected fine $f(1+\eta)$, and the battery is used once, for $C$. If the battery really moves the energy every day, each day pays the same $\Delta$, costs the same fine, and costs $C$. Raising does not pay if $(L-1)(\Delta-f(1+\eta))\le C$. Then $\Delta-f(1+\eta)\le C/(L-1)<C$, so moving energy loses money. $\blacksquare$ (Linear part of the bill, prices constant within the block.)

The meter shows the same distance in both cases. A fine needs evidence that a battery cannot create.

**Proposition 2 (what a battery cannot create).** A battery moves energy between hours. Over any set of consecutive days, it changes the sum of the daily totals by at most its capacity (divided by the charging efficiency), plus what it loses. $\blacksquare$ (Conservation of energy.)

So the daily total of ordinary days shows honest change in the amount of consumption. The average over a block moves by at most about 0.4 kWh per day, compared with 12 kWh of consumption. If only $N$ days are used, they must be secret: on known days, a prosumer could carry a full battery into them and change their average by up to $10/N$ kWh.

## 3. The proposed rule

1. **Drift.** Scale the first estimate so that its daily totals fit the checked days. Call it $\tilde n^d$.
2. **Announced days** may change the hourly profile further. The part of the baseline that they add is $s^d$, so $\hat n^d=\tilde n^d+s^d$.
3. **Unexplained reward** of day $d$: $U^d=v^{d\top}s^d$ (cu). It is what the announced readings earn the prosumer beyond what its ordinary days explain.
4. **Fine** on a checked day: $\varphi\,(U^d-\tau)_+$, with $\varphi=1/\pi$.

**Proposition 3 (what the fine guarantees).** Let a program day be checked with chance $\pi$, whatever the prosumer does, and let $\pi\varphi\ge1$. Then for any behaviour the expected bill of a program day is at least
$$p^0\mathbf 1^\top q^d+v^{d\top}(q^d-\tilde n^d)-\tau-m .$$

*Proof.* The bill is $p^0\mathbf 1^\top q+v^\top(q-\tilde n)-U+\frac c2\lVert q-\hat n\rVert^2-m$ plus an expected fine of at least $(U-\tau)_+$. Use $-U+(U-\tau)_+\ge-\tau$ and drop the square. $\blacksquare$

So announced readings can earn at most $\tau$ per day, however the prosumer plans. Real flexibility on program days does not enter $U^d$ (except through daily totals), so it is not fined.

**What Proposition 3 leaves open.** It drops the square. But the charge $\frac c2\lVert q-\hat n\rVert^2$ is what keeps batteries from all charging in the same hour, and $\hat n$ contains $s$. A planner can choose its announced day so that $s$ resembles its later battery use, and the charge almost disappears. The first market showed exactly this (Section 5). So the rule needs one more line:

5. **Split.** The quadratic charge and the ISO's forecast use $\tilde n$, not $\hat n$. The announced part $s$ counts only in the linear payment: $v^\top(q-\hat n)+\frac c2\lVert q-\tilde n\rVert^2$.

**Proposition 4 (with the split).** Let $\pi\varphi\ge1$ as before. For any behaviour, the expected bill of a program day is at least the bill without announced days, minus $\tau$. Given $\tilde n$ and the prices, the announced part does not change which battery use is best on a program day.

*Proof.* The expected bill is $\big[p^0\mathbf 1^\top q+v^\top(q-\tilde n)+\frac c2\lVert q-\tilde n\rVert^2-m\big]+\big[\pi\varphi(U-\tau)_+-U\big]$. The first bracket is the bill without announced days. The second is at least $-\tau$ and does not contain $q$. $\blacksquare$ (The battery still links the days, and $\tilde n$ still uses daily totals, see Proposition 2.)

The price of this safety: announced days can then only correct a bill by about $\tau$ in the prosumer's favour. Ordinary days do the real work.

**Chance of a check.** Only $\pi\varphi$ matters for a prosumer that minimizes its expected cost (Becker's argument, and the condition of Muthirayan et al., Theorem 3: marginal fine × chance of a check = marginal reward × chance of being paid).
- The meter is read every day at no cost, so $\pi=1$ and $\varphi=1$ is best in theory: same incentive, less risk, better estimate of drift. No secrecy is needed then.
- If only some days may be used, take enough that chance in the sample is not larger than one month of drift: $N\ge(s/\delta)^2$, with $s=1.6$ kWh (spread of daily totals between days) and $\delta=0.82$ kWh (drift in one month). This gives $N=4$ of 29 days, $\pi=14\%$.
- Draw exactly $N$ days per block, uniformly. Results are shown only at the end of the block, so nothing is learned during it, and Poisson draws would only add blocks without a check ($e^{-4}=2\%$). If prosumers learn at once that they were checked, Poisson or independent daily draws are better.

**Fine in money.** The smallest rate that works is $\varphi=1/\pi=7.25$ times the unexplained reward above $\tau$. At exactly this rate a planner does not mind passing the tolerance, so we use 25% more, $\varphi=1.25/\pi=9.1$. One unexplained kWh then costs $9.1\times0.25=2.3$ cu on a checked day, 7.5 times the old price (share 0.6: 1.5 cu, 5 times). If every day is checked, $\varphi=1.25$ and one unexplained kWh costs 0.31 cu (0.20).

**Tolerance.** $\tau=0.2$ cu per day, about two standard deviations of $U^d$ for a prosumer that leaves its battery alone on announced days (0.24 cu for one reading, 0.11 for the decayed average).

**Decay factor.** For a random walk observed with noise, the best weights decay geometrically, and the factor follows from the ratio of monthly drift variance to noise variance. This gives 0.65 for one announced day and about 0.3 for daily totals.

**What theory does not cover.** Prop. 3 bounds what announced readings add, not the error of $\tilde n$. Gradual changes of the *shape* of the day are only followed up to $\tau$. The planner takes prices as given.

## 4. Experiment (fixed before the first run, except the rules marked in `run.py`)

- **Market:** that of H5, 20 prosumers, tight grid. On average 60% have solar and 80% a battery.
- **Drift:** consumption drifts by 25% in one year, as in H5. New here: the profile drifts too. Each hour's load is multiplied by a smooth daily curve that random-walks to a standard deviation of 25% after one year.
- **Settings:** `year` (360 days, own history of 28 days) and `new` (120 days, blocks of 10, start from the class average).
- **Prosumers:** day by day, or planning the whole program once with prices, net loads and announced days known, but not the secret days. Three rounds of repricing.
- **Rules:** see `RULES` in [run.py](run.py). Main comparison: fine on hourly distance, daily totals only, daily totals + announced days without a fine, with 4 secret checks, and with a check every day.
- **Trust:** constant against growing ($\rho\,k/(k+3)$ after $k$ readings), for announced and for secret days.
- **Pass rule:** that of H5, for both behaviours: gain at least 90% of a separate battery meter, profit after protection at least 0, unserved energy not higher. The discount leaves 5% of prosumers worse off and is chosen with hindsight.

**One approximation.** With 4 secret days, the planner uses the expected daily totals instead of the distribution over draws. With all days checked, and for all rules without daily totals, its expected cost is exact (tested).

**Expected** (written before the first run, except that one timing case of rule 1, without a changing profile, had been seen)
1. Announced days fail against planners with constant and with growing trust.
2. The fine on hourly distance lowers the gain below 90%.
3. Daily totals alone pass in the `year` setting, but follow a changing profile poorly.
4. Announced days + totals fail without the fine and pass with it.
5. Four secret checks and a check every day give about the same profit, with a larger discount for the four.
6. For new prosumers the fine also hits honest prosumers whose profile differs from the class average.

## 5. Local results (26 December 2026)

One one-year market and two markets with new prosumers, 20 prosumers each, both drifts at 25%, 210 cases. All numbers: [results/summary.md](results/summary.md). **Three markets are too few for firm conclusions.** The cluster job adds 10 markets.

ISO profit after protecting prosumers (cu per prosumer and day), day by day / planning ahead. **Bold: passes all goals under both behaviours.**

| Rule | One year, share 0.3 | One year, 0.6 | New, 0.3 | New, 0.6 |
|---|---|---|---|---|
| never updated | **2.15 / 2.28** | **1.52 / 1.56** | −2.46 / −2.42 | −3.74 / −3.70 |
| announced, constant trust 1 | 2.36 / 0.46 | 1.74 / −0.45 | 1.56 / −1.34 | 0.89 / −1.18 |
| announced, growing trust (mean 0.61) | **2.30 / 1.09** | 1.64 / 0.24 | 0.44 / −1.14 | −0.50 / −1.83 |
| announced, constant trust 0.61 * | **2.27 / 1.06** | 1.62 / 0.23 | 0.43 / −0.91 | −0.51 / −1.83 |
| secret, constant trust 0.6 | **2.86 / 2.68** | **2.12 / 1.64** | 0.32 / −0.03 | −0.73 / −1.07 |
| secret, growing trust (mean 0.37) | **2.59 / 2.66** | **1.87 / 1.72** | −0.47 / −0.58 | −1.62 / −1.75 |
| secret, constant trust 0.37 * | **2.58 / 2.64** | **1.86 / 1.69** | −0.50 / −0.60 | −1.65 / −1.78 |
| announced + fine on hourly distance | 1.31 / −1.35 | 0.88 / −1.38 | 0.65 / −4.01 | 0.28 / −1.70 |
| daily totals only | **2.34 / 2.41** | **1.85 / 1.79** | **1.30 / 0.94** | 0.55 / 0.22 |
| + announced days, no fine | 2.37 / 0.47 | 1.85 / −0.35 | 1.70 / −1.39 | 0.97 / −1.20 |
| + fine, 4 secret checks | 2.33 / 1.51 | 1.81 / −7.15 | **1.19 / 0.37** | 0.43 / −2.06 |
| + fine, checked daily | 2.34 / 1.53 | 1.83 / −6.58 | 1.32 / 0.41 | 0.63 / −2.11 |
| + split, no fine * | 2.37 / −0.61 | 1.85 / −0.87 | 1.63 / −1.83 | 0.84 / −2.86 |
| + split + fine, 4 secret checks * | **2.33 / 2.28** | **1.81 / 1.62** | **1.53 / 0.95** | 0.68 / 0.15 |
| + split + fine, checked daily * | **2.34 / 2.30** | **1.82 / 1.65** | 1.71 / 0.91 | 0.89 / 0.18 |
| + split + fine × 1.25, 4 secret checks * | **2.32 / 2.30** | **1.79 / 1.63** | **1.30 / 0.71** | 0.63 / 0.09 |
| + split + fine × 1.25, checked daily * | **2.33 / 2.29** | **1.81 / 1.64** | **1.54 / 0.72** | 0.75 / 0.03 |

\* Added after the first one-year market was seen, so these rows are exploratory until the cluster job confirms them.

**What we learned**
1. **Growing trust is only lower trust.** Against constant trust with the same mean, it changes the profit by at most 0.03 cu in 15 of 16 comparisons (0.22 in one). For new prosumers both are worse than constant trust 1 when prosumers do not plan, because they stay longer on a wrong start.
2. **A fine on the hourly distance fails everywhere**, as Proposition 1 says. It halves the gain of day-by-day prosumers.
3. **The first version of the fine failed for a reason we had missed.** In the one-year market with share 0.6, announced readings earned only 0.23 cu per day, as Proposition 3 promises. But planners paid 0.15 cu of quadratic charge instead of 3.28, and used 20 kWh of battery per day instead of 7. Their batteries ran together again.
4. **With the split, the fine works**, and without the fine the split does not. It passes at both shares in the one-year market. Against planners the ISO earns 1.4 to 2.3 cu more than with the same readings and no fine.
5. **A rate slightly above $1/\pi$ keeps planners inside the tolerance.** In the one-year market their fines fall from 0.27–0.75 cu per day to 0.01–0.02, at the same ISO profit. For new prosumers it lowers the profit by 0.1 to 0.2 cu, because it also raises the fines of point 8.
6. **Four secret checks and a check every day are about equal against planners.** For new prosumers the daily check needs a smaller discount (0.49 against 0.76, and 0.63 against 0.92).
7. **Daily totals alone do almost as well, without any fine.** In the one-year market, announced days with a fine add nothing. For new prosumers they add 0.1 to 0.4 cu if prosumers do not plan, and nothing if they do.
8. **The fine also hits new prosumers who plan nothing.** About 60% of them pay one, on average 0.2 to 0.4 cu per day, because their real profile differs from the class average.
9. **Open case:** nothing passes for new prosumers at share 0.6. The best rules leave a small profit but only 77% to 85% of the gain.

**Against the expectations of Section 4:** 1 held except growing trust at share 0.3, which passed narrowly. 2 held. 3 held for passing, but totals followed the changing profile better than expected (error 2.8 kWh, never updated 3.2). **4 failed**, and led to the split. 5 held. 6 held.

**Limits.** Few markets. The discount is chosen with hindsight. Prosumers can only use their battery, they cannot switch off solar panels or waste energy, so Proposition 2 is strongest here. Planners know prices and net loads in advance.

## 6. Run

```
python -m pytest research/h7_checked_days                                # 38 tests, 1 minute
python -m research.h7_checked_days.run --settings year --seeds 0         # local
mkdir -p logs && sbatch research/h7_checked_days/slurm/run.sbatch        # cluster, 10 markets
python -m research.h7_checked_days.run --table                           # after the cluster job
```
