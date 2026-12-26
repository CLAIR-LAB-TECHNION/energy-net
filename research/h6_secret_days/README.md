# H6: what if prosumers do not know the measuring days?

In H5 every prosumer knows its measuring days, and a prosumer that plans the whole program uses its battery on them to move its baseline. Here the days are secret. Everything else (markets, batteries, prices, tariff) comes from `h5_strategic/core.py`, which is only read. Deleting this folder removes the experiment.

## Setting

- **Blocks.** The program is cut into blocks of $L$ days ($L=30$ in the one-year program, $L=10$ for new prosumers). In each block the ISO draws one measuring day $J_k$ per prosumer, uniformly at random.
- **Billing.** Every day is billed at the new tariff, also the measuring day. Otherwise the bill would reveal it.
- **Update.** The baseline changes only at the end of a block. Otherwise the change would reveal the day.
- **Baseline.** $\hat n^d = \bar n^d + \frac{\rho}{5}\sum_k R_k$ over the last five finished blocks $k$. Here $\bar n^d$ (kWh per hour) is the first estimate, $R_k=q^{J_k}-\bar n^{J_k}$ (kWh per hour) is the surprise on the secret day, and $\rho\in[0,1]$ is the trust.

## Prosumers

- **Day by day:** each day is optimized alone with its current baseline.
- **Planner, secret days:** minimizes its expected cost over the rest of the program. It knows prices, the rule and its current baseline, but not $J_k$. It plans again at the start of every block.
- **Planner, told days:** the same, but it knows every $J_k$. The billing is the same as with secret days, so the difference is the pure effect of secrecy.
- **Known days (H5):** the old setting. Measuring days are known and billed at the old tariff.

**The expected cost is exact.** The blocks are independent, so the expected square of the distance from the baseline is the square of its mean plus the variance of the average of five readings. Both are convex in the battery schedule, and the test compares them with a full enumeration of all draws. Two things are not exact: the plan does not anticipate that it will be revised after the next block, and prices come from three rounds of repricing, as in H5.

## Expected before the first run

1. Planning moves the baseline much less than with known days (about 7 kWh per prosumer and day).
2. Secret readings contain the normal use of the battery. With $\rho=1$ the baseline follows it, also when prosumers plan day by day, and the payment for it fades.
3. Planners expect this and use the battery less, so the welfare gain falls.
4. Less trust brings part of the gain back, but follows drift more slowly.

## Pass rule (the goals of H5, not changed)

A tariff passes if, for day-by-day prosumers **and** for planners: the welfare gain is at least 90% of the reference (separate battery meter, day by day), the ISO's profit after protection is at least 0, and unserved energy does not increase. Profit after protection is the profit minus the smallest flat discount that leaves at most 5% of prosumers worse off under either behaviour. The discount is chosen with hindsight.

## Run

From the `energy-net` root:

    python -m pytest research/h6_secret_days -q
    python -m research.h6_secret_days.run --part main      # trust 1, the setting of the proposal
    python -m research.h6_secret_days.run --part trust     # exploratory: less trust, better load forecast
    python -m research.h6_secret_days.run --table

`slurm/run.sbatch` runs everything with 10 markets. Finished cases are kept in `results/runs.jsonl` and skipped.

## Results (26 December 2026, 224 cases, 20 prosumers)

Full table: `results/summary.md`. Below: ISO profit after protection (cu per prosumer and day) and welfare gain when all prosumers plan ahead, for flexible shares 0.3 / 0.6.

| Baseline | One year (3 markets) | Pass | New prosumers (5 markets) | Pass |
|---|---|---|---|---|
| never updated | 1.78 / 0.87, gain 108% / 102% | yes / yes | −2.18 / −3.69, gain 104% / 96% | no / no |
| known days, trust 1 | 0.24 / −0.63, gain 81% / 62% | no / no | −1.00 / −1.17, gain 75% / 65% | no / no |
| same billing as secret, but told the days | 0.15 / −0.86, gain 85% / 66% | no / no | −1.44 / −1.83, gain 87% / 71% | no / no |
| secret days, trust 1 | 1.77 / 0.59, gain 93% / 72% | yes / no | 0.59 / −0.35, gain 90% (89.9%) / 83% | no / no |
| secret days, trust 0.5 (exploratory) | 2.13 / 0.97, gain 109% / 99% | yes / yes | −0.51 / −1.84, gain 107% / 99% | no / no |
| secret days, trust 0.25 (exploratory) | 2.00 / 0.94, gain 110% / 102% | yes / yes | −1.38 / −2.74, gain 106% / 99% | no / no |

1. **Secrecy removes most of the ISO's loss.** Told and secret days differ only in what prosumers know, and profit is 1.5 to 2.0 cu higher with secret days.
2. **With clean earlier readings, secret days and trust 0.5 pass for both shares.** Never updating passes as well, with a somewhat lower profit.
3. **New prosumers remain unsolved.** Full trust learns the baseline but takes part of the payment for flexibility away. Less trust keeps the payment but also keeps the error of the class average, so the discount becomes too large.
4. **Secret days move money from prosumers to the ISO.** With trust 1 in the one-year program, 77% / 85% of day-by-day prosumers pay more than under the old tariff before the discount (8% / 8% with known days). Their baseline follows their battery, so they use it more and more for a reward that fades.

Against the expectations: 1 and 4 held for one year. For new prosumers, less trust brought the gain back but not the protection. 2 held for the payment, but day-by-day prosumers use the battery more, not less. 3 held against a baseline that is never updated, not against known days.

**Limits.** Few markets. 20 prosumers. The trust values are exploratory and need a new set of markets. Prices from the true total load change the profit by at most about 0.2 cu, so the wrong load forecast is not the reason. Prosumers know prices in advance, and the discount uses hindsight.
