# H9: is a simple computed trust enough?

RQ1 of the proposal asks whether the ISO has to *learn* whom to trust. This folder tests a rule without any learning. It can be deleted without breaking anything else (it only imports from `h7_checked_days` and `h5_strategic`).

## 1. The rule

All prosumers have the combined rule: daily totals with full trust, hours from the average of all days with trust $\rho$ (decay factor 0.65 per block of 10 days). The trust depends on the battery only:

- **no battery:** $\rho=1$. Nothing can move the readings except habits.
- **a battery:** $\rho=0.37$, as in Table 2 of the proposal.

It is compared with $\rho=0.37$ for everybody.

## 2. Markets

20 rational prosumers that plan the whole program of 120 days and know prices, weather and their own net loads. Flexible share 0.3 or 0.6, habits drift by 25% per year, 1 to 6 prosumers per market have no battery.

- **All new:** the markets of Table 2. No prosumer has readings from before the program, so each first estimate is the average of all prosumers.
- **Half new:** a random half is new, and its first estimate is the average of the other half. This is the market that RQ1 plans.

## 3. Measures

The first four goals of the proposal. The **rebate** is the smallest flat amount with which at most 5% of prosumers pay more, chosen with hindsight, one for new prosumers and one for the others. **Gain** is the welfare gain as a share of a market with a separate meter on each battery.

## 4. What was expected (written before the results)

- **The rebate falls clearly.** In the stored runs of h7 at share 0.3 and $\rho=0.37$, all 10 of the 200 new prosumers that pay more than the rebate have no battery. At share 0.6 it is 9 of 10.
- **The gain hardly changes.** A prosumer without a battery cannot respond. Its trust only improves the ISO's forecast.
- **Goals:** share 0.3 is borderline (89.7% before), and share 0.6 still misses the 90% (83% before).

Without solving anything, the baseline errors of the 31 prosumers without a battery (10 markets, all new) are 14.8 kWh per day in the first 10 days for every trust. After day 20 they are 7.1 to 7.3 with $\rho=0$, 4.8 to 4.9 with 0.37, and 2.5 with 1.

## 5. Results

Full tables: [results/summary.md](results/summary.md). Profit and rebates are in cu per prosumer and day. Profit is what the ISO keeps after the rebates.

**5a. The rule that was planned (no battery 1, battery 0.37).** It does what was expected. The rebate falls, the gain does not move, and no goal changes from missed to met.

| Markets | Share | Trust | Rebate, new prosumers | Profit | Gain | Four goals |
|---|---|---|---|---|---|---|
| All new (4) | 0.3 | 0.37 for all | 0.81 | 1.24 | 89.6% | no |
| | | no battery 1, battery 0.37 | 0.41 | 1.60 | 89.4% | no |
| All new (4) | 0.6 | 0.37 for all | 0.76 | 0.50 | 82.8% | no |
| | | no battery 1, battery 0.37 | 0.63 | 0.60 | 83.0% | no |
| Half new (3) | 0.3 | 0.37 for all | 0.20 | 1.81 | 94.0% | yes |
| | | no battery 1, battery 0.37 | 0.21 | 1.82 | 93.6% | yes |
| Half new (3) | 0.6 | 0.37 for all | 0.52 | 0.85 | 86.5% | no |
| | | no battery 1, battery 0.37 | 0.41 | 0.90 | 85.9% | no |

**5b. Trust 0 for battery owners.** This was added after 5a was seen, because the gain depends on battery owners only. Markets 0 to 2 suggested it, and markets 3 to 5 were run afterwards as a fresh check (gain 93.9% at share 0.3 and 91.5% at share 0.6). All six half-new markets:

| Share | Trust | Rebate, new prosumers | Profit | Gain | Four goals |
|---|---|---|---|---|---|
| 0.3 | 0.37 for all | 0.76 | 1.73 | 94.7% | yes |
| | 0 for all | 1.07 | 1.19 | 93.0% | yes |
| | no battery 1, battery 0 | 0.48 | 1.46 | 93.0% | yes |
| 0.6 | 0.37 for all | 0.89 | 0.78 | 87.3% | no |
| | 0 for all | 0.89 | 0.66 | 91.1% | yes |
| | no battery 1, battery 0 | 0.50 | 0.84 | 91.0% | yes |

Differences between two rules on the same six markets, with 95% t-intervals:

- **No battery 1 against 0, battery owners at 0:** profit +0.27 ± 0.12 (share 0.3) and +0.18 ± 0.08 (share 0.6). Gain -0.1 ± 0.7 and -0.2 ± 1.8 points, so no visible effect.
- **No battery 1, battery 0 against 0.37 for all:** gain -1.9 ± 1.5 points at share 0.3 and +3.6 ± 2.6 points at share 0.6.

In markets with only new prosumers, no trust that was tested meets the four goals at share 0.6. The gain is 77% to 84%.

**5c. What follows**

1. **The trust of prosumers without a battery decides about money, not about welfare.** Full trust lowers the rebate. The welfare gain is the wrong measure for it.
2. **The trust of battery owners decides about welfare.** Low trust is better at share 0.6, and 0.37 is better at share 0.3.
3. **RQ1 as planned does not need RL.** In half-new markets a rule with two numbers meets the four goals, and so does one trust of 0 for all, with less profit. What is left to choose is one number per market.
4. **Not covered:** sudden changes of habits. A battery owner with trust 0 never gets its hours corrected, so this rule should fail there. This is a conjecture, the simulator has no such changes yet.

**Limits.** Three to six markets of 20 prosumers, 18 prosumers without a battery in the six half-new markets, rebates chosen with hindsight. At share 0.6 the 91% is an average, and three of the six markets are slightly below 90%.

## 6. How to run

```
python -m pytest research/h9_computed_trust                                   # under 1 minute
python -m research.h9_computed_trust.run --kinds new --seeds 0 1 2 3 --rules "none 1, battery 0.37"
python -m research.h9_computed_trust.run --table                              # writes results/summary.md
mkdir -p logs && sbatch research/h9_computed_trust/slurm/trust.sbatch         # all rules, 10 markets
```

The first test checks that equal trusts for everybody give exactly the numbers of h7.
