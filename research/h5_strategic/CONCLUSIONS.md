# Conclusions: five guarantees when prosumers plan ahead

Status: 2026-12-25. **Preliminary.** These results come from 20 and 60 prosumers and a grid with frequent shortages. No verdict is final until the large-market experiment is done ([LARGE_MARKET.md](LARGE_MARKET.md)). Proofs are in [THEORY.md](THEORY.md), full tables in [results/summary.md](results/summary.md) and [results/newcomers_120_class.md](results/newcomers_120_class.md).

## 1. Question

Many prosumers with batteries share one grid. The independent system operator (ISO) wants to replace a flat tariff with one that pays prosumers for shifting energy. We ask whether a single tariff can provide five guarantees:

- **Protection.** At most 5% of prosumers have a higher total cost over the program than under the old tariff. The total cost is the bill plus battery wear.
- **Revenue.** The ISO earns no less than under the old tariff.
- **Reliability.** Unserved energy does not rise.
- **Efficiency.** The tariff captures at least 90% of the reference welfare gain.
- **Robustness.** The first four hold when prosumers, alone or in coalitions, minimize their cost over the whole program.

The reference gain is what the same tariff captures when the ISO meters each battery separately and prosumers plan one day at a time.

**The tariff.** Each prosumer has a baseline, the ISO's estimate of its usage with an idle battery. The prosumer pays the old price for its usage. It also pays, or receives, the price difference for each deviation from the baseline, plus a small charge that grows with the square of the deviation. A flat discount covers errors in the baseline.

## 2. Answer

**In these small markets, one simple tariff provides all five guarantees when the ISO has readings from before the program.** The ISO freezes the baseline before it announces the program and adds a flat discount.

- **It passes in every planned setting.** We tested 12 settings with 20 or 60 prosumers, flexible shares of 0.3 and 0.6, and programs of 30, 120 and 360 days. Each setting has 10 simulated markets.
- **The discount is small.** Protection takes 0.03 to 0.39 cu per prosumer and day. The ISO keeps a profit of at least 0.90 cu after paying it.
- **Little efficiency is lost.** The tariff captures at least 99% of the reference gain.
- **Planning ahead does no harm.** A frozen baseline and a price posted from forecasts do not react to usage. Prosumers and coalitions therefore have nothing to influence.

By the rule we fixed before the experiment, the five-way trade-off is too easy in these settings. Whether this holds in a market with thousands of prosumers and a reliable grid is open. The design is also close to known practice, because [two-part real-time pricing](https://www.nber.org/papers/w11594.pdf) already bills deviations from historical usage. We do not claim it as a contribution.

## 3. Where the trade-off appears

**The guarantees conflict when the ISO must learn the baseline from readings that prosumers control.** Table 1 compares three sources of the baseline.

**Table 1.** ISO profit after protection (cu per prosumer and day) and share of the reference gain, for flexible shares 0.3 / 0.6. All rows have 20 prosumers. The first two rows cover 360 days with 10 and 3 markets. The last covers 120 days with 5 markets, so its values are not directly comparable with the others. Each design has one discount for both kinds of planning.

| Source of the baseline | Profit, day-by-day planning | Profit, whole-program planning | Gain, whole-program planning | All five |
|---|---|---|---|---|
| readings from before the program, frozen | 1.82 / 0.98 | 1.92 / 1.00 | 108% / 102% | yes |
| the same, updated from readings every 30 days | 1.88 / 1.20 | 0.24 / -0.63 | 77% / 58% | no |
| no earlier readings: average of all prosumers, updated every 10 days | 1.25 / 0.46 | -1.00 / -1.17 | 75% / 65% | no |

- **Planning ahead creates the conflict.** Both updated baselines keep the ISO profitable when prosumers plan day by day. When prosumers plan the whole program, they run their batteries differently on the days that set the baseline. No bad intent is needed, because this lowers their cost.
- **Prosumers without earlier readings cannot use a frozen personal baseline.** With the average of all prosumers as their baseline, about half of them pay more. Protecting them costs the ISO more than it earns at full price differences. Passing on only a quarter of the price difference lowers this cost, but then the gain falls to 85% or less.
- **A free choice to leave does not repair this.** About half of the prosumers leave, and the gain falls to between 34% and 69%. This test lets each prosumer know the outcome before it decides.

These comparisons are exploratory. We designed the tests of prosumers without earlier readings after the first results, so they do not count towards the rule in Section 2.

**A waiting month.** New prosumers can stay on the old tariff for 28 days, after which their baseline is frozen. Over one year and 3 markets, this keeps 90% / 91% of the gain when prosumers plan day by day. When they plan the whole program, the ISO loses money and welfare falls. In that test all prosumers wait in the same month, and we did not check that prices had settled, so we do not report the size of the loss. The large-market experiment tests the design with prosumers who arrive at different times.

## 4. What theory explains

- **Revenue holds against any policy.** The same bound on the ISO's loss holds whether prosumers optimize, learn or form coalitions. They can cause a loss only through the baseline error and through a price that differs from the marginal cost (Theorem H5.1).
- **Certain protection has a price.** Two prosumers with the same meter readings get the same bill. A tariff that protects an active prosumer must therefore also pay an idle one whose readings look the same (Theorem H5.3).
- **Frequent use of one reading invites planning.** A prosumer that knows the prices uses its battery on a measuring day once the reading counts on enough later days. The reward is the number of days times the price spread, and it must exceed the wear and energy loss of the battery (Theorem H5.4).

Each proof is elementary or follows a known principle. A new theoretical contribution would have to bound the loss that remains under the best way to learn a baseline.

## 5. Limits

- **Learned policies are untested.** The experiments use exact planners that know prices in advance. The runs with reinforcement learning (RL) are prepared for the cluster.
- **Consumption drift is assumed.** We found no source for the change in one prosumer's usage from year to year.
- **The market is synthetic.** It has frequent shortages under the old tariff, so the ISO's profit is large and pays for protection more easily.
- **Protection holds on average.** With the discount set from the other markets, up to 20% of prosumers pay more in a single market.

## 6. Conclusion

A tariff can protect prosumers, the ISO and the grid at once when it rests on readings that nobody had a reason to influence. The difficulty starts when such readings are missing or out of date, because the ISO must then learn from prosumers who benefit from what it learns. The open question for the thesis is therefore how an ISO can learn a baseline from prosumers who plan ahead, and what each guarantee costs while it learns.
