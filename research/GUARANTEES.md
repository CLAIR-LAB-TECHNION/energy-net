# Is any candidate problem hard, and do the guarantees mean anything?

Date: 2026-12-25. Every number comes from the linked results file. Synthetic market, exact prosumer responses (B3), no use of (B1) except where stated.

**Conclusion.** No candidate H0 to H4 passes all three tests fixed in advance, and in small markets the five-way trade-off (H5) is also too easy. The H5 verdict is open until the large-market experiment is done. A simple tariff, priced from today's forecast, solves most of each problem.

## Decision table

The rule was: a gap of at least 10% after the standard fix passes, and below 5% fails. Theory passes only if the result does not follow directly from known theorems.

| Candidate | Missed gain with the standard fix | Standard fix | What theory gives | Verdict |
|---|---|---|---|---|
| **H0** daily tariff without (B1) | 4% in the base case, 2 to 8% over 12 settings | anchored tariff, price from today's forecast, $c=0.03$ | guaranteed share 0.86 to 0.95, known only after the day | **fails**, too easy |
| **H1** final prices on a sliding window | 6 to 10% of the clairvoyant gain, which includes foresight | sliding window, or daily prices plus a non-binding forecast | losses bounded by a constant. Performance bound contains a regret term that we did not evaluate | **fails on theory**, gap inconclusive |
| **H2** meaningful clairvoyant bound | the tariff reaches 89 to 92% of the bound | known duality | daily problem: exact benchmark from one convex program. Sliding window: valid bound, but our penalties did not tighten it | **fails** for the daily problem, inconclusive for the window |
| **H3** the baseline is never observed | 8% and 14% (flexible share 0.3 and 0.6), the same as with a known baseline | load forecast plus a safety discount | certain protection at no cost is impossible, by an elementary argument | **fails on efficiency**, remains a question of who pays |
| **H4** learning the devices | at most 1.5 points below knowing every device | simple fit from 10 days of meter data plus the product datasheet | not studied | **fails**, RL is not needed for this |

**Openness** was not searched systematically, because no candidate passed the first two tests.

## What each guarantee says

| Guarantee | Says | Does not say |
|---|---|---|
| Anchored tariff, protection ([H0.1a](h0_idle_anchor/THEORY.md)) | nobody pays more than under the old tariff, at any price | anything when the baseline is wrong |
| Anchored tariff, performance ([H0.1c](h0_idle_anchor/THEORY.md)) | loss is at most price error plus a curvature term | the loss before the day |
| Certificate after the day ([H0.2](h0_idle_anchor/THEORY.md)) | a loss bound without knowing the optimum | much at small curvature: guaranteed share 0.04 to 0.80 at $c=0.03$ |
| Sliding window, protection ([H1.1](h1_sliding_window/THEORY.md)) | losses never accumulate beyond a constant | that a prosumer is ahead at every moment. The worst was 2.0 cu behind at $c=0.03$ |
| Clairvoyant bound ([H2.1](h1_sliding_window/THEORY.md)) | no tariff can save more | how much of the remaining 8 to 11% any real policy could win |
| Unknown baseline ([H3.1](h3_unknown_baseline/THEORY.md)) | certain protection costs the ISO money on some population | that the cost is large. It is about 0.3 cu per prosumer and day |

## Findings behind the table

- **CPR.** On the same days, with (B1) true, certified Pareto rounds capture 0.41 of the gain and the anchored tariff 0.91 ([cpr.md](h0_idle_anchor/results/cpr.md)).
- **Sliding window.** It captures 0.90 of the clairvoyant gain. Prices posted at midnight capture 0.84, and 0.90 with a non-binding forecast of later prices ([summary.md](h1_sliding_window/results/summary.md)).
- **Lead time.** One hour of notice is no better than 24 hours: the difference is between -0.006 and +0.013.
- **Where the last gap comes from.** Without news, the tariff misses 12.5% with a rough device model and 2 to 3% with the true one ([no_news.md](h1_sliding_window/results/no_news.md)). So the form of the tariff is nearly optimal.
- **Learning.** The meter reveals capacity and efficiency but not the power limit, which curvature keeps out of reach. The datasheet closes that hole ([learning.md](h1_sliding_window/results/learning.md)).
- **Unknown baseline.** A free daily opt-out protects everyone and costs 3 and 10 points of the gain. A safety discount costs none, but leaves 6 to 9% of prosumer-days worse off, and more as consumption drifts ([summary.md](h3_unknown_baseline/results/summary.md)).

## What makes the problem easy

**Any curved bill**, personal or not. One bill that is the same for everyone, $\lambda^\top y+\frac c2\lVert y-r\rVert^2+w$ with a common reference $r$ and a common fixed amount $w$, is as efficient as the personal one ([common.md](h0_idle_anchor/results/common.md), 10 seeds, $c=0.03$, $r$ = mean planned usage).

| Setting | Personal bill, captured | Common bill, captured | Worse off, personal | Worse off, common |
|---|---|---|---|---|
| base | 0.955 | 0.961 | 0% | 24% |
| flexible share 0.6 | 0.925 | 0.943 | 0% | 35% |
| general devices | 0.940 | 0.944 | 0% | 24% |
| outages x2 | 0.971 | 0.975 | 0% | 14% |

- **What personal references buy is protection, not efficiency.** This agrees with Proposition H3.2: a common reference is a large baseline error, and such an error is mainly a transfer.
- The common bill already returns the whole ISO gain in equal parts, and the largest loss is still about 8 cu in one day. Other ways to share the gain were not tested.
- Without any curvature, one linear price from the same forecast captures 0.10 in the base case. This is the known herding effect, so linear prices were not studied further.

## H5: all five guarantees, with prosumers that plan the whole program

**Question.** Prosumers minimize their own or their coalition's cost over the whole program. Can one simple tariff still give (a) protection, (b) ISO revenue, (c) reliability, (d) efficiency and (e) robustness of these to planning?

**Verdict: open.** In markets of 20 and 60 prosumers the answer is yes, so by the rule fixed before the runs the trade-off is too easy there. A test with 10,000 prosumers, new arrivals and a reliable grid decides ([LARGE_MARKET.md](h5_strategic/LARGE_MARKET.md)). The design is the anchored tariff with a baseline frozen before the program is announced, plus a small flat discount.

The rule: under every behaviour, at most 5% of prosumers worse off over the program, ISO profit not below the old tariff, unserved energy not higher, and at least 90% of the reference gain.

| Days | Prosumers | Flexible share | Discount (cu per prosumer and day) | ISO profit after it | Gain | All five |
|---|---|---|---|---|---|---|
| 30 | 20 / 60 | 0.3 | 0.05 / 0.08 | 1.56 / 1.57 | 100% | yes |
| 30 | 20 / 60 | 0.6 | 0.06 / 0.14 | 0.97 / 0.93 | 100% | yes |
| 120 | 20 / 60 | 0.3 | 0.03 / 0.12 | 1.91 / 1.72 | 100% | yes |
| 120 | 20 / 60 | 0.6 | 0.11 / 0.20 | 1.14 / 0.99 | 100% | yes |
| 360 | 20 / 60 | 0.3 | 0.20 / 0.16 | 1.82 / 1.84 | 100% | yes |
| 360 | 20 / 60 | 0.6 | 0.32 / 0.39 | 0.98 / 0.90 | 99% | yes |

10 markets per setting, worst case over day-by-day and whole-program planning ([summary.md](h5_strategic/results/summary.md)).

- **Other behaviours.** With a frozen baseline and a price posted from forecasts, neither the baseline nor the price reacts to usage. A coalition's summed cost then splits into its members' own costs, so a coalition behaves like members that plan separately. Rules based on past prices equal day-by-day planning, because there is no measuring day. RL prosumers have not been run.
- **Hindsight.** With the discount set from the other nine markets, 4 to 6% are worse off on average. In single markets it can reach 20%. Twice that discount gives 4% or less and leaves the ISO at least 0.52 cu.

**What fails is a baseline that is updated from readings.** One year, 20 prosumers, 3 markets, measured every 30 days:

| Flexible share, drift | ISO profit after protection, day-by-day | The same, whole-program | Gain, whole-program |
|---|---|---|---|
| 0.3, 0.25 | 1.88 | 0.24 | 77% |
| 0.3, 0.5 | 2.07 | 0.43 | 82% |
| 0.6, 0.25 | 1.20 | -0.63 | 58% |
| 0.6, 0.5 | 1.41 | -0.42 | 68% |

**What is proved** ([THEORY.md](h5_strategic/THEORY.md)). The revenue bound holds for any policy (H5.1). Protection of everyone pays for movement that did not happen (H5.3). Planning distorts an updated baseline above a threshold (H5.4). With many prosumers and a frozen baseline, coalitions gain nothing and averages settle (H5.6). The reward for moving an updated baseline does not shrink with the number of prosumers (H5.9). Each result is elementary or follows a known principle.

**What is new.** We found no paper with all five guarantees. The design that passes is close to known practice: two-part real-time pricing with a historical baseline ([Borenstein](https://www.nber.org/papers/w11594.pdf)), plus curvature and a discount.

**Limits**
- The drift of consumption (standard deviation 0.25 of log consumption after a year) is an assumption. We found no source for it.
- The synthetic market has frequent scarcity under the old tariff, which makes the ISO's profit large.
- A frozen baseline needs readings from before the announcement. For prosumers without them, no baseline tested so far meets all five. That test is exploratory ([CONCLUSIONS.md](h5_strategic/CONCLUSIONS.md), Section 3).

## Limits of H0 to H4

- H1, H2 and H4 assume the ISO knows each net load. H3 does not combine an unknown baseline with fitting the devices.
- H3 ran at $c=0.1$, where a known baseline already misses 8 and 13%.
- H1 forecasts treat the base-load error as its mean, which is not the exact expected cost. The bound in H2 uses exact base-load forecasts and has only outages as news.
- H2 and H4 live in `h1_sliding_window/`, because they need its simulator.
