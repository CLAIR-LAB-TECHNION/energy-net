# Handoff: results of S2 for the rewrite of the proposal

Written on 30 December 2026 for the Claude Code agent in VS Code. The cluster runs were made with commit `460ba28`. **Updated on 1 January 2027 with the results of experiment 3 (PPO) and of the 80% rule.** In all results of this file, prosumers still saw the shortage. This was changed on 1 January 2027 (README.md).

**Your task:** begin the full rewrite of `Research proposal/Afek_Ben_Simon_Research_Proposal.tex`, as the plan says. This file gives you the results, what they allow us to claim, and what is still open.

## 1. Read first, in this order

1. **The plan:** `C:\Users\Afek\.claude\plans\proposal-edit-29-12-26.md`. Its last part ("After your check") describes the rewrite.
2. This file. **Where it differs from the plan, the later decisions in Section 3 count.**
3. [README.md](README.md), [FORMULATION.md](FORMULATION.md), [THEORY.md](THEORY.md), [ASSUMPTIONS.md](ASSUMPTIONS.md).
4. `Research proposal/CLAIR_research_template.pdf` for the order of the sections.
5. The present proposal, for its LaTeX setup and the parts that can stay.

## 2. Rules

- Use the skill `/academic-writing`.
- **Back up first.** The version of 29 December, 18:46, is already in `Research proposal/drafts/backups/`. If the `.tex` or `.bib` was saved later, copy it there again, with the time in the name.
- Do not commit or push. Do not start experiments.
- Every number must come from `results/`. Do not fill a gap with a guess. Write `\todo{...}` instead.
- Report expectations that were not met as plainly as the others.
- **Style:** short plain sentences. "Prosumer", never "household". No "cheating", "gaming" or "attack". No semicolons and no em-dashes. Every symbol is explained with its unit when it first appears.
- Money has a free unit. The research ignores all regulation and uses no linear prices. Do not suggest either.

## 3. Decisions made after the plan

| Topic | In the plan | Now |
|---|---|---|
| What stays open to every prosumer | today's tariff, with Israeli prices | a **base tariff**: 0.64 per kWh bought, 0.48 per kWh sold, **with** the quadratic penalty. No Israeli numbers |
| Menu | three pairs of curvature and discount | two contracts, the new tariff and the base tariff. Three curvatures brought nothing in the proof of concept |
| Personal parts | baseline, curvature, discount | only the baseline |
| Price gap | between 0 and today's difference | between 0.02 and 0.16, chosen by the ISO |
| Reliability | unserved energy may not rise | at most 0.002% of all energy may stay unserved |
| Solar panels | known | the ISO knows who has panels, not their size, and never sees their production |
| Yearly chance of a change | car 2%, panels 3%, moving 10% | car 2%, panels 1%, moving 7%. The experiments use two scenarios with many more changes |
| Rule from online algorithms | to be proved | correct, but set aside (Theorem 6 in THEORY.md). Not for the proposal |
| Corollary 1 | none | for our notes, not for the proposal |

## 4. What is finished

| Experiment | Size | State |
|---|---|---|
| Tests and error of the best responses | 15 tests, 12 prosumers | done, all passed |
| 1, fixed population | 5 markets of 1,000 prosumers, 3 of 10,000, judged on 100 years | done |
| 2, sudden changes | 5 markets of 1,000 prosumers, 12 months, 2 scenarios, and 9 moved populations | done |
| 3, RL for the ISO (PPO) | 5 training seeds, each tested on 20 new groups of 60 and 5 new groups of 1,000 prosumers | done, **without** the rule that 80% take part |

Full tables: `results/fixed.md`, `results/changes.md`, `results/learn.md`.

## 5. Results

All money is per prosumer and day, compared with everybody on the base tariff. "±" is a 95% interval over 5 markets.

### Experiment 1: a fixed population (1,000 prosumers)

| Tariff | ISO earns more | Prosumers save | Grid cheaper by | Share of the planner's benefit | Unserved energy, mean | Worst market |
|---|---|---|---|---|---|---|
| **our tariff** | 0.72 | 0.17 | 0.89 | 73% | 0.0014% | 0.0015% |
| our tariff without a fee | −0.43 | 1.36 | 0.93 | 76% | 0.0016% | 0.0020% |
| same average price on every day | 0.71 | 0.18 | 0.89 | 73% | 0.0014% | 0.0017% |
| price = marginal cost | −0.01 | 0.00 | −0.01 | −1% | 0.0017% | 0.0022% |
| ISO knows the batteries | 0.73 | 0.16 | 0.90 | 73% | 0.0014% | 0.0020% |
| ISO knows the size of panels | 0.77 | 0.14 | 0.91 | 75% | 0.0010% | 0.0015% |
| battery wear 0.15 | 0.29 | 0.05 | 0.34 | 57% | 0.0006% | 0.0010% |

- **The planner** controls all batteries and does not know the future. It makes the grid cheaper by 1.22. No policy can reach more than 1.42.
- **Our tariff:** ISO +0.72 ± 0.06, prosumers +0.17 ± 0.05. In single markets it reaches 70% to 75% of the planner. 69% of the prosumers take part and pay a fee of 1.52 per day.
- **10,000 prosumers, 3 markets:** ISO +0.75, prosumers +0.13, 73% of the planner. So the share is the same at both sizes.
- **Distance from the best ISO profit** (certificate, Theorem 3): at most 0.70. This is a wide bound, almost as large as the profit itself.
- **"Smallest gap" and "without the rising weight"** gave exactly the same numbers as our tariff. The ISO always chose the smallest allowed gap (0.02), and the reliability limit held without a higher weight.

| Expectation, written before the run | Result | |
|---|---|---|
| 1. Our tariff reaches 40 to 70% of the planner | 73% | **not met**, higher |
| 2. Knowing the size of the panels adds at least 10 points | +2 points | **not met** |
| 4. Without the rising weight, more than 0.002% is unserved in at least one market | at most 0.0015% | **not met** |
| 8. Homes with only a battery sell less than 0.5 kWh per day | 2.43 kWh | **not met** |
| 3. Marginal cost prices lose most of the benefit | −1% | met |
| 5. Not knowing the batteries costs less than 15% of the profit | 0.014 ± 0.037, about 2% | met |
| 6. Without a fee, prosumers save more and the ISO earns much less | 1.36 and −0.43 | met |
| 7. Wear of 0.15 cuts the grid benefit by more than half | 0.89 to 0.34 | met |

### Addition to experiment 1: at least 80% take part, and marginal cost prices for everybody

**The 80% rule was dropped on 1 January 2027, before these results were known.** They show what the rule would have cost. Files: `results/fee_80_2027-01-01/`.

| Tariff | Prosumers | ISO earns more | Prosumers save | Share of the planner's benefit | Take part | Fee per day | Unserved energy, worst market |
|---|---|---|---|---|---|---|---|
| our tariff | 1,000 | 0.72 ± 0.06 | 0.17 ± 0.05 | 73% | 69% | 1.52 | 0.0015% |
| 80% take part | 1,000 | 0.44 ± 0.13 | 0.51 ± 0.13 | 78% | 81% | 1.02 | 0.0020% |
| our tariff | 10,000 | 0.75 ± 0.08 | 0.13 ± 0.02 | 73% | 64% | 1.63 | 0.0014% |
| 80% take part | 10,000 | 0.45 ± 0.02 | 0.55 ± 0.04 | 84% | 80% | 0.99 | 0.0008% |
| marginal cost, everybody has to take part | 1,000 | −68.5 ± 9.1 | 14.1 ± 1.5 | far below zero | 100% | 0 | 4.7% |

"±" is a 95% interval over 5 markets (1,000 prosumers) or 3 markets (10,000).
- **Against our tariff,** the ISO earns 0.28 ± 0.14 less with the 80% rule, and prosumers save 0.34 ± 0.15 more. With 10,000 prosumers it is 0.30 ± 0.09 less and 0.42 ± 0.05 more.
- **The grid becomes cheaper than with our tariff:** by 0.06 ± 0.06 more with 1,000 prosumers, and by 0.13 ± 0.04 more with 10,000. So our tariff, with the most profitable fee, is not the best one for the whole system.
- **The real share is not always 80%.** The ISO sets the fee for the population it expects. In single markets 79.8% to 82.3% took part with 1,000 prosumers, and 79.5% to 80.6% with 10,000.
- **Nobody with 1,000 prosumers paid over 0.02 per day more than on the base tariff.** With 10,000 it was 0.01% in one of three markets.
- **Price gap:** the ISO chose 0.08 in all markets of 10,000 and in one of five markets of 1,000, otherwise 0.02. We did not expect this and have not checked why.
- **Marginal cost prices for everybody:** between 3.0% and 4.7% of all energy is not served, and the grid becomes 54 more expensive per prosumer and day. This is surprisingly bad. Before it is used in the proposal, check whether the prices still match the load that they cause in the test.

### Experiment 2: sudden changes (1,000 prosumers, 12 months)

About 410 to 460 changes per market and year. "Fast electrification" means 20 times as many cars and panels. "Five times" means five times as many changes of every kind.

| New design | Fast: ISO profit | Fast: designs per year | Five times: ISO profit | Five times: designs per year |
|---|---|---|---|---|
| never | 0.871 | 0 | 0.804 | 0 |
| every month | 0.854 | 11 | 0.786 | 11 |
| certificate grew by 0.05 | 0.858 | 10 | 0.802 | 1.6 |
| certificate grew by 0.2 | 0.855 | 2.8 | 0.804 | 0 |

Never against every month: +0.016 ± 0.021 and +0.017 ± 0.017.

**How far can the population move?** An old tariff is used for another population, against a new design.

| Population | Gain from a new design |
|---|---|
| 10%, 20%, 30%, 50% have a car | +0.01 ± 0.03, +0.04 ± 0.06, +0.02 ± 0.05, 0.00 ± 0.06 |
| batteries times 0.5 | −0.01 ± 0.06 |
| batteries times 1.5 | **+0.30 ± 0.07** |
| batteries times 2 | **+0.57 ± 0.14** |
| batteries times 3 | +0.15 ± 0.29 |

| Expectation, written before the run | Result | |
|---|---|---|
| 1. Never designing again costs at least 5% of the profit | it costs nothing that we can measure | **not met** |
| 3. The further the population moves, the larger the gain | no steady growth. Clear gains only for batteries times 1.5 and 2 | **not met** |
| 2. The certificate rule keeps at least 95% of the profit with at most a third of the designs | profit: always at least 98%. Designs: in both scenarios only with the threshold 0.2 | **partly met** |

### Experiment 3: RL for the ISO

**PPO made the tariff worse.** It started from our tariff for one typical population (the "fixed tariff"). After 4,096 training episodes the ISO earns less with the learned tariff than with the fixed one, for all five training seeds.

| Tariff | ISO earns more, groups of 60 | Prosumers save | ISO earns more, groups of 1,000 | Prosumers save |
|---|---|---|---|---|
| fixed tariff | 0.857 | 0.265 | 0.880 | 0.227 |
| learned by PPO | 0.685 | 0.061 | 0.609 | 0.048 |
| new design for each group | 0.875 | 0.269 | 0.843 | 0.227 |

"±" is here a 95% interval over the 5 training seeds.
- **Learned against fixed, ISO:** −0.172 ± 0.129 with 60 prosumers (single seeds −0.352 to −0.094), −0.271 ± 0.185 with 1,000 (−0.444 to −0.108). PPO was better in 29 of 100 groups of 60, and in 3 of 25 groups of 1,000.
- **New design against fixed, ISO:** +0.018 ± 0.123 with 60, −0.036 ± 0.061 with 1,000. So a new design for each group brought no measurable gain either. For groups of 1,000, learning the designed tariff perfectly would not have helped.
- **Unserved energy:** the learned tariff stays at or below 0.0016% in every group.

| Expectation, written before the run | Result | |
|---|---|---|
| 1. PPO improves the ISO's profit on new populations by less than 10% | no improvement, 20% less profit | **not met**, worse than expected |
| 2. It comes closer to a new design for each population than the fixed tariff does | 0.190 below the new design, the fixed tariff 0.018 below | **not met** |
| 3. Its advantage over the fixed tariff differs by less than 0.05 between groups of 1,000 and 60 | there is no advantage. The difference is −0.098 ± 0.145 | **not met** |

**What we saw in the saved policies**
- PPO explores by adding random noise to the 26 numbers of the tariff. This noise hardly shrank, from 0.30 to 0.28 on average.
- In the first 128 episodes the policy was still close to the fixed tariff, and the ISO earned only −0.29 to −0.01 with the noise. At the end of the training it earned 0.37 to 0.45 with the noise. So PPO did improve the noisy tariff. But without noise, the fixed tariff earns 0.86.
- All five policies raised the curvature of the penalty, from 0.20 to between 0.24 and 0.28.

This fits the idea that PPO learned a tariff that works well *with* noise. **It is not shown.** Less noise, or more episodes, has not been tried. In H8, less noise repaired the training of the prosumers, which is a different task.

**What it means:** stage 1 does not need RL, as the README says for this case. RL has to show its value in stage 2. Do not write that RL cannot help. We tested one algorithm with one setting.

### Error of the computed best responses

Compared with a bound that knows the whole future: 0.042 per day on the base tariff and 0.129 on the new tariff, mean of 12 prosumers. The tariff saves them 1.88 per day before the fee.

### Older evidence that may be used, with its limits

| Finding | Source | Limit |
|---|---|---|
| Without the quadratic penalty, the tariff reaches 13% of the planner's benefit instead of 81% | `s1_price_game/README.md` | proof of concept, 20 prosumers, a different base tariff. **S2 has no run without the penalty** |
| Prosumers that learn with tabular Q-learning pay more than on the old tariff in 99% of the cases, even after 100 simulated years | `s1_price_game/README.md` | proof of concept |
| PPO prosumers reach 91% of a planner that does not know the future, if PPO explores with little noise | `h8_learning_prosumers/README.md` | an older tariff, one market, six prosumers |

## 6. What we may claim, and what not

**Supported**
- A tariff with a quadratic penalty and a fee, designed without RL, brings about three quarters of what a planner with full control brings. This holds for 1,000 and for 10,000 prosumers.
- The ISO does not need to know the batteries.
- Prices equal to marginal cost bring nothing, even with the penalty.
- In the tested scenarios, one tariff lasts a year of many changes. A new design pays when batteries become 1.5 to 2 times as large.

**Not supported**
- That the ISO has to recompute often, or that the certificate rule saves money. With cars, panels and moves there was nothing to gain.
- That RL is better than the designed tariff. In experiment 3 it was worse. Also not supported: that RL cannot be better, because only one setting of PPO was tested.
- That prices have to differ from day to day. The same average price on every day did as well (−0.010 ± 0.019 for the ISO).
- That nobody ever pays more. **In one of five markets, 4.7% of the prosumers paid more than on the base tariff** (by more than 0.02 per day), and 3.3% in one of three markets of 10,000. Theorem 1 speaks about expected cost. In the code, prosumers choose the tariff from one set of simulated years and are judged on others. We have not checked whether this explains all of it. Write "in expectation" wherever protection is mentioned.
- That the certificate is tight.

**Unserved energy above the limit of 0.0020%**
- Price = marginal cost: 0.0022% in one market.
- ISO knows the batteries: 0.00204% in one market.
- Moved populations: old tariff with 50% cars 0.0023% in one market, and batteries times 0.5 up to 0.0021%, also with a new design.
- The base tariff itself: up to 0.0022% in two of the five markets, and up to 0.0025% in the moved populations. The limit was set on other simulated years.
- Our tariff stays below the limit in all markets of experiment 1. So does the version in which 80% take part (at most 0.00199%).
- Marginal cost prices for everybody: 3.0% to 4.7%, in all five markets.
- Experiment 3: a new design for each group is above it in 4 of 100 groups of 60 (up to 0.0030%) and just above it in 1 of 25 groups of 1,000. The fixed tariff is just above it in 1 of 100 groups of 60.

## 7. From the template to our content

| Section | Content | Source |
|---|---|---|
| Abstract | write it last | |
| Introduction | order of the Energy-Net paper: aim, why now, example with the control cycle, why it is hard, why RL, contributions. The plan has a first sentence | plan, end of Section 7 |
| Example | one prosumer and one shortage, used again in the problem statement. The plan's example has old prices and a different old bill, so compute it again with formula (1) | plan Section 1, THEORY.md Section 1 |
| Contributions | tariff under which no rational prosumer expects to lose, certificate, rule for recomputing. "No single theorem here is deep", so claim the combination | THEORY.md, end of Section 8 |
| Related work | Oracles & Followers, He, Liu and Chen (2025), Labbé et al. (1998), Ellman and Xiao. Say how we differ | plan Section 3, THEORY.md Section 8 |
| Background | Stackelberg games, POMDPs, partially observable stochastic games | FORMULATION.md Section 1 |
| Problem statement | the game, the bills, both goals, the limit on unserved energy. **No method here** | FORMULATION.md Section 1, ASSUMPTIONS.md |
| Method | how the tariff is designed, stage 1 (one decision per episode), stage 2 (prices in every half hour) | FORMULATION.md Sections 3 and 4 |
| Formal analysis | protection (Th. 1), reliability (Lemma 2), a valid policy exists (Th. 2), certificate (Th. 3), adjusted price (Th. 4), when to recompute (Th. 5), POMDP (Prop. 1). Proofs in the appendix | THEORY.md |
| Preliminary results | experiments 1 and 2, with the expectations that were not met | Section 5 above |
| Research plan | the open questions below | |
| Limitations | rational prosumers, one point of the grid, synthetic data, no coalitions, certificate only in a simulator | ASSUMPTIONS.md |

**Missing in `references.bib`:** He, Liu and Chen (2025), Labbé, Marcotte and Savard (1998), Hesamzadeh et al. (2026). Open each source before you cite it.

**From the present proposal:** its topic, how far to trust meter readings, is no longer the aim. Theorem 1 there (adjusted price) lives on in the new Theorem 4. Its other theorems and the table with 10 markets of 20 prosumers belong to the old question. Ask Afek before you move any of it into the new text.

**Proposal for the research questions, not yet agreed with Afek**
1. Does RL find a better tariff than our design, for many populations at once? (stage 1. The first answer is no, with one setting of PPO)
2. Does it help if prices react to recent demand and forecasts? (stage 2)
3. Do protection and profit hold when prosumers learn, and with real consumption data (London)?
4. Which changes make a new design necessary? Experiment 2 points to batteries, not to cars.

## 8. Questions for Afek before the text is final

1. **Fee, decided on 1 January 2027:** the ISO takes the most profitable fee, and the share that takes part is only reported (README.md). The addition to experiment 1 in Section 5 shows the other choice: with 80% taking part, the ISO earns about 0.3 less, prosumers save 0.3 to 0.4 more, and the grid becomes cheaper. Without a fee, the ISO loses 0.43 and prosumers save 1.36.
2. **What is the role of RL,** now that PPO did not beat the designed tariff in stage 1?
3. **How prominent should the rule for recomputing be,** now that never recomputing was as good in both scenarios?
4. Are the four research questions right?
5. Does the title stay?

## 9. Where to begin

These parts do not depend on the PPO results: problem statement, formal analysis with proofs, related work, background, and the results of experiments 1 and 2. Then write the introduction. Leave the abstract and the final contributions for the end. Show Afek the problem statement and an outline before you write the rest.
