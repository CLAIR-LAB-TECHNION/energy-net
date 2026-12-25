# D3: Learning prosumer models from usage vectors. Identification and robustness

This note continues `research/d2_price_of_uniformity/THEORY.md` and uses its notation and its P1–P5.

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## Setup

**Prosumer.** Prosumer $i$ has a net load $D_i \in \mathbb{R}^T$ (load − PV, kWh per interval) and a battery schedule $X_i \in \mathcal{X}_i$. We write $X_{i,t} = X_{i,t}^+ - X_{i,t}^-$ (charging minus discharging) and $s_t$ for the state of charge.
- $\mathcal{X}_i$ is a polytope: power limits, SoC limits, efficiencies $\eta_c, \eta_d$, and the terminal condition $s_T \ge s_0$.
- Wear costs $\omega$ per kWh moved.
- The grid exchange (usage vector) is $Q_i = D_i + X_i$, and the set of reachable usage vectors is $\mathcal{Q}_i = D_i + \mathcal{X}_i$.
- $f_i(y)$ is the wear cost of the schedule that produces $y$, or $+\infty$ if $y \notin \mathcal{Q}_i$. It is convex.

**ISO observations and tariff.**
- The ISO observes, per day, only the usage vector $Q_i$, the tariff it posted, and public weather.
- It posts the personal-reference tariff (D2-P5):

  $$\text{bill}_i(y) = \hat\lambda^\top y + \frac{c}{2}\lVert y - \hat Q_i \rVert^2.$$

  Expanded, this is the personal linear price $\hat\lambda - c\,\hat Q_i$, the uniform curvature $c$, and the fixed charge $\frac{c}{2}\lVert \hat Q_i \rVert^2$.

**Planner and errors.**
- $(\lambda^\star, Q^\star)$ is the planner's solution. $\lambda^\star$ is the expected marginal cost, and it supports $Q^\star$ (D2-P1):

  $$Q_i^\star \in \arg\min_y \; f_i(y) + \lambda^{\star\top} y.$$

- The ISO's errors are the **reference error** $E_i = \hat Q_i - Q_i^\star$ (from its learned model) and the **price error** $\Delta\lambda = \hat\lambda - \lambda^\star$ (common to all prosumers).

## D3.1 Identification of the net load under a flat tariff

**Claim.** Let the tariff be flat and symmetric: buy and sell prices both equal a constant $p \ge 0$. Let $\omega > 0$ and $\eta_c \eta_d \le 1$. Then every best response has $X_i = 0$, so $Q_i = D_i$.

**Proof.**
- The terminal condition gives $\eta_c \sum_t X_t^+ \ge \frac{1}{\eta_d}\sum_t X_t^-$, hence $\sum_t X_t^+ \ge \sum_t X_t^-$.
- The energy cost of the battery is $p \sum_t (X_t^+ - X_t^-) \ge 0$, and wear is $\omega \sum_t (X_t^+ + X_t^-) > 0$ unless $X^+ = X^- = 0$. ∎

**Use.** A few flat-tariff days reveal each prosumer's net-load process exactly. `estimation.fit_net_load` regresses it on public clearness (ridge, with slopes shrunk towards the population's).

**Caveat.** Batteries running a fixed self-consumption mode are not idle under a flat tariff. That is a behavioural model, not a price response, and it needs its own class in the catalog (open).

## D3.2 Identification of the battery from responses to dynamic tariffs

**Claim (identification up to binding constraints).** Fix a dynamic tariff and the true $D_i$. The best response $X_i(\theta)$ of a battery $\theta = (\bar s, \bar p, \eta)$ (capacity $\bar s$ in kWh, power $\bar p$ in kWh per interval, efficiency) is the solution of an LP.
- **Capacity $\bar s$** is identified when the SoC bound binds somewhere in the observed schedule.
- **Power $\bar p$** is identified when the rate bound binds.
- **Efficiency** $\eta_c \eta_d$ is identified from the energy balance

  $$\sum_t \left(\eta_c\, X_t^+ - \frac{X_t^-}{\eta_d}\right) = s_T - s_0$$

  whenever the battery cycles.
- **Not identified:** parameters whose constraints never bind on the observed days. Any value beyond the observed slack fits.

So identification is an *experimental-design* property of the tariffs the ISO has posted. For example, a TOU spread larger than the round-trip cost makes a battery cycle fully and reveals $\bar s$, or $\bar p$ when the window is short.

**Estimator.** `fit_batteries` uses inverse optimization: it simulates the best response for candidate $\theta$ and minimizes the squared distance to the observed usage vectors. The search is over a catalog, or over a size × efficiency grid refined by coordinate descent.

**Evidence** (`results/learning_*`):
- With catalog products, identification is exact (size accuracy 1.0).
- With continuous sizes and efficiencies spread ±5%:
  - owner detection is 100%;
  - size MAE is 0.08 kWh;
  - efficiency MAE is 0.013;
  - fleet capacity error is 0.3%, vs. 3.3% for the aggregate virtual-battery fit.
- With only 3 flat + 3 TOU days and noisy prosumers (*hard*): size MAE 0.12 kWh, efficiency MAE 0.016.

## D3.3 Robustness of the personal reference to ISO errors

**Symbols used in this section.** A day has $T = 48$ half-hour intervals. A subscript $i$ means "belongs to prosumer $i$". Every vector has one entry per interval.

| Symbol | Meaning | Units |
|---|---|---|
| $y$ | a usage vector: net grid exchange in each interval (positive = import, negative = export) | kWh per interval |
| $D_i$ | net load of prosumer $i$ (load − PV) | kWh per interval |
| $X_i = Q_i - D_i$, $\mathcal{X}_i$ | prosumer $i$'s battery schedule and the set of feasible ones | kWh per interval |
| $f_i(y)$ | prosumer $i$'s own cost of producing $y$ (battery wear); $+\infty$ if $y$ is physically impossible for it | price |
| $\lambda^\star$ | the true expected marginal cost of electricity in each interval, computed by the planner | price per kWh |
| $Q_i^\star$ | the usage vector the planner wants from prosumer $i$ (the system optimum) | kWh per interval |
| $\hat\lambda$ | the uniform price the ISO posts: its estimate of $\lambda^\star$ | price per kWh |
| $\hat Q_i$ | the reference schedule the ISO posts for prosumer $i$: its estimate of $Q_i^\star$ | kWh per interval |
| $c$ | curvature: how strongly a deviation from the reference is charged ($c > 0$) | price per kWh² |
| $Q_i$ | what prosumer $i$ actually does after seeing the posted tariff | kWh per interval |
| $E_i = \hat Q_i - Q_i^\star$ | reference error: the ISO's model mistake for prosumer $i$ | kWh per interval |
| $\Delta\lambda = \hat\lambda - \lambda^\star$ | price error, the same for every prosumer | price per kWh |
| $\lVert x \rVert = \sqrt{\sum_t x_t^2}$ | size of a vector over the whole day | units of $x$ |

**Proposition.** Prosumer $i$ faces the posted bill $\hat\lambda^\top y + \frac{c}{2}\lVert y - \hat Q_i \rVert^2$ and chooses $Q_i$ to minimize its bill plus its own cost $f_i(y)$. For every $c > 0$ this choice is unique, and

$$\lVert Q_i - Q_i^\star \rVert \;\le\; \lVert E_i \rVert + \frac{\lVert \Delta\lambda \rVert}{c}.$$

In words: the prosumer ends up no farther from its optimal schedule than the error in its reference plus the price error divided by the curvature. The units match: $\lVert \Delta\lambda \rVert / c$ is (price per kWh) ÷ (price per kWh²) = kWh.

**Proof in three steps.**

1. **What the prosumer solves.** It minimizes $\hat\lambda^\top y + \frac{c}{2}\lVert y - \hat Q_i \rVert^2 + f_i(y)$. Completing the square, this is the same as minimizing

   $$f_i(y) + \frac{c}{2}\lVert y - v \rVert^2, \qquad \text{with target point } v = \hat Q_i - \frac{\hat\lambda}{c},$$

   up to a constant that does not depend on $y$. So the prosumer picks the best compromise between staying close to the target point $v$ and keeping its own cost low. Call this choice $P_i(v)$ (its technical name is the *proximal map* of $f_i / c$). It is unique because the objective is strictly convex. In the storage-only case without wear, $P_i(v)$ is simply the feasible usage vector closest to $v$.

2. **A perfect tariff gives the optimum.** If the ISO knew everything ($\hat\lambda = \lambda^\star$ and $\hat Q_i = Q_i^\star$), the target point would be $v^\star = Q_i^\star - \lambda^\star / c$, and the prosumer would choose exactly $Q_i^\star$, i.e. $P_i(v^\star) = Q_i^\star$.
   - $Q_i^\star$ already minimizes $f_i(y) + \lambda^{\star\top} y$, because the planner's price supports its own schedule (D2-P1).
   - The deviation charge is zero at $Q_i^\star$ and positive everywhere else, so adding it only makes $Q_i^\star$ more attractive.

3. **$P_i$ never moves points apart.** For any two target points, $\lVert P_i(v) - P_i(v') \rVert \le \lVert v - v' \rVert$.
   - This is a standard property of proximal maps of convex functions (Parikh & Boyd, *Proximal Algorithms*, 2014).
   - In the no-wear case it is the familiar fact that projecting two points onto a convex set does not increase their distance.

   Apply it to $v$ and $v^\star$, using $v - v^\star = (\hat Q_i - Q_i^\star) - (\hat\lambda - \lambda^\star)/c = E_i - \Delta\lambda / c$:

   $$\lVert Q_i - Q_i^\star \rVert = \lVert P_i(v) - P_i(v^\star) \rVert \le \lVert v - v^\star \rVert = \left\lVert E_i - \frac{\Delta\lambda}{c} \right\rVert \le \lVert E_i \rVert + \frac{\lVert \Delta\lambda \rVert}{c}. \qquad \blacksquare$$

**What it means.**
- **Large $c$.** The prosumer follows its reference closely. The model error $E_i$ passes through one-for-one but is never amplified, and the price error is divided by $c$.
- **Small $c$.** The price error is amplified by $1/c$, so a small mistake in $\hat\lambda$ can move the prosumer far. That is the herding of D2-P2.
- Balancing the two gives the interior best curvature of D3.5.

**D3.4 Numerical check.**
- **Setup.** `tradeoff.py` takes the planner's $\lambda^\star$ and $Q_i^\star$, adds errors of controlled size, and solves every prosumer's problem *exactly*. With the quadratic charge that problem is a convex quadratic program, solved with the Clarabel solver.
  - Errors: $E_i$ is Gaussian with standard deviation $\sigma_{\text{ref}}$ kWh per interval; $\Delta\lambda$ is Gaussian with standard deviation $\sigma_{\text{price}}$ per kWh.
  - Grid: 2 seeds × 3 days, 40 prosumers, 96 combinations of $\sigma_{\text{ref}}$, $\sigma_{\text{price}}$ and $c$.
- **Result.** In the 88 cells with injected errors, the bound holds for 100% of battery owners. The median ratio of actual error to bound is 0.45–0.65 per error regime, so the bound is informative rather than loose by orders of magnitude. In the 8 error-free cells the bound is 0, and the largest response error is $1.4 \times 10^{-4}$ kWh, which is the solver's precision.
- **Note on the larger D2/D3 tables.** `compare_designs_full.md` and `learning_*_full.md` were computed with an earlier solver. It replaced the quadratic charge by 16 linear segments per interval, so that it could use an LP solver. A response computed that way is exact only for a price perturbed by up to $c\,w/2$ per interval, where $w$ is the segment width. That adds up to $w\sqrt{T}/2$ to the bound. The exact solver is now the default (`LPBestResponse(quadratic="exact")`), and those scripts pin `quadratic="pwl"` to reproduce the reported numbers. In the fleet-size runs (D3.6) the two solvers differ by at most 0.007 in value capture.

## D3.5 Why there is an interior optimum: filtering by the normal cone

Here $\mathcal{Q}_i$ is the set of usage vectors prosumer $i$ can physically produce. Ignore wear, so that $f_i$ is 0 on $\mathcal{Q}_i$ and $+\infty$ outside it. Then the prosumer's choice $P_i$ from D3.3 is $\Pi_{\mathcal{Q}_i}$, the Euclidean projection onto $\mathcal{Q}_i$ (the nearest feasible usage vector), *whatever $c$ is*. Writing the target point $v = \hat Q_i - \hat\lambda / c$ in terms of the errors,

$$Q_i = \Pi_{\mathcal{Q}_i}\!\left(Q_i^\star + E_i - \frac{\lambda^\star + \Delta\lambda}{c}\right).$$

**Claim (exact filtering).**
- The *normal cone* $\mathcal N_{\mathcal{Q}_i}(Q_i^\star)$ is the set of directions $g$ that point out of $\mathcal{Q}_i$ at $Q_i^\star$: $g^\top (y - Q_i^\star) \le 0$ for every feasible $y$. A point projects onto $Q_i^\star$ exactly when it equals $Q_i^\star$ plus a vector in this cone.
- Support (D2-P1) means $-\lambda^\star \in \mathcal N_{\mathcal{Q}_i}(Q_i^\star)$. Normal cones are closed under positive scaling.
- So $Q_i = Q_i^\star$ exactly iff

  $$-\lambda^\star + c\,E_i - \Delta\lambda \in \mathcal N_{\mathcal{Q}_i}(Q_i^\star).$$

- If $-\lambda^\star$ lies in the cone with margin $\mu_i$ (a ball of radius $\mu_i$ around it stays inside), then any errors with $c\lVert E_i \rVert + \lVert \Delta\lambda \rVert \le \mu_i$ are filtered out completely.

**Reading.**
- **Small $c$** filters reference errors (the ISO's model need not be accurate). It relies entirely on the margin $\mu_i$ to absorb price errors.
- **Large $c$** puts the target point at about $Q_i^\star + E_i$, so the prosumer copies the reference error. At the same time the price error is divided by $c$.

**The degenerate case is the typical one.** At the planner's optimum, $\lambda^\star$ is flat on price plateaus. Many slots tie, which is exactly D2-P2's knife edge, so $-\lambda^\star$ sits on the boundary of the normal cone and $\mu_i \approx 0$. Then no $c$ filters price errors, and D3.3's bound governs. The best $c$ balances $\lVert E_i \rVert$ against $\lVert \Delta\lambda \rVert / c$:
- it is *increasing* in the price error;
- it is *decreasing* in the reference error.

**Check** (`tradeoff.py`, value capture, best $c$ per cell):

| $\sigma_{\text{ref}}$ (rows) / $\sigma_{\text{price}}$ (columns) | 0 | 0.01 | 0.03 |
|---|---|---|---|
| 0 | any (all give 1.000) | 3 | 3 |
| 0.05 | 0.003 | 0.3 | 1 |
| 0.1 | 0.001 | 0.3 | 1 |
| 0.2 | 0.001 | 0.1 | 0.3 |

- With exact references (first row) a larger $c$ is never worse, since the bound is just $\lVert \Delta\lambda \rVert / c$. The best $c$ is the largest tested, 3.
- On the wrong side the loss is severe. At $\sigma_{\text{price}} = 0.03$, $c = 0.003$ gives value capture −12 (herding into blackouts), while $c = 1$ gives 0.95–0.99.
- These numbers use the exact QP solver (D3.4). The earlier 16-segment approximation made large $c$ look slightly worse even without errors (0.998 at $c = 0.01$ vs. 0.987 at $c = 3$), which moved the first row's best $c$ down to 0.01–1.

## D3.6 Common-mode vs. idiosyncratic errors in aggregate (why individual models matter more as N grows)

The grid sees $\sum_i Q_i$. The response maps are monotone: for any two prices $\lambda^1, \lambda^2$,

$$\big\langle Q_i(\lambda^1) - Q_i(\lambda^2),\; \lambda^1 - \lambda^2 \big\rangle \le 0.$$

So a *common* price error moves every prosumer in a co-monotone direction, and the aggregate deviation caused by $\Delta\lambda$ can grow linearly in $N$ (herding).

**Proposition (fluctuations).** Let the $E_i$ be independent Gaussian with covariance $\sigma^2 I$, and $\Delta\lambda$ fixed. Each $Q_i$ is a 1-Lipschitz function of $E_i$ (D3.3). By the Gaussian Poincaré inequality, for every interval $t$,

$$\operatorname{Var}\Big(\sum_i Q_{i,t}\Big) \le N \sigma^2,$$

so the random part of the aggregate deviation is $O\big(\sigma \sqrt{NT}\big)$ in norm.

Bias terms $\mathbb{E}[Q_i] - Q_i^{(0)}$, where $Q_i^{(0)}$ is the response with $E_i = 0$, vanish where $\Pi_{\mathcal{Q}_i}$ is locally affine, and are $O(\sigma)$ per prosumer near kinks.

**Consequence.**
- Price errors (and, for uniform designs, herding) scale like $N$.
- Zero-mean idiosyncratic reference errors average out like $\sqrt{N}$.
- An ISO with per-prosumer models can afford a large curvature, which suppresses the $N$-scaled term, while paying only $\sqrt{N}$ for its model errors.
- An aggregate-only ISO has no personal references, so it can only use uniform curvature (D2-P5(b): not implementable under heterogeneity) or rely on $\lambda$, and pays the $N$-scaled term.

**Status.** The variance part is rigorous. In the $N$ sweep (`tradeoff.py --scaling`) the relative aggregate error falls roughly like $1/\sqrt{N}$. Value capture at large $c$ improves only modestly (0.938 → 0.957 at $c = 1$, $N = 10 \to 160$), so per-battery effects (wasted capacity, wear) also matter.

## D3.7 Value of disaggregated information: summary of evidence

All value-capture figures below are vs. the perfect-information planner. Sources are `results/learning_<variant>_full.md` and `../d2_price_of_uniformity/results/compare_designs_full.md`.

- **Uniform linear prices from a correct model fail at high adoption:**
  - D2, share 0.3: uniform marginal cost −0.61, TOU −9.8;
  - with price noise $\sigma = 0.02$: −12.5.
- **Aggregate-information ISO:** at best a uniform quadratic tariff or a population-average reference. Value capture 0.92–0.96 across 5 variants × 3 shares, with $c$ tuned in hindsight.
- **Individual-information ISO:** the personal reference from learned models, 0.98–0.99. Residual loss is 4–6× smaller, with zero EUE at 50% share, where the aggregate uniform price sheds 32–46 kWh/day.
- **Fleet size** (`tradeoff_scaling.md`): at fixed share and $\sigma_{\text{ref}} = 0.2$, the relative aggregate deviation at $c = 1$ falls 0.44 → 0.19 → 0.13 for $N = 10 \to 40 \to 160$, consistent with D3.6's $\sqrt{N}$ averaging.
- **Forecasting the response to a *new* tariff:**
  - bottom-up structural simulation is accurate (MAE ≈ 2);
  - a top-down black-box model trained on the history is not (MAE 13–23);
  - an aggregate structural model is also accurate. So the forecasting advantage is *structure*, not disaggregation.

## Novelty status (checked 2026-12-16)

**How checked.** A web search with 3-vote checks of each claim, run on Sonnet. Full texts were read for Esteban-Pérez et al. and Chen et al. Tan et al. 2023 was read only through an abstract aggregator.

| Claim | Verdict | Closest work and the difference |
|---|---|---|
| D3.1: the inflexible net load is identified from metered exchange plus tariff plus weather | **Known in substance**, high confidence | Esteban-Pérez, Bunn & Ghiassi-Farrokhfal ([arXiv 2410.02774](https://arxiv.org/abs/2410.02774), *Energy Econ.*) infer baseload, shiftable and sheddable demand from net load by inverse optimization. Lyu et al. ([arXiv 2510.21136](https://arxiv.org/abs/2510.21136), 2025) split net load into storage-like, PV, TCL and periodic parts using price and weather. Chen, Moghimi Haji & Ardakanian ([arXiv 2105.08122](https://arxiv.org/abs/2105.08122)) disaggregate behind-the-meter PV. Not found in these: identification from a flat-tariff period, or identifiability conditions. |
| D3.2: battery parameters from responses to dynamic tariffs | **Partially new**, medium confidence (votes 3–0 and 2–1) | Tan, Yan, Xia & Wang (*IEEE TSG* 14(5), 2023) fit a surrogate whose price response matches load. Lyu et al. fit a fleet of virtual batteries to LMP variation. Jiang, Ding, Qin & Zhou (*Appl. Sci.* 16(13):6739, 2026) estimate behind-the-meter storage power under a fixed TOU tariff, taking the battery parameters as known. Not found: identifiability of *physical per-prosumer* parameters from *designed* tariffs. |
| D3.3, D3.5: robustness of the personal reference to ISO model errors; interior optimal $c$ via normal-cone filtering | **New within the searched scope**, medium–low confidence (votes 2–1, 3–0) | Esteban-Pérez et al. leave embedding the inferred components into pricing to future work. The demand-response mechanism of [arXiv 1611.07098](https://arxiv.org/abs/1611.07098) takes baselines as given. |
| D3.6: common-mode vs. idiosyncratic errors; disaggregated models matter more as $N$ grows | **New within the searched scope**, low confidence | Nothing found. The search did not target the forecasting literature on aggregate vs. disaggregate errors, so check it before claiming. |

**What a paper could claim.** The identification parts are applications of known inverse optimization, apart from designed tariffs for battery identification. The pricing parts are new: the robustness of personal references, the interior $c$, and the $N$-scaling.


**Full-text check (2026-12-16).**
- **Lyu et al.** ([arXiv 2510.21136](https://arxiv.org/abs/2510.21136)), read to the end.
  - The storage-like part is a fleet of *virtual* batteries (power, upper and lower energy bounds; their eq. 21), with the count $N$ (their notation) as a hyperparameter.
  - Prices are exogenous ISO-NE LMPs. There are no theorems or identifiability conditions and no flat-tariff argument.
  - They model one user's meter, but test on a single aggregate.
  - **D3.1, D3.2: none.**
- **Khezeli & Bitar**, *Risk-Sensitive Learning and Pricing for Demand Response* ([arXiv 1611.07098](https://arxiv.org/abs/1611.07098)), read through Sec. IV verbatim and the rest in summary.
  - Baselines are "predetermined", and "make endogenous the calculation of customer baselines is left as a direction for future research" (footnote 2).
  - Demand is linear and aggregate. **None.**
- **Jiang, Ding, Qin & Zhou** (*Appl. Sci.* 2026), read through Sec. 2.5 verbatim and the rest in summary.
  - Capacity, power and efficiency are *inputs*. A fixed TOU tariff enters only through a regularizer, and dynamic pricing is excluded.
  - **None.**
- **Still unread (paywalled): Tan, Yan, Xia & Wang**, *IEEE TSG* 14(5):4129–4132, 2023.
  - Lyu et al. cite it only as a "grid fitting method" for initialization.
  - It is the closest possible threat to D3.2, so read it before claiming D3.2.
- **Verdicts:**
  - D3.1 and D3.2: partially new; D3.2 is pending Tan et al.
  - D3.3, D3.5 and D3.6: new as far as read.


## Open problems (thesis scope)

1. **Exploration:** choose history tariffs to identify batteries fast at low cost (D3.2 as optimal experimental design / a bandit).
2. **Strategic prosumers:** a prosumer may distort its flat-day usage to inflate its reference (ratchet effect). Do references computed from *population* models limit the incentive?
3. **Learned (RL) prosumers:** D3.3 needs only convexity of the prosumer's problem; a learned policy is approximately rational. Test: `research/rl_prosumers`.
4. **Choosing $c$ online** under unknown error regimes, with reliability, budget and fairness constraints: a risk-constrained POMDP. Test: `research/rl_iso` (MPAC with vector constraints).
