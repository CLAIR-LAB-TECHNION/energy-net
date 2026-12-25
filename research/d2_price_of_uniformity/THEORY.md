# D2: Price of uniformity. Support vs. implementation of storage coordination

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## Model
- **Intervals and demand.** Intervals $t = 1, \dots, T$. Inflexible demand (base load) $b_t$ (kWh per interval). Aggregate load is $q_t = b_t + \sum_i Q_{i,t}$.
- **Generation.** Convex, increasing generation cost $C_t(q)$: a merit order, or quadratic in the stylized case. Capacity $\kappa_t$ (the common map writes $K_{s,t}$, but $K$ counts tariff groups in this note). Unserved energy $(q - \kappa_t)^+$ is valued at VoLL.
- **Prosumers.** Prosumer $i$ has net load $D_i \in \mathbb{R}^T$ (load − PV) and a battery feasible set $\mathcal{X}_i$, a polytope given by:
  - rates;
  - capacity;
  - efficiency;
  - a terminal level.

  Its net exchange is $Q_i = D_i + X_i$ (kWh per interval) with a flexible (battery) schedule $X_i \in \mathcal{X}_i$. Capital letters are matrices with one row per prosumer and one column per interval: $D_i$, $X_i$ and $Q_i$ are row $i$ of $D$, $X$ and $Q$. Lowercase letters are vectors or scalars, and $y, x \in \mathbb{R}^T$ are a generic net exchange and a generic battery schedule of one prosumer.
- **Welfare.** Load is inelastic, so welfare is minus the system cost:

  $$W(X) = -\left[\sum_t C_t\Big(b_t + \sum_i Q_{i,t}\Big) + \text{VoLL} \sum_t \text{shed}_t + \text{wear}(X)\right].$$

  Payments are transfers.
- **Tariff.** The tariff of prosumer $i$ is a price vector $P_i \in \mathbb{R}^T$ (row $i$ of the price matrix $P$) plus a curvature $c_i \ge 0$:

  $$\text{bill}_i(y) = P_i^\top y + \frac{c_i}{2}\lVert y \rVert^2.$$

  Uniform means $P_i = p$ and $c_i = c$ for all $i$. Energy-Net's original "quadratic pricing" is uniform with $c > 0$.
- **Best response.**

  $$\text{BR}_i(P_i, c_i) = \arg\min_{x \in \mathcal{X}_i} \; \text{bill}_i(D_i + x) + \text{wear}_i(x),$$

  together with a selection (tie-breaking) rule.

## Definitions
- A tariff profile **supports** $X^\star$ if $X_i^\star \in \text{BR}_i$ for every $i$.
- It **uniquely implements** $X^\star$ if $\text{BR}_i = \lbrace X_i^\star \rbrace$ for every $i$.
- It **$\delta$-robustly implements** $X^\star$ if unique implementation survives every price perturbation with $\lVert \Delta P_i \rVert_\infty < \delta$.

## Results

**P1 (Support: first welfare theorem).**
- *Claim.* If $\lambda_t \in \partial C_t(q_t^\star)$ for every $t$, the uniform linear price $p = \lambda$ supports every planner optimum $X^\star$.
- *Proof.* KKT decomposition: the planner's Lagrangian separates across prosumers.
- *Code check.* `test_uniform_marginal_cost_price_supports_the_optimum`.

**P2 (Uniform linear prices make identical prosumers herd).**
- *Claim.*
  - Under any uniform linear price, identical prosumers ($\mathcal{X}_i = \mathcal{B}_j$, $D_i = D_j$) have identical best-response sets.
  - If the best response is unique, it is a **vertex** of $\mathcal{X}_i$, because a unique minimizer of a linear function over a polytope is a vertex.
  - Battery vertices are bang-bang: every interval is at full rate, at zero, or at a capacity bound.
- *Consequence.* Any uniform linear tariff that *uniquely* implements a profile gives identical prosumers the same vertex schedule. The aggregate is $N \times$ (one bang-bang schedule).
- *Why this matters.* The optimum spreads charge across a plateau (valley filling). It is supported only through exact indifference across that plateau: the price is flat at $\lambda$ there. So it is **not $\delta$-robustly implementable for any $\delta > 0$**. An arbitrarily small price error, or identical tie-breaking, turns it into a herd.

**P3 (Price of uniformity: stylized closed form).**
- *Setting.*
  - $N$ identical lossless batteries with rate $r$ and energy $E = m r$ (so each needs $m$ intervals of full-rate charging).
  - A flat valley of length $L \ge m$ with base load $b$.
  - Quadratic cost $C(q) = \frac{a}{2} q^2$.
- *Optimum.* Spread the charge evenly: the total charging rate in each valley interval, $\chi_t = \sum_i X_{i,t}$ (kWh per interval), is $\chi_t^\star = NE/L$.
- *Excess cost.*
  - Robust uniform linear pricing:

    $$\Delta_1 = \frac{a}{2}\, N^2 r^2 m \left(1 - \frac{m}{L}\right).$$

  - $K$ equal groups ($K$ is the number of tariff groups), each with its own linear tariff and $Km \le L$:

    $$\Delta_K = \frac{a}{2}\, N^2 r^2 m \left(\frac{1}{K} - \frac{m}{L}\right).$$

  - When $K \ge L/m$, the excess is 0.
- *Proof sketch.* Group $k$'s members share one vertex: $m$ intervals at rate $Nr/K$. By convexity (Jensen), the best placement has groups that do not overlap. Then

  $$\sum_t \chi_t^2 = Km \left(\frac{Nr}{K}\right)^2 = \frac{m N^2 r^2}{K}, \qquad \text{compared with} \qquad L \left(\frac{NE}{L}\right)^2 = \frac{m^2 N^2 r^2}{L}$$

  at the optimum. The base-load cross terms are equal, so the difference times $\frac{a}{2}$ is $\Delta_K$.
- *Reading.*
  - The loss grows like $N^2$ (adoption squared).
  - It decays like $1/K$ in the tariff granularity.
  - The same holds on the discharge side, at the evening peak.
- *Code check.* `stylized.py`, table 1.

**P4 (Reliability price of uniformity).**
- *Setting.* Valley capacity $\kappa$, with headroom $h = \kappa - b < Nr$, but enough total headroom: $Lh \ge NE$.
- *Claim.*
  - Every robust uniform linear tariff that makes batteries charge sheds at least $m\,(Nr - h) > 0$ in the valley.
  - The only alternative is to forgo the batteries' evening peak shaving.
  - $K \ge \lceil Nr/h \rceil$ staggered groups (with $Km \le L$) give zero valley shedding while keeping the peak shaving.
- *Code check.* `stylized.py`, table 2.

**P5 (Minimal personalization: a personal reference).**
- *(a) Personal tariffs implement the optimum.* For any $c > 0$, the tariffs $P_i = \lambda - c\,Q_i^\star$ with $c_i = c$ uniquely implement $X^\star$. The objective is strictly convex in $x$, because $x \mapsto y$ is an injective affine map. The prosumer's KKT conditions at $X_i^\star$ coincide with the planner's KKT restricted to $i$.
  - Equivalent bill:

    $$\text{bill}_i(y) = \lambda^\top y + \frac{c}{2}\lVert y - Q_i^\star \rVert^2 - \frac{c}{2}\lVert Q_i^\star \rVert^2.$$

    That is a uniform marginal price plus a personal deviation charge around a **personal reference schedule** $Q_i^\star$. The last term is a constant; a fixed charge of $\frac{c}{2}\lVert Q_i^\star \rVert^2$ cancels it and makes the tariff revenue-neutral (the form used in the proposal and in D3).
- *(b) A uniform curvature does not.* Suppose prosumers $i$ and $j$ operate their batteries strictly inside their limits in intervals $t$ and $t'$. If $Q_{i,t}^\star - Q_{i,t'}^\star \ne Q_{j,t}^\star - Q_{j,t'}^\star$, no uniform $(p, c)$ uniquely implements $X^\star$. Their first-order conditions would need

  $$c\,(Q_{i,t}^\star - Q_{i,t'}^\star) = p_{t'} - p_t = c\,(Q_{j,t}^\star - Q_{j,t'}^\star).$$

  - Heterogeneous net loads, such as PV vs. no PV, generically violate this.
- *(c) Robustness.* With curvature $c$ the best response is $\frac{1}{c}$-Lipschitz in prices, because the objective is $c$-strongly convex. Small price errors cause small deviations, not herd jumps.
- *(d) The information trade-off.* Computing $Q_i^\star$ requires a model of prosumer $i$: its net-load forecast and its battery. Errors in an ISO-learned $\hat Q_i$ are enforced more strongly as $c$ grows. As $c \to 0$, the prosumer's private knowledge of its own load dominates, but herding returns.
  - Hence $c$ trades the ISO's model accuracy against coordination robustness. This is the bridge to **D3**: learning $\hat Q_i$ from smart-meter usage vectors.
- *Code check.* `compare_designs.py` (designs U-Q vs. I-REF) and D3.

## What is new vs. known
- **Known.**
  - Rebound or "avalanche" peaks under TOU and dynamic prices.
  - Randomized pricing as a fix (Li, Yu & Rajagopal 2019; Kim & Poor 2011).
  - Iterative proximal protocols for EV valley filling (Gan, Topcu & Low 2013), which use multiple communication rounds rather than one posted tariff.
  - Uniform quadratic pricing (Energy-Net, AAAI-26).
- **New here.** Day-ahead *posted* tariffs with heterogeneous prosumers and finite capacity, together with:
  - the support-vs-implementation separation;
  - the $N^2/K$ price-of-uniformity scaling and its reliability counterpart;
  - the impossibility result for uniform curvature;
  - the personal-reference characterization and its information trade-off, which motivates learning prosumer models (D3).
- **Closest counterpoint (checked Dec 2026): endogenous price feedback.**
  - *Lion Hirth* (arXiv 2609.35111 on home batteries, 2610.34133 on EVs, 2611.01286 analytical) argues that rebound peaks are artifacts of exogenous prices. With wholesale price feedback, "charging is spread out across hours": the coincident peak goes from +83% to −6% for batteries, and from +260% to +5% for EVs.
  - His equilibrium is computed as one *aggregate* LP per month. That is exactly the planner's allocation, supported by a price that is flat across the charging window.
  - Our P1/P2 say this price *supports* but does not *implement* the allocation. On a flat plateau every individual best response is indifferent among the slots, and nothing in the aggregate model selects the spread-out schedule.
  - Our evidence (`compare_designs_full.md`, share 0.3):
    - the equilibrium price posted day-ahead gives value capture −0.61 with identical tie-breaking;
    - 0.84 with idiosyncratic random ties;
    - −12.5 with a price error of $\sigma = 0.02$;
    - damped best-response iteration (tâtonnement) does not converge to the equilibrium at high adoption.
  - So Hirth's conclusion holds only if prosumers select the right point among their ties. The proposal must make this the explicit hypothesis to test, with heterogeneous tie-breaking and learned (RL) prosumers (`research/rl_prosumers`), not assume it away.
  - Zhou et al. (arXiv 2605.06960) report that a uniform broadcast signal with day-to-day feedback comes close to two-way control. Their benchmarks are heuristic controls, not the social optimum.
- **Closest mechanism: tracking penalties in iterative EV coordination.**
  - Ma, Callaway & Hiskens (IEEE TCST 2013) have each EV best-respond to the population-*average* trajectory, giving a near valley-filling Nash equilibrium reached iteratively. Gan, Topcu & Low (2013) use a proximal term in iterative updates.
  - Our personal reference differs in four ways:
    1. it is *one-shot* (a posted tariff, no iterations);
    2. the reference is *personal* ($Q_i^\star$ from a model of prosumer $i$, not the population average; the population-average version is our `aggregate_uniform_ref` / `group_ref_1` design, value capture 0.93–0.94);
    3. it is revenue-neutral through the fixed charge;
    4. it comes with an identification and robustness theory (D3).
- **To verify against the literature before claiming novelty:**
  - Shapley-value or proportional cost-sharing mechanisms (Mohsenian-Rad et al. 2010) use aggregate-dependent, ex-post bills.
  - Contract-based (subscription) demand response.

- **Second audit (2026-12-16, targeted rerun).** A web search with 3-vote checks, run on Sonnet. Verdicts per result:
  - **P1 (support vs. implementation): partially new**, high confidence.
    - Lee, Henriquez-Auba, Poolla & Callaway, "Pricing and Energy Trading in Peer-to-Peer Zero Marginal-Cost Microgrids", *IEEE TSG* 13(1):702–714, 2022 ([arXiv 2103.13530](https://arxiv.org/abs/2103.13530)), already prove that "optimal pricing is insufficient to induce agents with batteries to take optimal actions": a flat price over consecutive periods ties battery dispatch (their Remark 5). **Must cite** as the source of the tie mechanism.
    - Crowley, Kazempour & Mitridati ([arXiv 2309.05363](https://arxiv.org/abs/2309.05363)) assume optimistic tie-breaking and say they cannot guarantee it.
    - Not found: herding of identical prosumers onto one bang-bang vertex under every uniquely implementing uniform tariff, or the $\delta$-robust notion. The words "support" and "implement" are our framing.
  - **P3 ($N^2/K$ closed form) and P4 (shedding $m(Nr-h)$, $\lceil Nr/h\rceil$ groups): new as far as found**, medium confidence. The nearest works are simulations: Panda, Li & Tindemans ([arXiv 2403.12215](https://arxiv.org/abs/2403.12215)), segmented EV network tariffs; Schimeczek et al., "Avoiding avalanches", *J. Energy Storage* 148 (2026) 120054, storage units that share price expectations, with a behavioural fix rather than a tariff.
  - **P5: partially new**, medium confidence. The negative half has a precedent: in EV charging games, inducing spread-out equilibria needs price discrimination ([arXiv 2210.15035](https://arxiv.org/abs/2210.15035), abstract only). The positive half was not found: the personal-reference quadratic tariff with a revenue-neutral fixed charge, implementing the optimum uniquely for every $c>0$.
  - **Hirth (arXiv 2610.34133)** is already covered above. D2 assumes tariffs posted day-ahead, so prices do not react to the batteries within the day; state this explicitly.
  - **Full-text check (2026-12-16).** Each paper below was read to the end.
    - **Turk, Schittekatte, Dueñas Martínez, Joskow & Schmalensee**, MIT CEEPR WP 2024-02 ([pdf](https://ceepr.mit.edu/wp-content/uploads/2024/01/MIT-CEEPR-WP-2024-02.pdf)). Simulations of 400 homes with EVs (no batteries or PV).
      - Under TOU and day-ahead LMP tariffs, all EVs charge at full power at the cheapest hour ("snapback"). The new peak exceeds the evening peak from about 15% adoption.
      - They *consider and reject* staggered TOU windows: "We do not pursue this idea here as it violates the non-discriminatory principle" (Sec. 3.2).
      - **P1: partial, qualitative evidence only. P3, P4, P5: none.** Cite it as motivation. It also flags the regulatory objection that P4's staggered groups and P5's personal references must answer.
    - **Grammatikos, Roduit, Sossan & Voirol** ([arXiv 2610.18383](https://arxiv.org/abs/2610.18383), Oct 2026).
      - Individualized prices for 5 PV+battery prosumers: a linear price plus a quadratic term plus a constant "fee for grid connection" (their Eqs. 22–23). These come from ADMM multipliers of a scenario-based OPF.
      - The quadratic is added "to avoid multiplicity of solutions", which is our motivation. But it is an ADMM penalty anchored at the central solution in constraint space, not $(c/2)\lVert y-Q_i^\star\rVert^2$.
      - The fee is not revenue-neutral. There is no theorem.
      - **P5(b): partial, in spirit. Must cite.** Same group as Grammatikos et al. 2025 in e2.
    - **Crowley, Kazempour & Mitridati** ([arXiv 2309.05363](https://arxiv.org/abs/2309.05363)).
      - One-shot bilevel MISOCP with prosumer-differentiated *linear* prices. It needs full knowledge of members' parameters.
      - It uses optimistic tie-breaking ("the community manager cannot guarantee which optimal solutions individual members would choose").
      - It proves no theorem. **P1/P5: partial, weak.**
    - **Dokka, Bruno, SenGupta & Anwar** ([arXiv 2210.15035](https://arxiv.org/abs/2210.15035)).
      - In a binary EV charging game with linear dissatisfaction, a spread-out ("distributed") equilibrium needs the price to equal a *player-specific* slope (Thm 2(a)).
      - Remark 5: "price discrimination, in other words, personalized pricing is necessary". They also use the word "herding".
      - It has no battery planner, quadratic reference or loss scaling. **P1 and P5(a): partial, weak; cite.**
    - **Not read** (no open copy): Mohsenian-Rad et al. 2010.
    - **Verdict after reading:** P1 is partially new (ties: Lee et al.; herding: qualitative in CEEPR and Dokka et al.). P3 and P4 are new as far as read. P5(a) is partially new. For P5(b), the closest is Grammatikos et al. 2026 (an individualized quadratic plus a fee, no theorem), so P5(b) is new as a theorem, not as a tariff shape.
