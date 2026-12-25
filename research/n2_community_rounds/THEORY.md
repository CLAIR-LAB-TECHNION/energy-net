# N2. Pareto rounds for energy communities: local trading, three levels, no complete information

**Question.** PartEC (lab paper, AAAI submission) and Alahmed & Tong's dynamic net metering (D-NEM, IEEE TEMPR 2024) both reach the community optimum while every member is at least as well off as alone and the aggregator runs no deficit. Both are **one-shot**, and both need the aggregator to know, or be told, the members' costs:
- PartEC assumes complete information and "unique responses or consistent tie-breaking";
- D-NEM uses member-submitted inverse marginal utilities.

Can bill-neutral Pareto rounds reach the same outcome **without** that information, with the same guarantees **in every round**? And do the guarantees survive an extra level (ISO → aggregator → members)?

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## Setting and symbols

Prosumers are general (`../n0_prosumer_model`: base, shiftable and curtailable load, battery, PV, generator). A day has $T$ intervals; cu = currency unit.

| Symbol | Meaning | Units |
|---|---|---|
| $\mathcal C$, $\lvert \mathcal C\rvert$ | a community and its number of members | – |
| $Q_i^k\in\mathbb R^T$ | member $i$'s net position (usage) in round $k$ (+ import) | kWh per interval |
| $Q^k$ | all prosumers' usage in round $k$, the matrix with rows $Q_i^k$ | kWh per interval |
| $q^k=\sum_iQ_i^k$ | aggregate load in round $k$ (equals $m_{\mathcal C}^k$ when there is one community and nobody else) | kWh per interval |
| $y$, $m$ | a generic usage; a generic community net position | kWh per interval |
| $m_{\mathcal C}^k=\sum_{i\in \mathcal C}Q_i^k$ | community net position (members trade locally; only $m_{\mathcal C}$ is settled outside) | kWh per interval |
| $f_i$ | member's private cost of a net position (convex; `n0` Lemma 0) | cu |
| $G$ | outside cost: the ISO's expected cost of the aggregate, or the grid's net-billing charge $G_{\mathcal C}(m)=\sum_t\lambda^b_tm_t^+-\lambda^s_tm_t^-$ | cu |
| $\lambda^b\ge\lambda^s$ | external buy and sell prices (net billing) | cu/kWh |
| $\text{out}_i(y)$ | member $i$'s **outside option** bill: standalone net billing at $(\lambda^b,\lambda^s)$ | cu |
| $\lambda^k$ | price posted in round $k$ (passed through unchanged to members) | cu/kWh |
| $c_A$ | the aggregator's personal curvature for its members | cu/kWh² |
| $c_I$ | the ISO's curvature on a community's net position (three-level case) | cu/kWh² |
| $u_i^k=\text{bill}_i^k(Q_i^k)+f_i(Q_i^k)$ | member's total cost (lower is better) | cu |
| $\Pi_{\mathcal C}^k$ | aggregator's profit: members' bills minus what it pays outside | cu |
| $\Pi^k$ | ISO's profit (three-level case) | cu |
| $W(Q)$ | social cost: $G$ of the aggregate plus the private costs $f_i(Q_i)$; $W^\star$ is its minimum | cu |
| $\mathcal D_G^k=G(q^{k-1})-G(q^k)-\lambda^{k\top}(q^{k-1}-q^k)$ | Bregman divergence of the outside cost | cu |

**Round $k$ tariffs.** Every level uses a bill-neutral fixed charge, so that repeating last round costs last round's bill.
- **Member:**
$$\text{bill}_i^k(y)=\lambda^{k\top}y+\tfrac{c_A}2\lVert y-Q_i^{k-1}\rVert^2+w_i^k,\qquad w_i^k=\text{bill}_i^{k-1}(Q_i^{k-1})-\lambda^{k\top}Q_i^{k-1}.$$
  Round 0 is the outside option: $\text{bill}_i^0=\text{out}_i$, and $Q_i^0$ is the standalone response.
- **Community (three-level case):**
$$\text{bill}_{\mathcal C}^k(m)=\lambda^{k\top}m+\tfrac{c_I}2\lVert m-m_{\mathcal C}^{k-1}\rVert^2+w_{\mathcal C}^k,\qquad w_{\mathcal C}^k=\text{bill}_{\mathcal C}^{k-1}(m_{\mathcal C}^{k-1})-\lambda^{k\top}m_{\mathcal C}^{k-1}.$$
  At formation, $\text{bill}_{\mathcal C}^0(m_{\mathcal C}^0)=\sum_{i\in \mathcal C}\text{out}_i(Q_i^0)$: the community inherits its members' bills, so the ISO's revenue does not change when it forms.

Assumptions:
- (A1) $f_i$, $G$ and the base load are the same in every round (pre-day rounds).
- (A2) $G$ is convex. Both outside costs above are polyhedral convex.
- (A3) $\lambda^k\in\partial G(q^k)$. Under net billing, at $m_{\mathcal C,t}=0$ this is any value in $[\lambda^s_t,\lambda^b_t]$.
- (A4) Members minimize $\text{bill}_i^k+f_i$, with $f_i$ convex.

## Theorem N2.1 (single community under net billing: PartEC without complete information)

The aggregator runs Pareto rounds with the outside cost $G=G_{\mathcal C}$. Then, in every round $k\ge1$:

- **(a) Participation never fails.** $u_i^k\le u_i^{k-1}\le\dots\le u_i^0$, where $u_i^0$ is member $i$'s best standalone cost. *Uses (A4).*
- **(b) No deficit, and it grows.** $\Pi_{\mathcal C}^k-\Pi_{\mathcal C}^{k-1}=\frac{c_A}2\sum_i\lVert Q_i^k-Q_i^{k-1}\rVert^2+\mathcal D_{G_{\mathcal C}}^k\ge0$, and $\Pi_{\mathcal C}^0=\sum_i\text{out}_i(Q_i^0)-G_{\mathcal C}(m_{\mathcal C}^0)\ge0$. So PartEC's no-deficit constraint (their Eq. 14) holds in every round. *Uses (A2)–(A3) and that standalone and community settle at the same $(\lambda^b,\lambda^s)$.*
- **(c) Convergence to the central plan, finite under polyhedral costs.** Each round is $\text{prox}_{W/c_A}(Q^{k-1})$, so
$$W(Q^k)-W^\star\le\frac{c_A\,\operatorname{dist}(Q^0,\arg\min W)^2}{2k}.$$
  If every $f_i$ is polyhedral (all quadratic discomfort and fuel coefficients 0), then $W$ is polyhedral and the central plan (PartEC Eq. 10) is reached in finitely many rounds (Ferris 1991). The aggregator never needs $f_i$. *Uses (A1)–(A4).*

*Proof.*
- (a) and (c) are the proposal's Theorem 3(a) and (c) with $G=G_{\mathcal C}$.
- (b): The bill-neutral algebra gives $\sum_i[\text{bill}_i^k(Q_i^k)-\text{bill}_i^{k-1}(Q_i^{k-1})]=\lambda^{k\top}(m_{\mathcal C}^k-m_{\mathcal C}^{k-1})+\frac{c_A}2\sum_i\lVert\Delta Q_i\rVert^2$; subtract $G_{\mathcal C}(m_{\mathcal C}^k)-G_{\mathcal C}(m_{\mathcal C}^{k-1})=\lambda^{k\top}(m_{\mathcal C}^k-m_{\mathcal C}^{k-1})-\mathcal D^k_{G_{\mathcal C}}$.
- For $\Pi_{\mathcal C}^0\ge0$: the map $\xi\mapsto\lambda^b\xi^+-\lambda^s\xi^-$ is convex and positively homogeneous, hence subadditive, so the charge on the sum is at most the sum of the charges. $\blacksquare$

**Welfare split.** $W(Q^{k-1})-W(Q^k)=\sum_i(u_i^{k-1}-u_i^k)+(\Pi_{\mathcal C}^k-\Pi_{\mathcal C}^{k-1})$, every term $\ge0$. The rounds give a *default* split of the community value. PartEC's lump-sum transfers (equal or Shapley) can redistribute it afterwards without changing behaviour.

## Theorem N2.2 (three levels: ISO → aggregators → members, plus standalone prosumers)

The ISO serves communities $\mathcal C_1,\mathcal C_2,\dots$ and standalone prosumers $j$ (curvature $c$). It posts $\lambda^k\in\partial G(q^k)$ with $q^k$ the system aggregate. Aggregators pass $\lambda^k$ through and add $c_A$. Then, in every round:

- **(a) Members and standalone prosumers are never worse off.** *Uses (A4).*
- **(b) Aggregator: exact identity and a sufficient condition.**
$$\Pi_{\mathcal C}^k-\Pi_{\mathcal C}^{k-1}=\frac{c_A}2\sum_{i\in \mathcal C}\lVert\Delta Q_i\rVert^2-\frac{c_I}2\Big\lVert\sum_{i\in \mathcal C}\Delta Q_i\Big\rVert^2\ \ge\ \frac{c_A-\lvert \mathcal C\rvert c_I}2\sum_{i\in \mathcal C}\lVert\Delta Q_i\rVert^2 .$$
  So the aggregator never loses when $c_A\ge\lvert \mathcal C\rvert\,c_I$. *Uses only the tariff definitions; no assumption on behaviour.*
  - The identity says the aggregator **earns from internal netting**. When members' changes offset, $\lVert\sum\Delta Q_i\rVert^2$ is small, so local balancing is paid.
  - The sufficient condition is tight when all members move identically.
- **(c) ISO.** $\Pi^k-\Pi^{k-1}=\frac{c_I}2\sum_{\mathcal C}\lVert\Delta m_{\mathcal C}\rVert^2+\frac c2\sum_j\lVert\Delta Q_j\rVert^2+\mathcal D_G^k\ge0$. *Uses (A2)–(A3).*
- **(d) Dynamics.** Each round is a proximal step on $W$ in the metric that weighs members by $c_A$ and standalone prosumers by $c$. The ISO's $c_I$ is **a pure transfer** between ISO and aggregator and does not affect behaviour. The rate is (c) of N2.1 with $\max(c_A,c)$. *Uses (A1)–(A4).*
- **(e) Three-level welfare split.**
$$W(Q^{k-1})-W(Q^k)=\sum_i\Delta u_i+\sum_{\mathcal C}\Delta \Pi_{\mathcal C}+\Delta\Pi,$$
  every term $\ge0$ when $c_A\ge\lvert \mathcal C\rvert c_I$.

*Proof.*
- (b): The members' bill changes sum to $\lambda^{k\top}\Delta m_{\mathcal C}+\frac{c_A}2\sum\lVert\Delta Q_i\rVert^2$, and the community's bill changes by $\lambda^{k\top}\Delta m_{\mathcal C}+\frac{c_I}2\lVert\Delta m_{\mathcal C}\rVert^2$. The inequality is Cauchy–Schwarz, $\lVert\sum_{i\in \mathcal C}y_i\rVert^2\le\lvert \mathcal C\rvert\sum\lVert y_i\rVert^2$.
- (c) is Theorem 3(b) with communities as agents.
- (d) is Theorem 3(c). Members' optimality conditions contain $\lambda^k$ and $c_A$ only.
- (e) holds because bills are transfers. $\blacksquare$

**Reading.** The ISO's anti-herding protection inside a community is set by the aggregator's $c_A$, not by the ISO. The ISO can still *require* a floor $c_A\ge\lvert\mathcal C\rvert c_I$ indirectly: any aggregator below it may lose money in some round. Behind one meter (aggregate-only metering, D-NEM's uniform internal price, $c_A=0$), members' responses can tie inside the community. The round is then proximal point in a degenerate metric (Bredies et al., SIAM J. Optim. 2022), and herding can return *inside* the community (open item N2.4).

## Open items

- **N2.3, formation and stability.** By (a), no member ever wants to leave for its outside option. Whether a *sub-group* wants to split off (group rationality; D-NEM's Theorem 2 proves it for their one-shot price) is open for the rounds.
- **N2.4, aggregate-only metering.** Measure herding within the community when $c_A=0$, and convergence in the degenerate metric.
- **N2.5, strategic aggregator.** A markup on the price passed through ("double marginalization") breaks (d). Bound the welfare loss.
- **Band selection.** At $m_{\mathcal C,t}=0$ the rounds select a particular price in $[\lambda^s_t,\lambda^b_t]$, namely the multiplier of the proximal problem. Compare it with D-NEM's price.

## Novelty status (full-text checks, 2026-12-15)

- **D-NEM** (Alahmed & Tong, arXiv 2306.13677; main text read). One-shot price $\pi^\ast(g_N)$ from aggregate renewables and members' clipped inverse marginal utilities. Equilibrium achieves central welfare (Thm 1); group rationality (Thm 2); IR shown in their §IV-C; profit neutrality is an axiom. Battery case is a myopic relaxation. No rounds, no personal charge, no tie analysis.
- **Alahmed, Cavraro, Bernstein, Tong** (arXiv 2402.17201, TCNS 2025). One-shot Stackelberg price plus a non-volumetric charge that restores IR and neutrality when operating envelopes bind. *Partial* overlap in using a fixed charge for IR, but the charge is not bill-neutral relative to a reference, and there is no iteration.
- **Sosnowski, Dvorkin et al.** (arXiv 2609.21435). Iterative TSO–DSO–aggregator scheme; the aggregator solves $\min f_A(z)+\lambda^kDz+\rho^k\lVert Dz-Dz^{k-1}\rVert^2$. Same round structure (price plus proximal term on the previous position), but no fixed charge, no IR or budget guarantee, and no rate. **Closest prior art for the round structure; must cite.**
- **PartEC.** Complete information, one-shot tariff recovery from the central dual.
- Also: Chen–Alahmed–Mount–Tong (arXiv 2307.02004; aggregator controls resources); Crowley et al. 2023 (bilevel community pricing); Pu & Garcia (arXiv 1608.08987; iterative, approximate IR).
- **Not found:** an iterative, model-free community or three-level mechanism with IR and budget safety at every level in every round, and a rate or finite termination.

**Second audit (2026-12-16; cheaper model, 2–3 adversarial votes per claim).** Verdict: **partially new**. Two 2026 papers to add:
- **Jeon, Tong & Zhao**, arXiv 2607.15570 (about 70% read). A *one-shot* Threshold Pricing Rule: a uniform, time-varying price from the thresholds of the central optimal policy, with myopic prosumers. They prove IR against stand-alone net metering (Prop. 2) and revenue adequacy in every interval (Prop. 3). Same kind of guarantees as ours, but no rounds, no ISO tier and no personal charge. **Must cite.**
- **Tostado-Véliz, Borghetti, Zaker, Siano & Jurado**, *IJEPES* 178 (2026), doi 10.1016/j.ijepes.2026.111968 (abstract only; full text blocked). Iterative community prices by Benders decomposition, aiming at budget balance and IR.
  - Unknown: whether these hold in every iteration or only at convergence, and whether there is an ISO tier.
  - Rejected by the votes (0–3): that members report only dual cuts, i.e. that it is model-free like ours.
  - Read the full text before claiming per-round IR as new.
- Still not found: per-round IR and aggregator budget safety in a three-tier proximal scheme, the curvature condition $c_A\ge\lvert \mathcal C\rvert c_I$, finite termination under net billing, or herding inside the community.

**Full-text check (2026-12-16).**
- **Jeon, Tong & Zhao** ([arXiv 2607.15570](https://arxiv.org/abs/2607.15570), v2). Read to the end.
  - One-shot by design: "The present paper follows a separate line of non-iterative approaches".
  - Prop. 2 (IR against stand-alone NEM) is stated in expectation but proved path by path. Prop. 3 (revenue adequacy) holds per interval, with a one-sided surplus that is "returned ex post" without a rule.
  - Thm 2: asymptotic optimality only. "TPR is not optimal" in the net-zero zone.
  - Ties: no treatment. There is no quadratic term, fixed charge or personal reference.
  - **Verdict unchanged:** must cite; not a threat to the rounds.
- **Crowley et al.** ([arXiv 2309.05363](https://arxiv.org/abs/2309.05363)). Read to the end.
  - One-shot, white-box bilevel.
  - IR is a daily constraint with slack. Budget balance is exact per day.
  - Optimistic tie-breaking; no theorems.
- **Still unread: Tostado-Véliz et al.**, IJEPES 2026. ScienceDirect blocks automated access. It is the only iterative (Benders) competitor, so **do not claim per-round IR as new until it is read.**


## Numerical check

See `communities.py` and `results/`. Assertions in `test_community_rounds.py`:
- member IR against the outside option in every round;
- $\Pi_{\mathcal C}^0\ge0$, and the exact aggregator identities N2.1(b) and N2.2(b);
- the ISO identity N2.2(c);
- convergence to the PartEC central value, and finite termination with polyhedral costs.
