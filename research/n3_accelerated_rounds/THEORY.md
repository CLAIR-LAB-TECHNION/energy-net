# N3. Accelerated Pareto rounds: what individual rationality costs in speed

**Question.** Bill-neutral Pareto rounds (proposal, Theorem 3; `e2_pareto_tariffs/THEORY.md`, C2.1) protect every household and the ISO in every round and converge at the proximal-point rate $O(1/k)$. Accelerated proximal methods reach $O(1/k^2)$, but their iterates are not monotone. Can a tariff mechanism be accelerated without giving up the per-round guarantees, and who pays?

**Answer in one line.** Households can always stay protected, because the bill-neutral fixed charge works with *any* reference point. The acceleration's cost falls entirely on the ISO's profit, and the ISO can see a bound on that cost before it posts each round. Budget-safe and restarted variants keep a profit floor.

## Setting and symbols

The setting is that of the proposal (pre-day, non-binding rounds; prosumers general as in `../n0_prosumer_model`). A day has $T$ intervals; cu = currency unit.

| Symbol | Meaning | Units |
|---|---|---|
| $i=1,\dots,N$; $k=1,2,\dots$ | prosumer; round | – |
| $q_i^k\in\mathbb R^T$, $Q^k=B+\sum_i q_i^k$ | net position of $i$ in round $k$; aggregate with base load $B$ | kWh per interval |
| $f_i$ | private cost of a net position (convex; `n0` Lemma 0) | cu |
| $G$ | ISO's expected cost of serving the aggregate (convex) | cu |
| $W(q)=G(B+\sum_iq_i)+\sum_if_i(q_i)$, $W^\star=\min W$ | social cost and its minimum | cu |
| $y_i^k\in\mathbb R^T$ | **reference** posted to $i$ in round $k$ (any point the ISO chooses from past rounds) | kWh per interval |
| $c>0$ | curvature of the personal charge | cu/kWh² |
| $\lambda^k$ | posted price | cu/kWh |
| $\text{bill}_i^k(q)=\lambda^{k\top}q+\frac c2\lVert q-y_i^k\rVert^2+K_i^k$ | round-$k$ tariff | cu |
| $u_i^k=\text{bill}_i^k(q_i^k)+f_i(q_i^k)$ | household $i$'s total cost in round $k$ (lower is better) | cu |
| $\Pi^k=\sum_i\text{bill}_i^k(q_i^k)-G(Q^k)$ | ISO profit (the base load's payment is constant and omitted) | cu |
| $D_G^k=G(Q^{k-1})-G(Q^k)-\lambda^{k\top}(Q^{k-1}-Q^k)$ | Bregman divergence of $G$ (≥ 0 when $\lambda^k\in\partial G(Q^k)$) | cu |

**Bill-neutral fixed charge with an arbitrary reference.**
$$K_i^k=\text{bill}_i^{k-1}(q_i^{k-1})-\lambda^{k\top}q_i^{k-1}-\tfrac c2\lVert q_i^{k-1}-y_i^k\rVert^2.\tag{1}$$
So repeating last round's usage costs exactly last round's bill: $\text{bill}_i^k(q_i^{k-1})=\text{bill}_i^{k-1}(q_i^{k-1})$. With $y_i^k=q_i^{k-1}$ this is the proposal's charge.

Assumptions (each result lists the ones it uses):
- (A1) $f_i,G,B$ are the same in every round (exact for pre-day rounds).
- (A2) $G$ convex.
- (A3) $\lambda^k\in\partial G(Q^k)$ (equilibrium price).
- (A4) each household minimizes $\text{bill}_i^k+f_i$; $f_i$ convex.

## Theorem N3.1 (any reference: guarantees and the profit identity)

For every round $k$ and every choice of references $y^k$:

- **(a) No household is worse off.** $u_i^k\le u_i^{k-1}$. *Uses (A4) only.*
- **(b) Exact profit change.** Under (A2)–(A3),
$$\Pi^k-\Pi^{k-1}=\underbrace{\tfrac c2\sum_i\lVert q_i^k-y_i^k\rVert^2+D_G^k}_{\ge 0,\ \text{known after the round}}\;-\;\underbrace{\tfrac c2\sum_i\lVert q_i^{k-1}-y_i^k\rVert^2}_{=:L_k,\ \text{known before posting}}.$$
- **(c) Each round is a proximal step from the reference.** Under (A1)–(A4), $q^k=\arg\min_q W(q)+\frac c2\sum_i\lVert q_i-y_i^k\rVert^2=\text{prox}_{W/c}(y^k)$, and an equilibrium price exists.

*Proof.*
- (a) The household may repeat $q_i^{k-1}$; by (1) its bill is then $\text{bill}_i^{k-1}(q_i^{k-1})$ and its private cost $f_i(q_i^{k-1})$, so its optimal total is at most $u_i^{k-1}$.
- (b) By (1),
$$\text{bill}_i^k(q_i^k)-\text{bill}_i^{k-1}(q_i^{k-1})=\lambda^{k\top}(q_i^k-q_i^{k-1})+\tfrac c2\lVert q_i^k-y_i^k\rVert^2-\tfrac c2\lVert q_i^{k-1}-y_i^k\rVert^2.$$
  Sum over $i$ and subtract $G(Q^k)-G(Q^{k-1})=\lambda^{k\top}(Q^k-Q^{k-1})-D_G^k$. The definition of $D_G^k$ is exact; (A2)–(A3) give $D_G^k\ge0$.
- (c) Household optimality reads $0\in\partial f_i(q_i^k)+\lambda^k+c(q_i^k-y_i^k)$. With $\lambda^k\in\partial G(Q^k)$ this is the optimality condition of the strictly convex problem in (c), block by block; its unique minimizer is therefore $q^k$, and its multiplier is an equilibrium price (proposal, Theorem 3(c)). $\blacksquare$

**Remark.** With $y^k=q^{k-1}$, $L_k=0$ and (b) is the proposal's Theorem 3(b). Any other reference trades a known loss $L_k$ for speed.

## Theorem N3.2 (accelerated rounds)

Choose the references by FISTA's extrapolation with a zero smooth part (Beck & Teboulle 2009):
$$t_1=1,\quad t_{k+1}=\tfrac{1+\sqrt{1+4t_k^2}}2,\qquad y^1=q^0,\quad y^{k+1}=q^k+\beta_{k+1}(q^k-q^{k-1}),\quad\beta_{k+1}=\tfrac{t_k-1}{t_{k+1}}.$$

Under (A1)–(A4):

- **(a)** Every household is weakly better off in every round (N3.1(a)).
- **(b)** $W(q^k)-W^\star\le\dfrac{2c\,\operatorname{dist}(q^0,\arg\min W)^2}{(k+1)^2}$.
- **(c)** The ISO's cumulative profit satisfies
$$\Pi^k-\Pi^0\ \ge\ -\tfrac c2\sum_{j\le k}\beta_j^2\lVert q^{j-1}-q^{j-2}\rVert^2.$$

*Proof.*
- (a) is N3.1(a).
- (b) By N3.1(c), the rounds are exactly FISTA on the composite problem "smooth part $0$ plus nonsmooth part $W$" with step $1/c$. The step condition (descent lemma) holds trivially for a zero smooth part with any constant $L=c$. Beck & Teboulle (2009, Thm 4.4) then give the bound.
- (c) Sum N3.1(b) over rounds, drop the nonnegative terms, and use $y^j-q^{j-1}=\beta_j(q^{j-1}-q^{j-2})$. $\blacksquare$

**Is the total investment finite?** With the Chambolle–Dossal / Attouch–Peypouquet schedule $\beta_k=\frac{k-1}{k+\alpha-1}$, $\alpha>3$, the same $O(1/k^2)$ rate holds. Moreover $\sum_kk\lVert q^{k}-q^{k-1}\rVert^2<\infty$ (Attouch & Peypouquet 2016, "Fact 4" there, with an explicit constant).
- Then the right side of (c) is bounded uniformly in $k$: the ISO invests a **bounded** total amount.
- *Status:* the constant and its exact indexing must be checked against the paper before it is quoted. It is used here only qualitatively, and the experiments report the realized investment.

## Proposition N3.3 (profit floors without losing household protection)

Each rule below changes only the extrapolation $\beta_k\in[0,\beta_k^{\text{FISTA}}]$, so N3.1(a) and (c) hold throughout.

- **(a) Budget-safe acceleration.** Fix a budget $B\ge0$ (cu). Before posting round $k$, choose the largest $\beta_k\le\beta_k^{\text{FISTA}}$ with
$$\tfrac c2\beta_k^2\lVert q^{k-1}-q^{k-2}\rVert^2\le(\Pi^{k-1}-\Pi^0)+B.$$
  Then $\Pi^k\ge\Pi^0-B$ for every $k$. *Proof:* by N3.1(b), $\Pi^k-\Pi^{k-1}\ge-L_k$, and the rule keeps $L_k$ within the available slack. If $B\ge\frac c2\sum_j(\beta_j^{\text{FISTA}})^2\lVert\Delta q^{j-1}\rVert^2$, the rule never binds and N3.2(b) holds.
- **(b) Per-round monotone profit by backtracking (pre-day rounds only).** Pre-day rounds are non-binding queries. So the ISO can post a trial $\beta$, read the proposed schedules, and halve $\beta$ until $\Pi^k\ge\Pi^{k-1}$; at $\beta=0$ this holds by N3.1(b). The guarantee is exact, every query is a proposed schedule, and only the final round is billed.
- **(c) Gradient restart.** O'Donoghue & Candès (2015) restart from $t=1$ when $(y^k-q^k)^\top(q^k-q^{k-1})>0$. This test uses observed usage only, never $f_i$. There is no rate guarantee from that paper; the effect is measured.

## Open problem N3.4 (is acceleration compatible with per-round budget safety?)

Consider mechanisms that, in every round, post $(\lambda^k,y^k,c,K^k)$ with $\lambda^k\in\partial G(Q^k)$, observe best responses, and keep **every** household IR **and** $\Pi^k\ge\Pi^{k-1}$.
- By the welfare split $W(q^{k-1})-W(q^k)=\sum_i(u_i^{k-1}-u_i^k)+(\Pi^k-\Pi^{k-1})$, such a mechanism has non-increasing $W$.
- Monotone accelerated methods exist (MFISTA), so monotonicity of $W$ alone does not forbid $O(1/k^2)$.
- But MFISTA *rejects* bad steps, i.e. returns to $q^{k-1}$. A tariff cannot force households to return, and their response is always $\text{prox}_{W/c}(y^k)$.

The question is the best worst-case rate over reference rules $y^k$ that satisfy, in every round,
$$\tfrac c2\lVert q^k-y^k\rVert^2+D_G^k\ \ge\ \tfrac c2\lVert q^{k-1}-y^k\rVert^2 .$$
- *Conjecture:* $\Omega(1/k)$ in the worst case over convex $W$.
- *Evidence to collect:* the backtracking rule of N3.3(b) on market instances.

## Novelty status (full-text check, 2026-12-15)

- Accelerated proximal point: Güler 1992; Beck–Teboulle 2009; Kim 2021; Park–Ryu 2022 (lower bounds on residuals); Attouch–Peypouquet 2016; Chambolle–Dossal 2015; O'Donoghue–Candès 2015. **None imposes per-agent IR or a budget constraint per iteration.**
- Iterative energy mechanisms with IR: Pu & Garcia, arXiv 1608.08987 (approximate IR, weak budget balance; not proximal, not accelerated; snippet only).
- Proximal price-plus-penalty coordination without IR: Sosnowski et al., arXiv 2609.21435 (TSO–DSO–aggregator; proximal term on the previous position; no rate, no IR); Dalkilic–Eryilmaz–Lin, TCNS 2017 (COUP).
- Planning procedures: monotone utilities along the path, no rates (Champsaur–Drèze–Henry 1977; Roberts 1979).
- **Not found:** acceleration with per-round IR, or the profit identity N3.1(b). Searches covered momentum/Nesterov pricing, accelerated dual decomposition with IR, and accelerated tâtonnement; the Fisher-market acceleration of Chen–Jiang–So (arXiv 2510.07759) makes no IR claim.
- **Second audit (2026-12-16; cheaper model).** No closer prior art surfaced. None of the 20 verified claims concerned N3. The verdict stays **partially new**: the acceleration is known, while the bill-neutral charge with extrapolated references and the IR-versus-ISO-profit trade-off were not found. Confidence is low, because this rests on not finding anything. Still open: a targeted search for accelerated tâtonnement or planning procedures with participation constraints.

## Numerical check

See `rounds.py` and `results/`. Assertions in `test_accelerated_rounds.py`:
- N3.1(a) for every household and round;
- the profit identity N3.1(b) to solver precision;
- that the posted price reproduces the round's outcome (N3.1(c));
- the budget floor N3.3(a);
- the per-round monotone profit of N3.3(b).

**Seed 0, 30 prosumers, 40 rounds** (`results/rounds_seed0_{tou,flat}.md`). The welfare gap is $W(q^k)-W^\star$; "rounds to 1%" counts rounds until the gap falls below 1% of the status-quo gap.

| curvature $c$ (cu/kWh²) | status quo | rounds to 1%: plain / FISTA / restart | final ISO profit $\Pi^{40}-\Pi^0$, plain / FISTA (cu) | lowest cumulative ISO profit: FISTA / budget-safe (cu) |
|---|---|---|---|---|
| 0.1 | TOU, flat | 2 / 2 / 2 | 189 / 189; 41 / 41 | – |
| 1 | TOU | 11 / 6 / 6 | 174 / 154 | 150 / 150 |
| 3 | TOU | 30 / 12 / 12 | 158 / 109 | 109 / 109 |
| 10 | TOU | >40 (7.8%) / 24 / 24 | 129 / 29 | 29 / 29 |
| 1 | flat | 11 / 6 / 6 | 41 / 28 | 25 / 25 |
| 3 | flat | 31 / 13 / 13 | 40 / 8 | 8 / 8 |
| 10 | flat | >40 (16.7%) / 25 / 25 | 30 / $-34$ | $-34$ / 0.05 (gap 2.1% after 40) |

- **IR and the identity.** Every household gained in every round under every rule. The smallest gain, $-3.5\times10^{-10}$, is solver tolerance. The profit identity N3.1(b) held to $10^{-13}$.
- **Small $c$.** At $c=0.1$, $W$ is polyhedral and every rule is exact within 2 rounds, as Ferris's finite termination allows. Acceleration matters only for larger $c$.
- **Who pays.** Acceleration roughly halves the rounds, and the households keep the difference. The ISO's final profit is lower under every accelerated rule.
- **Budget-safe rule.** Under the flat status quo at $c=10$, FISTA's cumulative profit falls below the status quo. The budget-safe rule of N3.3(a) holds it at $\ge0$ and still closes the gap to 2.1%, against 16.7% for the plain rule. In the other cells, FISTA never crossed the budget, so the two rules coincide.
- **Evidence for N3.4.** Backtracking keeps per-round profit monotone (N3.3(b)), but it is slow:
  - about 2× the best-response queries;
  - at $c=3$, 19 rounds to 1%, against 12–13 for FISTA;
  - at $c=10$, a 3–5% gap after 40 rounds.

  This is consistent with the conjectured $\Omega(1/k)$, but it is not evidence for it in the worst case.
