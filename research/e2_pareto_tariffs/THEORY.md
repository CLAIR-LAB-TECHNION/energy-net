# E2. Pareto-improving tariff rounds (C2) and learned curvature (#9)

**One-line summary.** Post a sequence of personal-reference tariffs. In each one the reference is the prosumer's previous usage and the fixed charge makes repeating that usage cost exactly the previous bill. Then:
- no prosumer is ever worse off;
- the ISO is never worse off;
- the sequence is the proximal-point method on social cost, so it converges to the social optimum at a known rate.

All three hold for black-box prosumers: the ISO never needs their device models. The curvature can be chosen by a learned policy without touching any of the guarantees (#9).

Code: [rounds.py](rounds.py) (the rounds), [prox_social.py](prox_social.py) (the proximal social step used to compute equilibrium prices), [test_pareto_tariffs.py](test_pareto_tariffs.py). Results: [results/rounds_full.md](results/rounds_full.md).

---

## 1. Setting and notation

A day has $T = 48$ half-hour intervals. Every vector has one entry per interval.

| Symbol | Meaning | Units |
|---|---|---|
| $i = 1,\dots,N$ | prosumer index | – |
| $q_i \in \mathbb{R}^T$ | usage of prosumer $i$ (positive = import, negative = export) | kWh per interval |
| $q = (q_1,\dots,q_N)$ | all prosumers' usage, stacked | kWh per interval |
| $f_i(q_i)$ | private cost to prosumer $i$ of usage $q_i$: battery wear, discomfort; $+\infty$ if the devices cannot produce $q_i$. Convex. The ISO does not know it. | money |
| $B \in \mathbb{R}^T$ | inflexible base load | kWh per interval |
| $Q = B + \sum_i q_i$ | aggregate grid load | kWh per interval |
| $G(Q)$ | ISO's expected cost of serving $Q$: generation cost plus value of lost load (VoLL) times unserved energy, averaged over capacity scenarios. Convex, finite everywhere (shedding is always possible). | money |
| $\partial G(Q)$ | subdifferential of $G$: the set of marginal-cost vectors at $Q$ (one vector if $G$ is differentiable) | money per kWh |
| $W(q) = G\big(B + \sum_i q_i\big) + \sum_i f_i(q_i)$ | social cost | money |
| $W^\star = \min_q W(q)$ | social optimum (the planner's cost) | money |
| $p^0 \in \mathbb{R}^T$ | status-quo price (flat or time-of-use), also paid by the base load | money per kWh |
| $\lVert x \rVert = \sqrt{\textstyle\sum_t x_t^2}$ | size of a vector over the day | units of $x$ |

**Rounds.** A *pre-day round* is a non-binding iteration before the day starts.
- The ISO posts a tariff, and each prosumer's controller reports the schedule it would follow.
- Only the final round is billed.

Because the day has not started, $f_i$, $G$ and $B$ are the same in every round. Real billed days are treated in §4.4.

| Symbol | Meaning | Units |
|---|---|---|
| $k = 0, 1, 2, \dots$ | round; round 0 is the status quo | – |
| $q_i^k$, $Q^k$ | usage and aggregate reported in round $k$ | kWh per interval |
| $\lambda^k \in \mathbb{R}^T$ | uniform price posted in round $k$ | money per kWh |
| $c_k > 0$ | curvature of the deviation charge in round $k$ | money per kWh$^2$ |
| $\text{bill}_i^k(q)$ | prosumer $i$'s bill in round $k$ if it uses $q$ | money |
| $u_i^k = \text{bill}_i^k(q_i^k) + f_i(q_i^k)$ | prosumer $i$'s total cost in round $k$ (lower is better) | money |
| $\Pi^k = \sum_i \text{bill}_i^k(q_i^k) + p^{0\top} B - G(Q^k)$ | ISO profit in round $k$ | money |

## 2. The tariff

Round 0 is the status quo, $\text{bill}_i^0(q) = p^{0\top} q$. Round $k \ge 1$ posts

$$\text{bill}_i^k(q) = \lambda^{k\top} q + \frac{c_k}{2}\big\lVert q - q_i^{k-1}\big\rVert^2 + K_i^k, \qquad K_i^k = \text{bill}_i^{k-1}\big(q_i^{k-1}\big) - \lambda^{k\top} q_i^{k-1}.$$

- **Reference.** $q_i^{k-1}$ is the prosumer's own usage in the previous round.
- **Bill-neutral fixed charge.** $K_i^k$ (money) is chosen so that repeating last round's usage costs exactly last round's bill: $\text{bill}_i^k(q_i^{k-1}) = \text{bill}_i^{k-1}(q_i^{k-1})$.
- **What the prosumer sees.** In any one interval, buying one more kWh costs $\lambda^k_t + c_k (q_t - q^{k-1}_{i,t})$. This is the posted price, plus a charge for moving away from last round's plan.

**Assumptions.**

| Label | Statement |
|---|---|
| (A1) | $f_i$, $G$ and $B$ do not change between rounds (exact for pre-day rounds). |
| (A2) | $G$ and every $f_i$ are convex. |
| (A3) | Equilibrium price: $\lambda^k \in \partial G(Q^k)$. The price is a marginal cost at the aggregate the round produces. |
| (A4) | Each prosumer reports its best response, $q_i^k = \arg\min_q \text{bill}_i^k(q) + f_i(q)$. The minimizer is unique because $c_k > 0$ and $f_i$ is convex. |

## 3. Main result

**Theorem C2.1.**

**(a) No prosumer is ever worse off.** Under (A4) alone (any $f_i$, any price, any $c_k > 0$): $u_i^k \le u_i^{k-1}$ for every $i$ and $k$. Hence $u_i^k \le u_i^0$.

**(b) The ISO is never worse off.** Under (A2) and (A4), for every subgradient $g \in \partial G(Q^k)$:

$$\Pi^k - \Pi^{k-1} \;\ge\; \frac{c_k}{2}\sum_i \big\lVert q_i^k - q_i^{k-1}\big\rVert^2 + \big(\lambda^k - g\big)^\top\big(Q^k - Q^{k-1}\big).$$

Under (A3), take $g = \lambda^k$: the profit rises by at least $\frac{c_k}{2}\sum_i \lVert q_i^k - q_i^{k-1}\rVert^2 \ge 0$.

**(c) Each round is a proximal step on social cost.** Under (A1)–(A4),

$$q^k = \arg\min_q \; W(q) + \frac{c_k}{2}\sum_i \big\lVert q_i - q_i^{k-1}\big\rVert^2 .$$

A price satisfying (A3) exists in every round. Consequently:
- **Monotone welfare.** $W(q^k) \le W(q^{k-1}) - \frac{c_k}{2}\sum_i \lVert q_i^k - q_i^{k-1}\rVert^2$.
- **Rate.** For every minimizer $q^\star$ of $W$,
  $$W(q^k) - W^\star \;\le\; \frac{\lVert q^0 - q^\star\rVert^2}{2\sum_{j=1}^{k} 1/c_j}.$$
  If $\sum_j 1/c_j = \infty$, then $q^k$ converges to a social optimum.
- **Finite termination.** If $W$ is polyhedral (battery linear programs plus a piecewise-linear dispatch cost, as in our simulator), some round reaches the optimum exactly.

*Proof of (a).* The prosumer may repeat last round's usage. Its deviation charge is then zero, and by the choice of $K_i^k$ its bill equals last round's bill. Since $q_i^k$ minimizes $\text{bill}_i^k + f_i$:

$$u_i^k \le \text{bill}_i^k\big(q_i^{k-1}\big) + f_i\big(q_i^{k-1}\big) = \text{bill}_i^{k-1}\big(q_i^{k-1}\big) + f_i\big(q_i^{k-1}\big) = u_i^{k-1}.$$

Nothing about $f_i$, $\lambda^k$ or $c_k$ was used. $\blacksquare$

*Proof of (b).*
1. Write $\Delta q_i = q_i^k - q_i^{k-1}$ and $\Delta Q = Q^k - Q^{k-1} = \sum_i \Delta q_i$; the base load cancels.
2. **Revenue change.** Insert $K_i^k$ into $\text{bill}_i^k(q_i^k)$:
   $$\text{bill}_i^k\big(q_i^k\big) - \text{bill}_i^{k-1}\big(q_i^{k-1}\big) = \lambda^{k\top}\Delta q_i + \frac{c_k}{2}\lVert \Delta q_i\rVert^2.$$
   Summing over $i$, revenue rises by $\lambda^{k\top}\Delta Q + \frac{c_k}{2}\sum_i \lVert\Delta q_i\rVert^2$.
3. **Cost change.** For any $g \in \partial G(Q^k)$, the subgradient inequality at $Q^k$ gives $G(Q^{k-1}) \ge G(Q^k) - g^\top \Delta Q$. That is, $G(Q^k) - G(Q^{k-1}) \le g^\top \Delta Q$.
4. Profit change = revenue change − cost change. The base-load revenue $p^{0\top}B$ is the same in both rounds. $\blacksquare$

*Proof of (c).*
1. **The proximal problem has a minimizer $\bar q$ with a common price.** The objective $W(q) + \frac{c_k}{2}\sum_i \lVert q_i - q_i^{k-1}\rVert^2$ is strongly convex, so it has a unique minimizer $\bar q$.
   - $G$ is finite everywhere, so the sum and chain rules of subdifferential calculus apply (Rockafellar, *Convex Analysis*, Thm 23.8–23.9).
   - The optimality condition is: there is one $g \in \partial G(\bar Q)$, with $\bar Q = B + \sum_i \bar q_i$, such that for every $i$
     $$0 \in \partial f_i(\bar q_i) + g + c_k\big(\bar q_i - q_i^{k-1}\big).$$
   - The same $g$ appears in every block, because $\partial_q\, G(B + \textstyle\sum_i q_i) = \{(g,\dots,g) : g \in \partial G(Q)\}$.
2. **Posting $\lambda^k = g$ makes $\bar q$ the prosumers' response.** Prosumer $i$'s problem $\min_q\ \lambda^{k\top} q + \frac{c_k}{2}\lVert q - q_i^{k-1}\rVert^2 + f_i(q)$ is strongly convex. Its optimality condition is exactly the display above, so its unique minimizer is $\bar q_i$.
3. **Hence an equilibrium price exists.** It is $g \in \partial G(\bar Q)$ with $\bar Q = Q^k$, so (A3) holds, and $q^k = \bar q$.
4. **Conversely, (A3) forces the proximal step.** If any price satisfies (A3), then $q^k$ satisfies the optimality condition of the strongly convex proximal problem, so $q^k = \bar q$.
5. **The rest is the proximal-point method** on the convex function $W$ with steps $1/c_k$:
   - monotone decrease, by comparing the proximal objective at $q^k$ and at $q^{k-1}$;
   - the rate (Güler 1991, Thm 2.1; also d'Aspremont, Scieur & Taylor 2021, Cor. 5.2);
   - convergence when $\sum_j 1/c_j = \infty$ (Rockafellar 1976; Güler 1991);
   - finite termination for polyhedral $W$ (Ferris 1991). $\blacksquare$

**Corollary C2.2 (welfare split).** Bills are transfers between prosumers and the ISO, so

$$W(q^{k-1}) - W(q^k) = \sum_i \big(u_i^{k-1} - u_i^k\big) + \big(\Pi^k - \Pi^{k-1}\big).$$

Under (A1)–(A4) every term on the right is $\ge 0$. Every unit of social gain goes either to a prosumer or to the ISO, and nobody pays for anyone else's gain.

*Proof.* Expand $u_i$ and $\Pi$. The bills cancel, leaving $G(Q^{k-1}) - G(Q^k) + \sum_i \big(f_i(q_i^{k-1}) - f_i(q_i^k)\big)$. $\blacksquare$

**Corollary C2.3 (inflexible prosumers keep exactly their status-quo bill).** Suppose prosumer $i$ cannot change its usage: $f_i(q) = +\infty$ for every $q \ne n_i$. Then $q_i^k = n_i$ in every round, and $\text{bill}_i^k(n_i) = p^{0\top} n_i$ for every $k$.

*Proof.* Induction on $k$, using the bill-neutral fixed charge. $\blacksquare$

The ISO cannot extract surplus from customers who cannot respond: they are fully protected.

**Remark (how a black-box ISO computes the equilibrium price).** The ISO does not know $f_i$, so it cannot solve the proximal problem itself. It can find $\lambda^k$ from non-binding bids instead.
- Let $q_i(\lambda)$ be prosumer $i$'s response to price $\lambda$ under the round-$k$ tariff.
- The equilibrium price maximizes the concave dual function
  $$D(\lambda) = \sum_i \min_q \Big[\lambda^\top q + \frac{c_k}{2}\lVert q - q_i^{k-1}\rVert^2 + f_i(q)\Big] + \lambda^\top B - G^*(\lambda),$$
  where $G^*$ is the convex conjugate of $G$.
- The smooth part of $D$ has gradient $B + \sum_i q_i(\lambda)$. That gradient is $(N/c_k)$-Lipschitz, because each response is $(1/c_k)$-Lipschitz in $\lambda$.
- Therefore projected or proximal dual ascent converges using only bid queries.
- Stopping it early gives a price error, which §4.1 bounds.

In [prox_social.py](prox_social.py) the experiment computes $\lambda^k$ directly from the proximal problem with the true device models. That is a shortcut for the experiment only: the guarantees do not depend on how $\lambda^k$ was found.

## 4. Extensions

### 4.1 Price errors

Suppose the posted price is $\lambda^k = g^k + \Delta^k$, where $g^k \in \partial G(Q^k)$ and $\Delta^k \in \mathbb{R}^T$ is the error (money per kWh).
- (a) is unchanged: its proof never used the price.
- (b) holds with the error term, $\Pi^k - \Pi^{k-1} \ge \frac{c_k}{2}\sum_i\lVert\Delta q_i\rVert^2 + \Delta^{k\top}\Delta Q$. So the profit can fall by at most $\lVert\Delta^k\rVert\,\lVert \Delta Q\rVert$.
- (c) becomes an *inexact* proximal step. Conjecture: it converges if $\sum_k \lVert\Delta^k\rVert / c_k < \infty$, by Rockafellar's (1976) summable-error criterion. Note that the response error scales like $\lVert\Delta^k\rVert/c_k$: **small curvature amplifies price errors.**

### 4.2 A hard reliability constraint

The ISO requires $\text{EUE}(Q) \le \epsilon$. Here $\text{EUE}(Q)$ is the expected unserved energy at aggregate $Q$ (kWh per day, convex in $Q$) and $\epsilon$ is the limit (kWh per day).
- **The rounds.** Run them on the constrained social problem: $W$ plus the constraint.
- **The price.** The equilibrium price becomes $\lambda^k = g^k + \mu^k e^k$, where:
  - $g^k \in \partial G(Q^k)$;
  - $e^k \in \partial\,\text{EUE}(Q^k)$;
  - $\mu^k \ge 0$ is the constraint's multiplier (money per kWh of EUE), with complementary slackness $\mu^k\big(\text{EUE}(Q^k) - \epsilon\big) = 0$.
- **(a) and (c)** are unchanged. In (c), $W$ now includes the constraint.
- **(b)** The ISO's cost is still $G$. Two inequalities are needed:
  - $G(Q^k) - G(Q^{k-1}) \le g^{k\top}\Delta Q$, as before;
  - $e^{k\top}\Delta Q \ge \text{EUE}(Q^k) - \text{EUE}(Q^{k-1})$, which is convexity of EUE at $Q^k$.

  The proof of (b) then gives
  $$\Pi^k - \Pi^{k-1} \;\ge\; \frac{c_k}{2}\sum_i \lVert\Delta q_i\rVert^2 + \mu^k\big(\text{EUE}(Q^k) - \text{EUE}(Q^{k-1})\big) \;=\; \frac{c_k}{2}\sum_i \lVert\Delta q_i\rVert^2 + \mu^k\big(\epsilon - \text{EUE}(Q^{k-1})\big).$$
  The equality uses complementary slackness. So the ISO's profit does not fall whenever round $k-1$ was already reliable ($\text{EUE}(Q^{k-1}) \le \epsilon$).
- **An unreliable status quo.** The ISO pays for restoring reliability; prosumers never do, because (a) still holds.

### 4.3 Sharing the gain (rebates)

In the experiment the ISO captures most of the gain (§6). Suppose the final round $K$ is billed with a lump-sum rebate $R_i \ge 0$ (money) that does not depend on usage, with $\sum_i R_i \le \Pi^K - \Pi^0$.
- Responses are unchanged, because a lump sum does not affect the best response.
- Every prosumer ends with $u_i^K - R_i \le u_i^0$.
- The ISO ends with profit at least $\Pi^0$.

Any split rule works. Examples: equal shares, or shares proportional to $\frac{c}{2}\sum_k\lVert\Delta q_i^k\rVert^2$, each prosumer's own term in (b).

### 4.4 Previous-aggregate prices (no equilibrium computation)

Suppose instead that the ISO posts the marginal cost at the *previous* aggregate, $\lambda^k = \nabla G(Q^{k-1})$, as in the gradient-projection protocol of Gan, Topcu & Low (2013).
- (a) still holds.
- For (b), assume $G$ is differentiable with $L$-Lipschitz gradient ($L$ in money per kWh$^2$). The descent lemma gives $G(Q^k) - G(Q^{k-1}) \le \nabla G(Q^{k-1})^\top\Delta Q + \frac{L}{2}\lVert\Delta Q\rVert^2$. Then
  $$\Pi^k - \Pi^{k-1} \ \ge\ \frac{c_k}{2}\sum_i\lVert\Delta q_i\rVert^2 - \frac{L}{2}\lVert\Delta Q\rVert^2 \ \ge\ \frac{c_k - N L}{2}\sum_i \lVert\Delta q_i\rVert^2,$$
  using $\lVert\sum_i \Delta q_i\rVert^2 \le N\sum_i\lVert\Delta q_i\rVert^2$ (Cauchy–Schwarz).
- So the ISO is protected if $c_k \ge N L$.
- Caveat: a merit-order cost is piecewise linear ($L = \infty$). In our simulator only the equilibrium-price version is exact.

### 4.5 Real billed days

On real days, daily conditions change, so yesterday's usage may not be feasible today, or may cost more today. Use any reference $\tilde q_i^d$ (for example yesterday's usage shifted by the change in predicted net load).
- Define $\delta_i^d = f_i^d(\tilde q_i^d) - f_i^{d-1}(q_i^{d-1})$ (money): how much more today's devices pay to follow the reference than yesterday's usage cost.
- Keep the bill-neutral charge relative to the reference: $K_i^d = \text{bill}_i^{d-1}(q_i^{d-1}) - \lambda^{d\top}\tilde q_i^d$.
- Then the proof of (a) gives $u_i^d \le u_i^{d-1} + \delta_i^d$ exactly.

So individual rationality degrades only by the reference error $\delta_i^d$. A tracking version of (c) under day-to-day drift is open.

### 4.6 Incentives

The analysis assumes myopic best responses (A4). Bills are path-dependent: the fixed charges telescope. So a forward-looking prosumer could distort an early report to move its own reference. This is the ratchet problem in [../d3_prosumer_models/THEORY.md](../d3_prosumer_models/THEORY.md). Bounding the gain from such manipulation is open.

## 5. #9: learning the curvature

**Observation.** (a) and (b) hold for every positive $c_k$, and (c) needs only $\sum_k 1/c_k = \infty$. So a learned curvature can change only the speed and the transient risk, never the guarantees.

**Proposition #9.1 (safeguarded learned curvature).** Let a learned policy choose $c_k = \operatorname{clip}\big(\pi_\theta(o_k), c_{\min}, c_{\max}\big)$, where:
- $0 < c_{\min} \le c_{\max} < \infty$ (money per kWh$^2$);
- $o_k$ is what the ISO observes after round $k-1$: aggregates, prices, residuals;
- $\theta$ are the policy's parameters.

Then for every $\theta$:
- (a) and (b) of Theorem C2.1 hold in every round;
- under (A1)–(A4), $W(q^k) - W^\star \le c_{\max}\lVert q^0 - q^\star\rVert^2 / (2k)$.

*Proof.* Theorem C2.1 holds for any positive $c_k$, and $\sum_{j \le k} 1/c_j \ge k/c_{\max}$. $\blacksquare$

**Learning problem.** A constrained MDP over rounds:
- *objective:* reach $\varepsilon$-optimal welfare in few rounds;
- *constraints:* EUE during rounds with price errors, and the bill change per group.

This suits MPAC with vector constraints. With exact prices the guarantees make the problem easy. The learning problem is interesting with price errors (§4.1): small $c$ is fast but amplifies errors, while large $c$ is safe but slow.

**Across days (optional).** Choose $c$ each day from a finite grid $\mathcal{C}$ with the EXP3 bandit algorithm (Auer et al. 2002). The regret against the best fixed $c$ in hindsight is $O\big(\sqrt{D\,\lvert\mathcal{C}\rvert\log\lvert\mathcal{C}\rvert}\big)$ over $D$ days with bounded daily losses. This is a standard bound applied as is.

**ADMM variant.** If the price is *updated* each round rather than set at equilibrium, the scheme is ADMM. The penalty may then vary within a band $c_{k+1} \in [c_k/(1+\eta_k),\ c_k(1+\eta_k)]$ with $\sum_k\eta_k < \infty$ (He, Yang & Wang 2000, Thm 4.1). Projecting the learned choice onto the band keeps convergence, in the spirit of safeguarded learned optimization (Heaton et al. 2023).

## 6. Numerical check (E2)

**Setup.**
- One synthetic market day: 40 prosumers with batteries, 30% prosumer energy share, 12 capacity-outage scenarios.
- 25 pre-day rounds. The exact best responses come from the prosumer quadratic program ([../../energy_net/market/response.py](../../energy_net/market/response.py)).
- Equilibrium prices are the duals of the proximal social problem, solved by Clarabel to $10^{-10}$.
- Planner cost $W^\star = 131.25$ (money per day).

**Exact equilibrium prices** (from [results/rounds_full.md](results/rounds_full.md)).

| Check | Theory | Worst case over 8 runs |
|---|---|---|
| Responses equal the proximal step, (c) | $0$ | $3.7\times 10^{-5}$ kWh |
| Largest rise in any prosumer's cost, (a) | $\le 0$ | $5.7\times 10^{-11}$ |
| Profit slack in (b) with the merit-order subgradient | $\ge 0$ | $-3.5\times 10^{-10}$ |
| Welfare identity C2.2 | $0$ | $2.3\times 10^{-13}$ |
| Güler's bound | holds | holds in every round |

Each run starts from a status quo:
- **Time-of-use.** It herds every battery into the same cheap hours and causes outages. Gap to the planner: $1310.18$.
  - 99% of the gap is removed in 1 round ($c = 0.03, 0.1$), 3 rounds ($c = 0.3$) and 6 rounds ($c = 1$).
  - The optimum is reached exactly (gap $< 10^{-6}$) in round 2 at $c = 0.03$: finite termination.
- **Flat.** Gap $108.57$; 99% is removed in 1–8 rounds.

**Who gains.** Almost all of the gain goes to the ISO. For example, from time-of-use at $c = 0.1$, prosumers gain $42.5$ and the ISO $1267.7$. The ISO gains because the status quo's blackout cost falls on it. Rebates (§4.3) can share this gain.

**Price errors.** Gaussian error with standard deviation $\sigma$ per interval, averaged over 2 noise seeds.
- (a) still holds exactly (largest rise $\le 5.3\times 10^{-15}$).
- (b) holds with its error term.
- Small curvature amplifies the errors, as predicted in §4.1. At $\sigma = 0.03$ and $c = 0.03$ the final gap is $190$ and EUE is $12$ kWh per day: prosumers herd again. At $c = 1$ the final gap is $1.6$.
- The adaptive residual-driven rule (#9), $c \in [0.03, 3]$, reaches 99% in 2–4 rounds with final gaps $1.1$–$1.9$. That is close to the best fixed $c$, without knowing $\sigma$ in advance.

## 7. Literature and novelty

| Work | What it has | What it lacks for C2 |
|---|---|---|
| Two-part real-time pricing with a customer baseline (Georgia Power; Borenstein 2007) | Bill-neutral baseline: usage at the baseline pays the old bill | The baseline is frozen (one round). Linear deviations offer no protection against herding. |
| Gan, Topcu & Low 2013; Ma, Callaway & Hiskens 2013 | Quadratic term around the agent's own previous profile; convergence of the profiles | No bills, so no individual rationality and no ISO-profit guarantee |
| Li, Motoki & Zhang (PSCC 2024) | Convergence with black-box prosumers | Linear price; no welfare split |
| Chen, Zhao, Low & Mei | A Pareto improvement | One shot, no sequence |
| Crowley, Kazempour & Mitridati 2023 | Budget balance and individual rationality in energy communities | Model-based (needs the device models) |
| Grammatikos et al. 2025 | Read the ADMM penalty term as the tariff's quadratic; residual balancing | No individual rationality or profit guarantee |
| Rockafellar 1976; Güler 1991; Ferris 1991 | Proximal-point theory | – |

**Verdict.**
- **C2: new as a combination.** It gives (a), (b) and (c) together for black-box prosumers, with bill-neutral references that move every round, and the welfare split C2.2. Each ingredient is known; the guarantees together, and their use as a protective baseline for grid RL, were not found.
- **#9: thin novelty.**
  - Safeguarded learned penalties exist (He, Yang & Wang 2000; Heaton et al. 2023; adaptive ADMM by Xu et al. 2017; reinforcement-learned penalties by Ichnowski et al. 2021, without guarantees).
  - What is new is only the tariff setting: a learned curvature that keeps individual rationality and ISO protection in every round.

## 8. Open problems

1. The inexact proximal step under price errors (§4.1): prove convergence under $\sum_k\lVert\Delta^k\rVert/c_k<\infty$, with a rate.
2. A tracking bound for real days (§4.5) in terms of day-to-day drift.
3. Strategic prosumers (§4.6): bound the gain from distorting early reports.
4. Combining with E3 ([../e3_rp_certificate/THEORY.md](../e3_rp_certificate/THEORY.md)): certify each round's reliability before posting it ("certified Pareto rounds"). This covers reliability under price errors, which C2 alone does not.

## Reproduce

```
python -m research.e2_pareto_tariffs.rounds --quick   # about 1 minute
python -m research.e2_pareto_tariffs.rounds           # about 4 minutes
python -m pytest research/e2_pareto_tariffs -q
```

## References

- Auer, Cesa-Bianchi, Freund & Schapire (2002). The nonstochastic multiarmed bandit problem. *SIAM J. Computing*.
- Borenstein (2007). Customer risk from real-time retail electricity pricing: bill volatility and hedgability. *The Energy Journal*.
- d'Aspremont, Scieur & Taylor (2021). Acceleration methods. *Foundations and Trends in Optimization*.
- Ferris (1991). Finite termination of the proximal point algorithm. *Mathematical Programming*.
- Gan, Topcu & Low (2013). Optimal decentralized protocol for electric vehicle charging. *IEEE Trans. Power Systems*.
- Güler (1991). On the convergence of the proximal point algorithm for convex minimization. *SIAM J. Control and Optimization*.
- He, Yang & Wang (2000). Alternating direction method with self-adaptive penalty parameters for monotone variational inequalities. *J. Optimization Theory and Applications*.
- Heaton, Chen, Wang & Yin (2023). Safeguarded learned convex optimization. *AAAI*.
- Ichnowski et al. (2021). Accelerating quadratic optimization with reinforcement learning. *NeurIPS*.
- Ma, Callaway & Hiskens (2013). Decentralized charging control of large populations of plug-in electric vehicles. *IEEE Trans. Control Systems Technology*.
- Rockafellar (1970). *Convex Analysis*. Princeton.
- Rockafellar (1976). Monotone operators and the proximal point algorithm. *SIAM J. Control and Optimization*.
- Xu, Figueiredo, Yuan, Studer & Goldstein (2017). Adaptive consensus ADMM for distributed optimization. *ICML*.
