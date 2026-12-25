# E2. Pareto-improving tariff rounds (C2) and learned curvature (#9)

**One-line summary.** Post a sequence of personal-reference tariffs. In each one the reference is the prosumer's previous usage and the fixed charge makes repeating that usage cost exactly the previous bill. Then:
- no prosumer is ever worse off;
- the ISO is never worse off;
- the sequence is the proximal-point method on social cost, so it converges to the social optimum at a known rate.

All three hold for black-box prosumers: the ISO never needs their device models, and it finds each round's price from non-binding bids (Proposition C2.4). The curvature can be chosen by a learned policy without touching any of the guarantees (#9).

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

Code:
- [rounds.py](rounds.py): the rounds;
- [bids.py](bids.py): equilibrium prices from bids (black box);
- [prox_social.py](prox_social.py): the proximal social step with the true device models, for validation only;
- [test_pareto_tariffs.py](test_pareto_tariffs.py).

Results: [results/rounds_full.md](results/rounds_full.md) (prices from the models), [results/rounds_full_bids.md](results/rounds_full_bids.md) (prices from bids).

---

## 1. Setting and notation

A day has $T = 48$ half-hour intervals. Every vector has one entry per interval. Capital letters are matrices with one row per prosumer and one column per interval (row $i$ of $Q$ is $Q_i$), and lowercase letters are vectors or scalars.

| Symbol | Meaning | Units |
|---|---|---|
| $i = 1,\dots,N$ | prosumer index | – |
| $Q_i \in \mathbb{R}^T$ | usage of prosumer $i$ (positive = import, negative = export) | kWh per interval |
| $Q \in \mathbb{R}^{N \times T}$ | all prosumers' usage: the matrix whose row $i$ is $Q_i$ | kWh per interval |
| $f_i(Q_i)$ | private cost to prosumer $i$ of usage $Q_i$: battery wear, discomfort; $+\infty$ if the devices cannot produce $Q_i$. The ISO does not know it. Convexity is assumed only where a result says so. | money |
| $b \in \mathbb{R}^T$ | inflexible base load | kWh per interval |
| $D_i \in \mathbb{R}^T$ | net load of prosumer $i$: consumption minus PV | kWh per interval |
| $X_i = Q_i - D_i \in \mathbb{R}^T$ | flexible (battery) schedule of prosumer $i$ | kWh per interval |
| $y, x \in \mathbb{R}^T$ | generic usage and generic flexible schedule of one prosumer (arguments of $f_i$ and of bills) | kWh per interval |
| $q = b + \sum_i Q_i$ | aggregate grid load | kWh per interval |
| $G(q)$ | ISO's expected cost of serving $q$: generation cost plus value of lost load (VoLL) times unserved energy, averaged over capacity scenarios. Negative load is spilled at no cost (free curtailment). Convex, finite everywhere (shedding and spilling are always possible). | money |
| $\partial G(q)$ | subdifferential of $G$: the set of marginal-cost vectors at $q$ (one vector if $G$ is differentiable) | money per kWh |
| $W(Q) = G\big(b + \sum_i Q_i\big) + \sum_i f_i(Q_i)$ | social cost | money |
| $W^\star = \min_Q W(Q)$ | social optimum (the planner's cost) | money |
| $p^0 \in \mathbb{R}^T$ | status-quo price (flat or time-of-use), also paid by the base load | money per kWh |
| $\lVert x \rVert = \sqrt{\textstyle\sum_t x_t^2}$ | size of a vector over the day | units of $x$ |
| $\lVert Q \rVert^2 = \sum_i \lVert Q_i \rVert^2$ | size of a usage matrix | (kWh per interval)$^2$ |

**Rounds.** A *pre-day round* is a non-binding iteration before the day starts.
- The ISO posts a tariff, and each prosumer's controller reports the schedule it would follow.
- Only the final round is billed.

Because the day has not started, $f_i$, $G$ and $b$ are the same in every round. Billed days are treated in §4.4–§4.5 and in E4 ([../e4_certified_rounds/THEORY.md](../e4_certified_rounds/THEORY.md)).

| Symbol | Meaning | Units |
|---|---|---|
| $k = 0, 1, 2, \dots$ | round; round 0 is the status quo | – |
| $Q_i^k$, $q^k$ | usage and aggregate reported in round $k$ | kWh per interval |
| $\lambda^k \in \mathbb{R}^T$ | uniform price posted in round $k$ | money per kWh |
| $c_k > 0$ | curvature of the deviation charge in round $k$ | money per kWh$^2$ |
| $w_i^k$ | fixed charge of prosumer $i$ in round $k$ | money |
| $\text{bill}_i^k(y)$ | prosumer $i$'s bill in round $k$ if it uses $y$ | money |
| $u_i^k = \text{bill}_i^k(Q_i^k) + f_i(Q_i^k)$ | prosumer $i$'s total cost in round $k$ (lower is better) | money |
| $\Pi^k = \sum_i \text{bill}_i^k(Q_i^k) + p^{0\top} b - G(q^k)$ | ISO profit in round $k$ | money |

## 2. The tariff

Round 0 is the status quo, $\text{bill}_i^0(y) = p^{0\top} y$. Round $k \ge 1$ posts

$$\text{bill}_i^k(y) = \lambda^{k\top} y + \frac{c_k}{2}\big\lVert y - Q_i^{k-1}\big\rVert^2 + w_i^k, \qquad w_i^k = \text{bill}_i^{k-1}\big(Q_i^{k-1}\big) - \lambda^{k\top} Q_i^{k-1}.$$

- **Reference.** $Q_i^{k-1}$ is the prosumer's own usage in the previous round.
- **Bill-neutral fixed charge.** $w_i^k$ (money) is chosen so that repeating last round's usage costs exactly last round's bill: $\text{bill}_i^k(Q_i^{k-1}) = \text{bill}_i^{k-1}(Q_i^{k-1})$.
- **What the prosumer sees.** In any one interval, buying one more kWh costs $\lambda^k_t + c_k (y_t - Q^{k-1}_{i,t})$. This is the posted price, plus a charge for moving away from last round's plan.

**Assumptions.**

| Label | Statement |
|---|---|
| (A1) | $f_i$, $G$ and $b$ do not change between rounds (exact for pre-day rounds). |
| (A2) | $G$ is convex and finite everywhere. Every $f_i$ is proper, closed and convex, and $W$ has a minimizer $Q^\star$. The minimizer exists here because battery limits make every $\operatorname{dom} f_i$ bounded. |
| (A3) | Equilibrium price: $\lambda^k \in \partial G(q^k)$. The price is a marginal cost at the aggregate the round produces. |
| (A4) | Each prosumer reports a best response, $Q_i^k \in \arg\min_y \text{bill}_i^k(y) + f_i(y)$. Under (A2) and $c_k > 0$ it exists and is unique. |

Each claim below lists the assumptions it uses, and uses no others.

## 3. Main result

**Theorem C2.1.**

**(a) No prosumer is ever worse off.** Under (A1) for $f_i$ and (A4) only (any $f_i$, convex or not; any price; any $c_k \ge 0$): $u_i^k \le u_i^{k-1}$ for every $i$ and $k$. Hence $u_i^k \le u_i^0$.
- If $Q_i^k$ is only an $\eta$-best response (within $\eta$ money of the minimum), the same holds up to $\eta$.
- With (A2) as well, the strict form holds:
  $$u_i^k \;\le\; u_i^{k-1} - \frac{c_k}{2}\big\lVert Q_i^k - Q_i^{k-1}\big\rVert^2 .$$

**(b) The ISO is never worse off.** Under (A1) for $G$ and $b$ and convexity of $G$, for *any* usage profiles (best responses or not) and every subgradient $g \in \partial G(q^k)$:

$$\Pi^k - \Pi^{k-1} \;\ge\; \frac{c_k}{2}\sum_i \big\lVert Q_i^k - Q_i^{k-1}\big\rVert^2 + \big(\lambda^k - g\big)^\top\big(q^k - q^{k-1}\big).$$

Under (A3), take $g = \lambda^k$: the profit rises by at least $\frac{c_k}{2}\sum_i \lVert Q_i^k - Q_i^{k-1}\rVert^2 \ge 0$.

**(c) Each round is a proximal step on social cost.** Under (A1)–(A4),

$$Q^k = \arg\min_Q \; W(Q) + \frac{c_k}{2}\sum_i \big\lVert Q_i - Q_i^{k-1}\big\rVert^2 .$$

A price satisfying (A3) exists in every round. Consequently:
- **Monotone welfare.** $W(Q^k) \le W(Q^{k-1}) - c_k\sum_i \lVert Q_i^k - Q_i^{k-1}\rVert^2$.
- **Rate.** For every minimizer $Q^\star$ of $W$,
  $$W(Q^k) - W^\star \;\le\; \frac{\lVert Q^0 - Q^\star\rVert^2}{2\sum_{j=1}^{k} 1/c_j}.$$
  If $\sum_j 1/c_j = \infty$, then $Q^k$ converges to a social optimum.
- **Finite termination.** If $W$ is polyhedral (battery linear programs plus a piecewise-linear dispatch cost, as in our simulator) and $c_k \le c_{\max}$ for every $k$, some round reaches the optimum exactly.

*Proof of (a).* The prosumer may repeat last round's usage. Its deviation charge is then zero, and by the choice of $w_i^k$ its bill equals last round's bill. Since $Q_i^k$ minimizes $\text{bill}_i^k + f_i$, and $f_i$ is the same in both rounds (A1):

$$u_i^k \le \text{bill}_i^k\big(Q_i^{k-1}\big) + f_i\big(Q_i^{k-1}\big) = \text{bill}_i^{k-1}\big(Q_i^{k-1}\big) + f_i\big(Q_i^{k-1}\big) = u_i^{k-1}.$$

- Nothing about the shape of $f_i$, about $\lambda^k$ or about $c_k$ was used. An $\eta$-best response adds $\eta$ to the first inequality.
- **Strict form.** Under (A2), $F = \text{bill}_i^k + f_i$ is $c_k$-strongly convex. Its minimizer $Q_i^k$ therefore satisfies $F(y) \ge F(Q_i^k) + \frac{c_k}{2}\lVert y - Q_i^k\rVert^2$ for every $y$. Take $y = Q_i^{k-1}$. $\blacksquare$

*Proof of (b).*
1. Write $\Delta Q_i = Q_i^k - Q_i^{k-1}$ and $\Delta q = q^k - q^{k-1} = \sum_i \Delta Q_i$; the base load cancels.
2. **Revenue change.** Insert $w_i^k$ into $\text{bill}_i^k(Q_i^k)$:
   $$\text{bill}_i^k\big(Q_i^k\big) - \text{bill}_i^{k-1}\big(Q_i^{k-1}\big) = \lambda^{k\top}\Delta Q_i + \frac{c_k}{2}\lVert \Delta Q_i\rVert^2.$$
   Summing over $i$, revenue rises by $\lambda^{k\top}\Delta q + \frac{c_k}{2}\sum_i \lVert\Delta Q_i\rVert^2$.
3. **Cost change.** For any $g \in \partial G(q^k)$, the subgradient inequality at $q^k$ gives $G(q^{k-1}) \ge G(q^k) - g^\top \Delta q$. That is, $G(q^k) - G(q^{k-1}) \le g^\top \Delta q$.
4. Profit change = revenue change − cost change. The base-load revenue $p^{0\top}b$ is the same in both rounds.

No step uses (A4): the bound holds for whatever usage the prosumers report. $\blacksquare$

*Proof of (c).*
1. **The proximal problem has a minimizer $\bar Q$ with a common price.** The objective $W(Q) + \frac{c_k}{2}\sum_i \lVert Q_i - Q_i^{k-1}\rVert^2$ is proper, closed and strongly convex by (A2), so it has a unique minimizer $\bar Q$.
   - $G$ is finite everywhere, so the sum and chain rules of subdifferential calculus apply (Rockafellar, *Convex Analysis*, Thm 23.8–23.9).
   - The optimality condition is: there is one $g \in \partial G(\bar q)$, with $\bar q = b + \sum_i \bar Q_i$, such that for every $i$
     $$0 \in \partial f_i(\bar Q_i) + g + c_k\big(\bar Q_i - Q_i^{k-1}\big).$$
   - The same $g$ appears in every row, because the subdifferential of $Q \mapsto G(b + \textstyle\sum_i Q_i)$ is the set of matrices whose $N$ rows all equal one $g \in \partial G(q)$.
2. **Posting $\lambda^k = g$ makes $\bar Q$ the prosumers' response.** Prosumer $i$'s problem $\min_y\ \lambda^{k\top} y + \frac{c_k}{2}\lVert y - Q_i^{k-1}\rVert^2 + f_i(y)$ is strongly convex. Its optimality condition is exactly the display above, so its unique minimizer is $\bar Q_i$.
3. **Hence an equilibrium price exists.** It is $g \in \partial G(\bar q)$ with $\bar q = q^k$, so (A3) holds, and $Q^k = \bar Q$.
4. **Conversely, (A3) forces the proximal step.** If any price satisfies (A3), then $Q^k$ satisfies the optimality condition of the strongly convex proximal problem, so $Q^k = \bar Q$.
5. **The rest is the proximal-point method** on the convex function $W$ with steps $1/c_k$:
   - **monotone decrease.** The proximal objective $\Psi$ is $c_k$-strongly convex with minimizer $Q^k$. So $\Psi(Q^{k-1}) \ge \Psi(Q^k) + \frac{c_k}{2}\lVert Q^{k-1} - Q^k\rVert^2$, that is, $W(Q^{k-1}) \ge W(Q^k) + c_k\sum_i\lVert Q_i^k - Q_i^{k-1}\rVert^2$;
   - the rate (Güler 1991, Thm 2.1; also d'Aspremont, Scieur & Taylor 2021, Cor. 5.2), which needs the minimizer $Q^\star$ of (A2);
   - convergence when $\sum_j 1/c_j = \infty$ (Rockafellar 1976; Güler 1991);
   - finite termination for polyhedral $W$ when the steps $1/c_k$ stay bounded away from zero, i.e. $c_k \le c_{\max}$ (Ferris 1991). $\blacksquare$

**Corollary C2.2 (welfare split).** Bills are transfers between prosumers and the ISO, so

$$W(Q^{k-1}) - W(Q^k) = \sum_i \big(u_i^{k-1} - u_i^k\big) + \big(\Pi^k - \Pi^{k-1}\big).$$

The identity needs only (A1). Under (A1)–(A4) every term on the right is $\ge 0$. Every unit of social gain goes either to a prosumer or to the ISO, and nobody pays for anyone else's gain.

*Proof.* Expand $u_i$ and $\Pi$. The bills cancel, leaving $G(q^{k-1}) - G(q^k) + \sum_i \big(f_i(Q_i^{k-1}) - f_i(Q_i^k)\big)$. $\blacksquare$

**Corollary C2.3 (inflexible prosumers keep exactly their status-quo bill).** Suppose prosumer $i$ cannot change its usage: $f_i(y) = +\infty$ for every $y \ne D_i$. Then $Q_i^k = D_i$ in every round, and $\text{bill}_i^k(D_i) = p^{0\top} D_i$ for every $k$.

*Proof.* Induction on $k$, using the bill-neutral fixed charge. $\blacksquare$

The ISO cannot extract surplus from customers who cannot respond: they are fully protected.

### 3.1 Prices from bids: how a black-box ISO finds $\lambda^k$

The ISO does not know $f_i$, so it cannot solve the proximal problem itself. It finds $\lambda^k$ from *non-binding bids*: it announces a trial price $\lambda$, and each prosumer's controller reports $Q_i(\lambda)$, its best response to $\lambda$ under the round-$k$ tariff. Nothing is billed.

| Symbol | Meaning | Units |
|---|---|---|
| $Q_i(\lambda)$ | bid of prosumer $i$ at trial price $\lambda$: $\arg\min_y \lambda^\top y + \frac{c_k}{2}\lVert y - Q_i^{k-1}\rVert^2 + f_i(y)$ | kWh per interval |
| $Q(\lambda)$ | the matrix of all bids: row $i$ is $Q_i(\lambda)$ | kWh per interval |
| $q(\lambda) = b + \sum_i Q_i(\lambda)$ | aggregate implied by the bids | kWh per interval |
| $G^*(\lambda) = \sup_q \lambda^\top q - G(q)$ | convex conjugate of $G$ | money |
| $\epsilon(\lambda) = G\big(q(\lambda)\big) + G^*(\lambda) - \lambda^\top q(\lambda)$ | Fenchel–Young gap of the trial price: $\ge 0$ always | money per day |
| $\partial_\epsilon G(q)$ | $\epsilon$-subdifferential: all $\lambda$ with $G(q') \ge G(q) + \lambda^\top(q' - q) - \epsilon$ for every $q'$ | money per kWh |

**The search.** The equilibrium price maximizes the concave dual function
$$\Phi(\lambda) = \sum_i \min_y \Big[\lambda^\top y + \frac{c_k}{2}\lVert y - Q_i^{k-1}\rVert^2 + f_i(y)\Big] + \lambda^\top b - G^*(\lambda).$$
- The smooth part of $\Phi$ has gradient $q(\lambda)$, which the bids reveal. It is $(N/c_k)$-Lipschitz: each bid is $Q_i(\lambda) = \operatorname{prox}_{f_i/c_k}\big(Q_i^{k-1} - \lambda/c_k\big)$, and proximal maps are non-expansive.
- $G$ is a sum over intervals of one-dimensional piecewise-linear functions. So the proximal map of $G^*$ is exact: the Moreau identity reduces it to a one-dimensional piecewise-linear proximal map per interval.
- Hence accelerated proximal ascent (FISTA; Beck & Teboulle 2009) with step $c_k/N$ runs on bid queries alone. [bids.py](bids.py) implements it without approximation.

**The stopping certificate.** The ISO can compute $\epsilon(\lambda)$ from its own cost function and the bids.
- $\epsilon(\lambda) = 0$ iff $\lambda \in \partial G(q(\lambda))$, i.e. iff $\lambda$ is an equilibrium price (A3).
- In general, $\lambda \in \partial_{\epsilon(\lambda)} G(q(\lambda))$. This is the Fenchel–Young inequality: $G(q') \ge \lambda^\top q' - G^*(\lambda)$ for every $q'$.
- $\epsilon(\lambda)$ is also the duality gap of the proximal problem at the pair $(Q(\lambda), \lambda)$.
- Unlike the distance from $\lambda$ to $\partial G(q(\lambda))$, it is continuous in $\lambda$. That distance jumps at the kinks of the merit order (§6.1).

The ISO stops the search when $\epsilon \le$ a tolerance and posts that price. Proposition C2.4 states what a round with such a price guarantees.

**Proposition C2.4 (rounds with $\epsilon$-equilibrium prices).** Suppose round $k$ posts a price $\lambda^k \in \partial_{\epsilon_k} G(q^k)$, where $q^k$ is the realized aggregate.
1. (a) holds unchanged, under (A1) and (A4).
2. **ISO.** Under (A1) and convex $G$, for any usage profiles,
   $$\Pi^k - \Pi^{k-1} \;\ge\; \frac{c_k}{2}\sum_i \lVert\Delta Q_i\rVert^2 - \epsilon_k .$$
3. **Near the proximal step.** Let $P^k = \arg\min_Q W(Q) + \frac{c_k}{2}\sum_i\lVert Q_i - Q_i^{k-1}\rVert^2$ be the exact proximal step (a usage matrix, one row per prosumer). Under (A1), (A2) and (A4):
   $$\big\lVert Q^k - P^k\big\rVert \le \sqrt{\epsilon_k / c_k}, \qquad W(Q^k) \le W(Q^{k-1}) - c_k\sum_i\lVert\Delta Q_i\rVert^2 + \epsilon_k .$$
4. **Convergence.** If moreover $c_k \le c_{\max}$ for every $k$ and $\sum_k \sqrt{\epsilon_k / c_k} < \infty$, then $Q^k$ converges to a social optimum.

*Proof.*
1. (a) never used the price.
2. Apply the definition of $\partial_{\epsilon_k}G(q^k)$ at $q' = q^{k-1}$: $G(q^k) - G(q^{k-1}) \le \lambda^{k\top}\Delta q + \epsilon_k$. Use this in step 4 of the proof of (b).
3. Let $\Psi(Q) = W(Q) + \frac{c_k}{2}\sum_i\lVert Q_i - Q_i^{k-1}\rVert^2$, and fix any $Q$.
   - Prosumer optimality gives $S_i := -\lambda^k - c_k(Q_i^k - Q_i^{k-1}) \in \partial f_i(Q_i^k)$, a subgradient of $f_i$ (money per kWh).
   - Add three facts: the $\epsilon_k$-subgradient inequality of $G$ at $q^k$; the subgradient inequalities $f_i(Q_i) \ge f_i(Q_i^k) + S_i^\top(Q_i - Q_i^k)$; and the identity $\frac{c}{2}\lVert x - r\rVert^2 - \frac{c}{2}\lVert y - r\rVert^2 = c(y - r)^\top(x - y) + \frac{c}{2}\lVert x - y\rVert^2$.
   - All linear terms cancel, leaving $\Psi(Q) \ge \Psi(Q^k) - \epsilon_k + \frac{c_k}{2}\lVert Q - Q^k\rVert^2$.
   - With $Q = P^k$, add $\Psi(Q^k) \ge \Psi(P^k) + \frac{c_k}{2}\lVert Q^k - P^k\rVert^2$ (strong convexity at the minimizer). This gives $c_k\lVert Q^k - P^k\rVert^2 \le \epsilon_k$.
   - With $Q = Q^{k-1}$, it gives $W(Q^{k-1}) \ge W(Q^k) + c_k\sum_i\lVert\Delta Q_i\rVert^2 - \epsilon_k$.
4. By 3, each round is an inexact proximal step with error at most $\sqrt{\epsilon_k/c_k}$. That is Rockafellar's (1976) criterion (A), with steps $1/c_k \ge 1/c_{\max}$. His Theorem 1 gives convergence to a minimizer of $W$, which exists by (A2). $\blacksquare$

**How many queries.** Let $\lambda^\star$ be a maximizer of $\Phi$, which exists because $G$ is finite everywhere. FISTA's iterates satisfy $\Phi(\lambda^\star) - \Phi(\lambda_j) \le 2N\lVert\lambda_0 - \lambda^\star\rVert^2 / \big(c_k (j+1)^2\big)$ (Beck & Teboulle 2009, Thm 4.4).
- The proximal problem is $c_k$-strongly convex, and $\lambda^\top q - G^*(\lambda) \le G(q)$. Together these give $\frac{c_k}{2}\lVert Q(\lambda) - P^k\rVert^2 \le \Phi(\lambda^\star) - \Phi(\lambda)$.
- So the bids approach the proximal step at the rate
  $$\big\lVert Q(\lambda_j) - P^k\big\rVert \le \frac{2\sqrt N\,\lVert\lambda_0 - \lambda^\star\rVert}{c_k\,(j+1)}.$$
- A small curvature needs proportionally more queries.
- This rate describes the search. The guarantee of the posted round comes from its own $\epsilon_k$, whichever iterate is posted.

The cross-check in [prox_social.py](prox_social.py) computes $\lambda^k$ from the proximal problem with the true device models. §6 reports both versions; their prices agree to $3\times10^{-4}$ money per kWh, and their outcomes to two decimals.

## 4. Extensions

### 4.1 Price errors

Suppose the posted price is $\lambda^k = g^k + \Delta\lambda^k$, where $g^k \in \partial G(q^k)$ and $\Delta\lambda^k \in \mathbb{R}^T$ is the error (money per kWh). Proposition C2.4 is the same statement with the error measured by $\epsilon_k$ instead of $\Delta\lambda^k$.
- (a) is unchanged: its proof never used the price.
- (b) holds with the error term, $\Pi^k - \Pi^{k-1} \ge \frac{c_k}{2}\sum_i\lVert\Delta Q_i\rVert^2 + \Delta\lambda^{k\top}\Delta q$. So the profit can fall by at most $\lVert\Delta\lambda^k\rVert\,\lVert \Delta q\rVert$.
- (c) becomes an *inexact* proximal step, and it still converges when the errors are summable (Proposition C2.5). The response error scales like $\lVert\Delta\lambda^k\rVert/c_k$: **small curvature amplifies price errors.**

**Proposition C2.5 (convergence under price errors).** Under (A1), (A2) and (A4), let $c_k \le c_{\max}$ for every $k$ and $\sum_k \lVert\Delta\lambda^k\rVert / c_k < \infty$. Then $Q^k$ converges to a social optimum.

*Proof.*
1. Prosumer optimality reads $0 \in \partial f_i(Q_i^k) + g^k + \Delta\lambda^k + c_k(Q_i^k - Q_i^{k-1})$, with the same $g^k \in \partial G(q^k)$ for every $i$.
2. By the sum and chain rules (proof of (c), step 1), this says $0 \in \partial W(Q^k) + c_k\big(Q^k - (Q^{k-1} - \Delta\Lambda^k/c_k)\big)$, where $\Delta\Lambda^k$ is the $N \times T$ matrix whose every row is the error $\Delta\lambda^k$ (money per kWh), so $\lVert \Delta\Lambda^k\rVert = \sqrt N\lVert\Delta\lambda^k\rVert$.
3. Hence $Q^k = \operatorname{prox}_{W/c_k}\big(Q^{k-1} - \Delta\Lambda^k/c_k\big)$. Proximal maps are non-expansive, so $\big\lVert Q^k - \operatorname{prox}_{W/c_k}(Q^{k-1})\big\rVert \le \sqrt N\lVert\Delta\lambda^k\rVert/c_k$.
4. These errors are summable. Rockafellar (1976, Thm 1, criterion (A)) with steps $1/c_k \ge 1/c_{\max}$ gives convergence to a minimizer of $W$. $\blacksquare$

Independent noise with a fixed curvature is not summable. Accordingly, §6 shows convergence to a neighbourhood of the optimum, not to the optimum.

### 4.2 A hard reliability constraint

The ISO requires $\text{EUE}(q) \le \bar\epsilon$. Here $\text{EUE}(q)$ is the expected unserved energy at aggregate $q$ under the ISO's capacity scenarios (kWh per day, convex in $q$) and $\bar\epsilon$ is the limit (kWh per day).
- **Slater's condition.** Assume some usage profile $Q$ with every $f_i(Q_i) < \infty$ has $\text{EUE}\big(b + \sum_i Q_i\big) < \bar\epsilon$. Since EUE is continuous, such a point can be taken in the relative interior of $\operatorname{dom} W$. Then every round's constrained proximal problem has a Lagrange multiplier (Rockafellar 1970, Thm 28.2).
- **The rounds.** Run them on the constrained social problem: $W$ plus the constraint.
- **The price.** The equilibrium price becomes $\lambda^k = g^k + \mu^k e^k$, where:
  - $g^k \in \partial G(q^k)$;
  - $e^k \in \partial\,\text{EUE}(q^k)$;
  - $\mu^k \ge 0$ is the constraint's multiplier (money per kWh of EUE), with complementary slackness $\mu^k\big(\text{EUE}(q^k) - \bar\epsilon\big) = 0$.
- **(a) and (c)** are unchanged. In (c), $W$ now includes the constraint.
- **(b)** The ISO's cost is still $G$. Two inequalities are needed:
  - $G(q^k) - G(q^{k-1}) \le g^{k\top}\Delta q$, as before;
  - $e^{k\top}\Delta q \ge \text{EUE}(q^k) - \text{EUE}(q^{k-1})$, which is convexity of EUE at $q^k$.

  The proof of (b) then gives
  $$\Pi^k - \Pi^{k-1} \;\ge\; \frac{c_k}{2}\sum_i \lVert\Delta Q_i\rVert^2 + \mu^k\big(\text{EUE}(q^k) - \text{EUE}(q^{k-1})\big) \;=\; \frac{c_k}{2}\sum_i \lVert\Delta Q_i\rVert^2 + \mu^k\big(\bar\epsilon - \text{EUE}(q^{k-1})\big).$$
  The equality uses complementary slackness. So the ISO's profit does not fall whenever round $k-1$ was already reliable ($\text{EUE}(q^{k-1}) \le \bar\epsilon$).
- **An unreliable status quo.** The ISO pays for restoring reliability; prosumers never do, because (a) still holds.

### 4.3 Sharing the gain (rebates)

In the experiment the ISO captures most of the gain (§6). Suppose the final round $K$ is billed with a lump-sum rebate $\rho_i \ge 0$ for prosumer $i$ (money) that does not depend on usage, with $\sum_i \rho_i \le \Pi^K - \Pi^0$.
- Responses are unchanged, because a lump sum does not affect the best response.
- Every prosumer ends with $u_i^K - \rho_i \le u_i^0$.
- The ISO ends with profit at least $\Pi^0$.

Any split rule works. Examples: equal shares, or shares proportional to $\frac{c}{2}\sum_k\lVert\Delta Q_i^k\rVert^2$, each prosumer's own term in (b).

### 4.4 Previous-aggregate prices (no equilibrium computation)

Suppose instead that the ISO posts the marginal cost at the *previous* aggregate, $\lambda^k = \nabla G(q^{k-1})$, as in the gradient-projection protocol of Gan, Topcu & Low (2013).
- (a) still holds.
- For (b), assume $G$ is differentiable with $L$-Lipschitz gradient ($L$ in money per kWh$^2$). The descent lemma gives $G(q^k) - G(q^{k-1}) \le \nabla G(q^{k-1})^\top\Delta q + \frac{L}{2}\lVert\Delta q\rVert^2$. Then
  $$\Pi^k - \Pi^{k-1} \ \ge\ \frac{c_k}{2}\sum_i\lVert\Delta Q_i\rVert^2 - \frac{L}{2}\lVert\Delta q\rVert^2 \ \ge\ \frac{c_k - N L}{2}\sum_i \lVert\Delta Q_i\rVert^2,$$
  using $\lVert\sum_i \Delta Q_i\rVert^2 \le N\sum_i\lVert\Delta Q_i\rVert^2$ (Cauchy–Schwarz).
- So the ISO is protected if $c_k \ge N L$.
- A merit-order cost is piecewise linear, so $L = \infty$ and this bound is void in our simulator. E4 ([../e4_certified_rounds/THEORY.md](../e4_certified_rounds/THEORY.md)) replaces it with an exact identity for any convex $G$: $\Pi^k - \Pi^{k-1} = \frac{c_k}{2}\sum_i\lVert\Delta Q_i\rVert^2 - \mathcal D_G(q^k, q^{k-1})$, where $\mathcal D_G$ is the Bregman divergence of $G$ at the posted price. E4 also certifies each round's reliability before posting it, with the sets of E3.

### 4.5 Real billed days

On real days, daily conditions change, so yesterday's usage may not be feasible today, or may cost more today. Use any reference $\tilde Q_i^d$.
- Define $\delta_i^d = f_i^d(\tilde Q_i^d) - f_i^{d-1}(Q_i^{d-1})$ (money): how much more today's devices pay to follow the reference than yesterday's usage cost.
- Keep the bill-neutral charge relative to the reference: $w_i^d = \text{bill}_i^{d-1}(Q_i^{d-1}) - \lambda^{d\top}\tilde Q_i^d$.
- Then the proof of (a) gives $u_i^d \le u_i^{d-1} + \delta_i^d$ exactly.

So individual rationality degrades only by the reference error $\delta_i^d$.

**A reference with $\delta = 0$.** Suppose the device cost is the same every day in device space: $f_i^d(y) = h_i(y - D_i^d)$, where $D_i^d$ is day $d$'s net load (consumption minus PV, known when the tariff is posted) and $h_i$ is the battery's cost of the schedule $x = y - D_i^d$, including its fixed initial charge.
- Take $\tilde Q_i^d = D_i^d + X_i^{d-1}$: today's net load plus yesterday's battery schedule.
- Then $f_i^d(\tilde Q_i^d) = h_i(X_i^{d-1}) = f_i^{d-1}(Q_i^{d-1})$, so $\delta_i^d = 0$ and (a) holds exactly.

**Caveat: who pays for changes in consumption.** With $w_i^d$ as above, following the reference costs yesterday's bill even when today's net load is larger, so the ISO absorbs the change.
- Charging the change at the status-quo price instead, $w_i^d = \text{bill}_i^{d-1}(Q_i^{d-1}) + p^{0\top}(D_i^d - D_i^{d-1}) - \lambda^{d\top}\tilde Q_i^d$, gives $u_i^d \le u_i^{d-1} + p^{0\top}(D_i^d - D_i^{d-1})$.
- That is, the prosumer is no worse off than yesterday, after paying the status-quo price for its change in net load.

A tracking version of (c) under day-to-day drift is open.

### 4.6 Incentives

The analysis assumes myopic best responses (A4). Bills are path-dependent: the fixed charges telescope. So a forward-looking prosumer could distort an early report to move its own reference. This is the ratchet problem in [../d3_prosumer_models/THEORY.md](../d3_prosumer_models/THEORY.md). Bounding the gain from such manipulation is open.

## 5. #9: learning the curvature

**Observation.** (a) and (b) hold for every $c_k \ge 0$, and the convergence in (c) needs only $c_k > 0$ and $\sum_k 1/c_k = \infty$. So a learned curvature can change only the speed and the transient risk, never the guarantees.

**Proposition #9.1 (safeguarded learned curvature).** Let a learned policy choose $c_k = \operatorname{clip}\big(\pi_\theta(o_k), c_{\min}, c_{\max}\big)$, where:
- $0 < c_{\min} \le c_{\max} < \infty$ (money per kWh$^2$);
- $o_k$ is what the ISO observes after round $k-1$: aggregates, prices, residuals;
- $\theta$ are the policy's parameters.

Then for every $\theta$:
- (a) and (b) of Theorem C2.1 hold in every round;
- under (A1)–(A4), $W(Q^k) - W^\star \le c_{\max}\lVert Q^0 - Q^\star\rVert^2 / (2k)$.

*Proof.* Theorem C2.1 holds for any positive $c_k$, and $\sum_{j \le k} 1/c_j \ge k/c_{\max}$. $\blacksquare$

**Learning problem.** A constrained MDP over rounds:
- *objective:* reach $\varepsilon$-optimal welfare in few rounds;
- *constraints:* EUE during rounds with price errors, and the bill change per group.

This suits MPAC with vector constraints. With exact prices the guarantees make the problem easy. The learning problem is interesting with price errors (§4.1): small $c$ is fast but amplifies errors, while large $c$ is safe but slow.

**Across days (optional).** Choose $c$ each day from a finite grid $\mathcal{C}$ with the EXP3 bandit algorithm (Auer et al. 2002). The regret against the best fixed $c$ in hindsight is $O\big(\sqrt{M\,\lvert\mathcal{C}\rvert\log\lvert\mathcal{C}\rvert}\big)$ over $M$ days with bounded daily losses. This is a standard bound applied as is.

**ADMM variant.** If the price is *updated* each round rather than set at equilibrium, the scheme is ADMM. The penalty may then vary within a band $c_{k+1} \in [c_k/(1+\eta_k),\ c_k(1+\eta_k)]$ with $\sum_k\eta_k < \infty$ (He, Yang & Wang 2000, Thm 4.1). Projecting the learned choice onto the band keeps convergence, in the spirit of safeguarded learned optimization (Heaton et al. 2023).

## 6. Numerical check (E2)

**Setup.**
- One synthetic market day: 40 prosumers with batteries, 30% prosumer energy share, 12 capacity-outage scenarios.
- 25 pre-day rounds. The exact best responses come from the prosumer quadratic program ([../../energy_net/market/response.py](../../energy_net/market/response.py)).
- Prices come from two sources, run separately:
  - the duals of the proximal social problem with the true device models, solved by Clarabel to $10^{-10}$ (a cross-check);
  - non-binding bids (§3.1, black box), in §6.1.
- Planner cost $W^\star = 131.25$ (money per day).

**Equilibrium prices from the models** (from [results/rounds_full.md](results/rounds_full.md)).

| Check | Theory | Worst case over 8 runs |
|---|---|---|
| Responses equal the proximal step, (c) | $0$ | $3.7\times 10^{-5}$ kWh |
| Largest rise in any prosumer's cost, (a) | $\le 0$ | $5.7\times 10^{-11}$ |
| Strict form of (a): $u_i^k - u_i^{k-1} + \frac{c_k}{2}\lVert\Delta Q_i\rVert^2$ | $\le 0$ | $6.5\times 10^{-10}$ |
| Profit slack in (b) with the merit-order subgradient | $\ge 0$ | $-3.5\times 10^{-10}$ |
| Welfare identity C2.2 | $0$ | $2.3\times 10^{-13}$ |
| Monotone welfare, $\epsilon$ form of C2.4: $W^k - W^{k-1} + c_k\sum_i\lVert\Delta Q_i\rVert^2 - \epsilon_k$ | $\le 0$ | $-7.0\times 10^{-10}$ |
| Güler's bound | holds | holds in every round |

Even the model's prices are only $\epsilon$-exact: $\epsilon_k \le 1.2\times10^{-4}$, from solver tolerance at the kinks of the merit order. Without the $\epsilon$ term, the strict welfare inequality is off by up to $1.1\times10^{-4}$; Proposition C2.4 accounts for exactly this.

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

### 6.1 Prices from bids (black box)

Same 8 runs, with every round's price found from bids by FISTA (§3.1). The search stops when the Fenchel–Young gap $\epsilon \le 10^{-4}$ money per day, or after 400 queries. Full table: [results/rounds_full_bids.md](results/rounds_full_bids.md) (298 s).

| Check | Theory | Worst case over 8 runs |
|---|---|---|
| Fenchel–Young gap $\epsilon_k$ of the posted price | $\le 10^{-4}$ | $1.0\times10^{-4}$ |
| Profit, $\epsilon$ form: $\Pi^k - \Pi^{k-1} - \big(\frac{c_k}{2}\sum_i\lVert\Delta Q_i\rVert^2 - \epsilon_k\big)$ | $\ge 0$ | $3.6\times10^{-6}$ |
| Welfare, $\epsilon$ form | $\le 0$ | $-3.6\times10^{-6}$ |
| Distance to the proximal step minus $\sqrt{\epsilon_k/c_k}$ | $\le 0$ | $-2.6\times10^{-3}$ kWh |
| Largest rise in any prosumer's cost, (a) | $\le 0$ | $5.8\times10^{-12}$ |

**Results.**
- **Same outcome as with model prices.** Every run has the same final gap, rounds to 99% and split of the gain, to two decimals.
- **Cost of the search.** 222–317 queries per 25-round run, at most 162 in a single round (the first round from time-of-use at $c = 0.03$). No round hit the 400-query cap.
- **Agreement with the model** (validation only). The bid prices are within $2.7\times10^{-4}$ money per kWh of the model's prices, and the responses within $8\times10^{-4}$ kWh of the exact proximal step.

**Why stop on $\epsilon$, not on the distance to $\partial G$.** A first version stopped when the distance from $\lambda$ to $\partial G(q(\lambda))$ fell below $10^{-4}$.
- At $c = 0.1$, in the 6-round quick run, it needed 1897–2106 queries: 316–351 per round on average, against a cap of 400. The whole run took 538 s. Stopping on $\epsilon$ needed 170–193 queries, and the run took 50 s.
- The reason is that the distance jumps at the kinks of the merit order. In the quick run, prices within $5\times10^{-5}$ of the model's equilibrium price had a distance of up to 1.1 money per kWh, because the aggregate they produce sits just beside a kink, where $\partial G$ is a single slope.
- $\epsilon$ is continuous, and it is the quantity the guarantees need.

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

**Second audit (2026-12-16).** This was a web search with 3-vote checks, run on Sonnet. The 2025–26 preprints were read through summarizing fetches, sometimes only in part. Verdict: **partially new, medium confidence.** These papers must be cited:

| Work | What it already has | What it lacks for C2 |
|---|---|---|
| Li, Wei, Motoki, Jiang & Zhang, [arXiv 2504.00641](https://arxiv.org/abs/2504.00641) (2025) | Prices updated from aggregate responses converge to the social optimum. Users are black boxes minimizing $f_i(x_i)+p_i^\top x_i$, with nonsmooth costs allowed. | Linear prices (a generalized-gradient flow, not proximal); no bills, IR or ISO profit |
| Yu, He, Wang, Jones, Dörfler & Cai, [arXiv 2605.26901](https://arxiv.org/abs/2605.26901) (2026; vote 2–1) | A DSO updates a 96-step price vector once a day from aggregate load only | Linear prices; bills protected only by a soft aggregate penalty and an empirical 9.36% saving |
| Cianchi, Rahimi Baghbadorani, Sanjab & Grammatico, [arXiv 2605.00588](https://arxiv.org/abs/2605.00588) (2026) | A learned Stackelberg tariff with a learned user response | Converges only to a stationary point of a smoothed revenue objective; no proximal term, fixed charge or IR |
| Nespoli, Salani & Medici, [arXiv 1806.01072](https://arxiv.org/abs/1806.01072) (2018 preprint) | IR for prosumers, enforced by capping multipliers | IR only in expectation, and the cap can break the coupling constraints. The claim that their forward–backward step *is* our proximal bill was **refuted** 1–2: it is an algorithm step, not a posted bill. |
| Chen, Jiang & So, [arXiv 2510.07759](https://arxiv.org/abs/2510.07759) (WINE 2025) | Nesterov/FISTA acceleration of equilibrium price search on a smoothed Fisher-market dual | No proximal term around the previous allocation |

- **Consequences.**
  - "Repeated posted prices reach the social optimum with black-box prosumers" is **known** in its linear-price form.
  - FISTA price search (§6.1) is new only in its application.
- **Still not found.** No paper closer than COUP (Dalkilic et al.) or Grammatikos et al. turned up. None of the following appeared:
  - the personal bill $\lambda^\top y+\frac c2\lVert y-Q_i^{\text{prev}}\rVert^2+w_i$ with an exactly bill-neutral $w_i$;
  - IR in every round together with monotone ISO profit;
  - the proximal-point reading for black-box prosumers;
  - learning $c$ with these guarantees.

**Full-text check (2026-12-16).** All five 2025–26 papers above (Li et al.; Yu et al.; Cianchi et al.; Chen, Jiang & So; Nespoli et al.) were read to the end in the arXiv HTML.
- None has a bill with a proximal term around the user's previous usage, a fixed charge tied to past usage, per-round IR, or monotone operator profit.
  - Li et al. prove asymptotic stability only.
  - Yu et al. prove almost-sure convergence to stationarity with no rate. Their 9.36% saving is an observation, not a guarantee.
  - Cianchi et al. learn the follower model with trust-region safeguards, a loose analogue of #9.
  - Chen, Jiang & So run Nesterov on an entropy-smoothed Fisher dual, with no proximal term around allocations: the same method class as §6.1.
  - Nespoli et al. bound IR in expectation by capping multipliers, use a past-usage cost share $\alpha_i$, and put a proximal term on the *algorithm* iterate. They give numerical convergence only.
- **Verdicts unchanged.**
- Also related: Grammatikos et al. 2026 ([arXiv 2610.18383](https://arxiv.org/abs/2610.18383)) post individualized quadratic prices with a connection fee (see d2).


## 8. Open problems

1. A rate for the inexact rounds. Convergence under summable errors is proven (Propositions C2.4 and C2.5); a rate in terms of the errors is open.
2. A tracking bound for real days (§4.5) in terms of day-to-day drift.
3. Strategic prosumers (§4.6): bound the gain from distorting early reports.
4. ~~Combining with E3: certify each round's reliability before posting it ("certified Pareto rounds").~~ Done in E4 ([../e4_certified_rounds/THEORY.md](../e4_certified_rounds/THEORY.md)), for billed days with lagged prices.

## Reproduce

```
python -m research.e2_pareto_tariffs.rounds --quick                # under a minute
python -m research.e2_pareto_tariffs.rounds                        # about 5 minutes
python -m research.e2_pareto_tariffs.rounds --quick --price bids   # about 1 minute
python -m research.e2_pareto_tariffs.rounds --price bids           # prices from bids, about 5 minutes
python -m pytest research/e2_pareto_tariffs -q
sbatch research/e2_pareto_tariffs/slurm/bids.sbatch                # 5 seeds x 2 status quos
```

## References

- Auer, Cesa-Bianchi, Freund & Schapire (2002). The nonstochastic multiarmed bandit problem. *SIAM J. Computing*.
- Beck & Teboulle (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM J. Imaging Sciences*.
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
