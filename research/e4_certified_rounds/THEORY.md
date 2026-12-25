# E4. Certified Pareto rounds (CPR): certify each tariff round before posting it

**One-line summary.** Run the bill-neutral tariff rounds of E2 on real (billed) days, with the simplest black-box price: the ISO's own marginal cost at yesterday's aggregate. Before posting a round, certify its reliability with the revealed-preference sets of E3 and choose the largest step that the certificate allows. Then:
- no prosumer is ever worse off;
- the ISO's profit changes by an exact, observable amount;
- the expected unserved energy never exceeds the ISO's limit (or the status quo's, if that is higher);
- the rounds are a proximal subgradient method, with a convergence bound that couples the welfare gap with the ISO's profit.

The ISO never needs the prosumers' device models.

Code: [cpr.py](cpr.py), [test_certified_rounds.py](test_certified_rounds.py), [summarize_slurm.py](summarize_slurm.py). Results: [results/cpr_full_seed0.md](results/cpr_full_seed0.md), [results/cpr_full_seed1_main.md](results/cpr_full_seed1_main.md), [results/cpr_full_seed2_main.md](results/cpr_full_seed2_main.md). Built on [../e2_pareto_tariffs/THEORY.md](../e2_pareto_tariffs/THEORY.md) (the rounds) and [../e3_rp_certificate/THEORY.md](../e3_rp_certificate/THEORY.md) (the sets).

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

---

## 1. Why certify

In E2 each round posts the *equilibrium* price, which the ISO finds from non-binding bids before the day starts. On billed days there are no bids: the ISO sees a round's response only after it has happened. The natural black-box price is then yesterday's marginal cost (Gan, Topcu & Low 2013). With that lagged price, every prosumer reacts to the same stale signal.
- With a small curvature, they move together and create a new peak (herding).
- With a large curvature, rounds are safe but slow.

E2 §4.4 could protect the ISO only for a smooth cost $G$, which a merit-order cost is not. CPR settles the curvature round by round with a certificate.

## 2. Setting and notation

A day has $T = 48$ half-hour intervals. Every vector has one entry per interval. Capital letters are matrices and lowercase letters are vectors: $Q_i$ is row $i$ of $Q$ (the usage of prosumer $i$), and $q_t$ is entry $t$ of $q$.

| Symbol | Meaning | Units |
|---|---|---|
| $i = 1,\dots,N$ | prosumer | – |
| $k = 0, 1, 2, \dots$ | round = billed day; round 0 is the status quo | – |
| $Q_i^k$, $q^k = b + \sum_i Q_i^k$ | usage of prosumer $i$ and aggregate load in round $k$ | kWh per interval |
| $Q$, $Q^k$ | all prosumers' usage, one row $Q_i$ per prosumer (in round $k$) | kWh per interval |
| $y$, $x$, $q$ | a generic usage and battery schedule of one prosumer, and a generic aggregate load | kWh per interval |
| $\Delta Q_i$, $\Delta q$ | change of $Q_i$ and of $q$ from round $k-1$ to round $k$ | kWh per interval |
| $b$ | inflexible base load | kWh per interval |
| $D_i$ | net load of prosumer $i$ (consumption minus PV) | kWh per interval |
| $X_i = Q_i - D_i$, $X_i^k$ | battery schedule (grid side; charging positive), in round $k$ | kWh per interval |
| $h_i(x)$ | private device cost (wear; $+\infty$ if infeasible). Unknown to the ISO. | money |
| $f_i(y) = h_i(y - D_i)$ | the same cost as a function of usage | money |
| $G(q)$ | ISO's expected cost of serving $q$: merit-order generation cost plus VoLL times unserved energy, averaged over capacity scenarios; negative load is spilled for free | money |
| $g(q) \in \partial G(q)$ | the expected merit-order price at $q$: a subgradient of $G$ | money per kWh |
| $W(Q) = G\big(b + \sum_i Q_i\big) + \sum_i f_i(Q_i)$, $\ W^\star = \min W$ | social cost and its minimum | money |
| $Q^\star$ | a minimizer of $W$ | kWh per interval |
| $c_k > 0$; $\alpha_k$ | curvature posted in round $k$; step size $\alpha_k = 1/c_k$ for a posted round, $0$ for a hold | money per kWh$^2$; kWh$^2$ per money |
| $\text{bill}_i^k$, $u_i^k$, $\Pi^k$ | bill, total cost $u_i^k = \text{bill}_i^k(Q_i^k) + f_i(Q_i^k)$, ISO profit, as in E2 | money |
| $\Lambda_i^k = \nabla \text{bill}_i^k(Q_i^k)$ | effective marginal price that prosumer $i$ faced in round $k$ | money per kWh |
| $K_{s,t}$ | available capacity in scenario $s$, interval $t$ | kWh |
| $\text{EUE}(q) = \operatorname{mean}_s \sum_t (q_t - K_{s,t})^+$ | expected unserved energy under the ISO's capacity scenarios | kWh per day |
| $\bar\epsilon$ | the ISO's reliability limit | kWh per day |
| $\lVert x\rVert$ | Euclidean norm; for the usage matrix $\lVert Q\rVert^2 = \sum_i \lVert Q_i\rVert^2$ | units of $x$ |
| $w_i^k$ | fixed charge of round $k$ (makes the tariff bill-neutral) | money |
| $\Lambda'(x)$, $A_i'$ | marginal price of the candidate tariff at schedule $x$, and its value at $x = 0$ for prosumer $i$ | money per kWh |
| $\mathcal{R}_i^k(c)$, $\bar q^k(c)$ | identified set and certified upper load for candidate curvature $c$ in round $k$ | kWh per interval |
| $\Delta\Lambda_i$, $S_i$ | change of the marginal price at prosumer $i$'s last schedule, and the sum of its two Afriat slacks (Theorem CPR.1(s)) | money per kWh; money |
| $\mathcal D_G$, $\mathcal D_t$, $\bar{\mathcal D}_k$ | Bregman divergence of $G$, its part in interval $t$, and its certified bound | money |
| $\underline q_t$ | certified lower aggregate load in interval $t$ | kWh |
| $\Gamma(Q)$, $P$, $\Delta$ | matrices used in the proof of (c): subgradient of the aggregate cost (every row $g(q)$), a subgradient of the device costs, and $Q^k - Q^{k-1}$ | money per kWh; money per kWh; kWh |
| $\mu$, $\nu$ | the two scalar coefficients of the closed form in the proof of (s) | money per kWh; money$^{1/2}$ |

**The round.** Round $k \ge 1$ posts, to every prosumer, the bill-neutral tariff of E2 with the *lagged* price $g^{k-1} = g(q^{k-1})$:

$$\text{bill}_i^k(y) = g^{k-1\top} y + \frac{c_k}{2}\big\lVert y - Q_i^{k-1}\big\rVert^2 + w_i^k, \qquad w_i^k = \text{bill}_i^{k-1}\big(Q_i^{k-1}\big) - g^{k-1\top} Q_i^{k-1}.$$

In device space its marginal price is $\Lambda'(x) = g^{k-1} + c\,(x - X_i^{k-1})$, i.e. $A_i' = g^{k-1} - c\, X_i^{k-1}$ in the notation of E3.

**The certificate.** From the logged pairs $\{(X_i^j, \Lambda_i^j)\}_{j < k}$ of each prosumer, E3 gives the identified set $\mathcal{R}_i^k(c)$: every schedule that some convex device cost consistent with the logs would choose under the candidate tariff. Let

$$\bar q_t^k(c) = b_t + \sum_i \Big(D_{i,t} + \max_{x \in \mathcal{R}_i^k(c)} x_t\Big)$$

be the certified upper load. The candidate $c$ is *certified* if $\text{EUE}\big(\bar q^k(c)\big) \le \bar\epsilon$.

**CPR, round $k$.**
1. Compute $g^{k-1}$, the ISO's own marginal cost at yesterday's aggregate.
2. Test candidate curvatures in increasing order: a grid, then the closed-form $\bar c_k$ of Theorem CPR.1(s).
3. Post the first certified one. If none is certified, *hold*: repost yesterday's tariff.
4. Log each prosumer's new pair $\big(X_i^k, \Lambda_i^k\big)$, with $\Lambda_i^k = g^{k-1} + c_k\,(Q_i^k - Q_i^{k-1})$.

Each certificate needs only the posted tariffs and the meter readings (E3).

**Assumptions.**

| Label | Statement |
|---|---|
| (B1) | Stationarity: $h_i$, $D_i$, $G$, $b$ and the capacity scenarios are the same every day, and a tariff posted twice gets the same response. The latter holds automatically when the best response is unique, as it is for every $c > 0$; for the status quo it is a deterministic tie-break. |
| (B2) | $G$ is convex and finite. Each $h_i$ is proper, closed and convex with a bounded domain (battery limits), so $W$ has a minimizer. |
| (B3) | Best response: $Q_i^k \in \arg\min_y \text{bill}_i^k(y) + f_i(y)$. |
| (B4) | Bills are differentiable at the response (buy price = sell price), so $\Lambda_i^k$ is well defined. |
| (B5) | Only for the "storage" sets: the ISO knows each prosumer's net load $D_i$ and its battery's nameplate power ratings, and the battery ends the day with at least its initial charge. Round-trip efficiency $\le 1$ then gives $\sum_t x_t \ge 0$ (E3, §2). The experiment uses the true $D_i$. With estimated net loads, E3's Proposition C3.5 gives sound sets (open problem 3). |

The revealed-preference-only sets need nothing beyond the meter and the posted tariffs. Under (B1), every Afriat row depends on usage only through differences $Q_i^l - Q_i^j = X_i^l - X_i^j$, and $\bar q$ is a sum of usages, so $D_i$ cancels. Only the storage rows place a box in device space, and that needs $D_i$.

## 3. Main result

**Theorem CPR.1.**

**(a) Individual rationality.** Under (B1) and (B3): $u_i^k \le u_i^{k-1}$ for every $i$ and every round, posted or held. With (B2) as well, a posted round gives the strict form
$$u_i^k \;\le\; u_i^{k-1} - \frac{c_k}{2}\big\lVert Q_i^k - Q_i^{k-1}\big\rVert^2 .$$

**(b) Exact ISO profit.** Under (B1) and convex $G$, for *any* usage profiles (best responses or not):
$$\Pi^k - \Pi^{k-1} \;=\; \frac{c_k}{2}\sum_i \big\lVert Q_i^k - Q_i^{k-1}\big\rVert^2 \;-\; \mathcal D_G\big(q^k, q^{k-1}\big),$$
where $\mathcal D_G(q', q) = G(q') - G(q) - g(q)^\top(q' - q)$ is the Bregman divergence of $G$ at the posted price. It satisfies
$$0 \;\le\; \mathcal D_G\big(q^k, q^{k-1}\big) \;\le\; \big(g^k - g^{k-1}\big)^\top\big(q^k - q^{k-1}\big).$$
So the ISO loses money in a round only when the aggregate crosses kinks of the merit order, and the curvature revenue offsets that loss. A held round changes nothing.

**(r) Reliability.** Under (B1)–(B4) (and (B5) when the storage sets are used), every posted round satisfies
$$\text{EUE}(q^k) \;\le\; \text{EUE}\big(\bar q^k(c_k)\big) \;\le\; \bar\epsilon .$$
Hence $\text{EUE}(q^k) \le \max\big(\bar\epsilon, \text{EUE}(q^0)\big)$ for every $k$.

**(s) No stalling.** Let $m_k = \bar\epsilon - \text{EUE}(q^{k-1}) > 0$. Let $\Delta\Lambda_i = g^{k-1} - \Lambda_i^{k-1}$ (money per kWh), the change in prosumer $i$'s marginal price at its last schedule, and $S_i$ the sum of the slacks of the two Afriat rows between its last pair and the new one (money; $S_i = 2\epsilon_i$ with exact data). Every $c$ with
$$T \sum_i \Big(\frac{\lVert \Delta\Lambda_i\rVert}{c} + \sqrt{\frac{S_i}{c}}\Big) \;\le\; m_k$$
is certified. The smallest such $c$ is $\bar c_k$, in closed form. So CPR holds only when $\text{EUE}(q^{k-1}) \ge \bar\epsilon$.

**(c) Convergence.** Under (B1)–(B3), for every minimizer $Q^\star$ and every $k$:
$$\sum_{j \le k} \alpha_j \Big[\, W(Q^j) - W^\star \;+\; \big(\Pi^j - \Pi^{j-1}\big) \Big] \;\le\; \tfrac12\big\lVert Q^0 - Q^\star\big\rVert^2 - \tfrac12\big\lVert Q^k - Q^\star\big\rVert^2 .$$
Consequently, over the posted rounds,
$$\min_{j \le k} W(Q^j) - W^\star \;\le\; \frac{\tfrac12\lVert Q^0 - Q^\star\rVert^2 - \sum_{j\le k}\alpha_j\big(\Pi^j - \Pi^{j-1}\big)}{\sum_{j \le k}\alpha_j} \;\le\; \frac{\lVert Q^0 - Q^\star\rVert^2 + L^2\sum_{j\le k}\alpha_j^2}{2\sum_{j \le k}\alpha_j},$$
with $L = \text{VoLL}\cdot\sqrt{NT}$ (money per kWh).

The middle bound is computable after the fact, except for the unknown distance $\lVert Q^0 - Q^\star\rVert$. Two readings:
- **The ISO never loses money.** If $\Pi^j \ge \Pi^{j-1}$ in every round, the welfare gap obeys Güler's proximal-point rate $\lVert Q^0 - Q^\star\rVert^2 / (2\sum_j \alpha_j)$. This holds without equilibrium prices.
- **The ISO's losses are what slows convergence.** Its step-weighted losses enter the bound one for one.

*Proof of (a).* As in E2, C2.1(a): repeating last round's usage $Q_i^{k-1}$ costs exactly $\text{bill}_i^{k-1}(Q_i^{k-1}) + f_i(Q_i^{k-1}) = u_i^{k-1}$, by bill neutrality and (B1). For the strict form, $\text{bill}_i^k + f_i$ is $c_k$-strongly convex. So its minimizer $Q_i^k$ satisfies $F(y) \ge F(Q_i^k) + \frac{c_k}{2}\lVert y - Q_i^k\rVert^2$ for every $y$; take $y = Q_i^{k-1}$. A hold reposts the same tariff, which gets the same response by (B1), so $u_i^k = u_i^{k-1}$. $\blacksquare$

*Proof of (b).*
1. **Revenue.** By the choice of $w_i^k$, $\text{bill}_i^k(Q_i^k) - \text{bill}_i^{k-1}(Q_i^{k-1}) = g^{k-1\top}\Delta Q_i + \frac{c_k}{2}\lVert\Delta Q_i\rVert^2$, with $\Delta Q_i = Q_i^k - Q_i^{k-1}$. Summing over $i$ gives $g^{k-1\top}\Delta q + \frac{c_k}{2}\sum_i\lVert\Delta Q_i\rVert^2$. This needs no optimality.
2. **Cost.** $G(q^k) - G(q^{k-1}) = g^{k-1\top}\Delta q + \mathcal D_G(q^k, q^{k-1})$, which is the definition of $\mathcal D_G$. The base-load revenue is the same every day.
3. **Bounds on $\mathcal D_G$.** $\mathcal D_G \ge 0$ is the subgradient inequality at $q^{k-1}$. For any $g^k \in \partial G(q^k)$, the subgradient inequality at $q^k$ gives $G(q^{k-1}) \ge G(q^k) - g^{k\top}\Delta q$, hence $\mathcal D_G \le (g^k - g^{k-1})^\top \Delta q$. $\blacksquare$

*Proof of (r).*
1. By (B1) and (B3), the true device cost $h_i$ explains every logged pair: each $X_i^j$ was optimal under its tariff, so $-\Lambda_i^j \in \partial h_i(X_i^j)$ (B4).
2. The true response to the candidate tariff is optimal for that same $h_i$. By Theorem C3.1(ii) of E3, $X_i^k \in \mathcal{R}_i^k(c_k)$. With (B5), the structure rows hold for the true schedule too.
3. The numerical slack only enlarges the set.
4. So $q^k_t \le \bar q^k_t(c_k)$ in every interval. $\text{EUE}$ is non-decreasing in every interval's load, so $\text{EUE}(q^k) \le \text{EUE}(\bar q^k) \le \bar\epsilon$.
5. A hold gives $q^k = q^{k-1}$ by (B1). Induction gives the second claim. $\blacksquare$

*Proof of (s).*
1. **Ball of the last pair.** By Proposition C3.2 of E3, applied to the last logged pair, $\mathcal{R}_i^k(c)$ lies in the ball with centre $X_i^{k-1} - \Delta\Lambda_i/(2c)$ and radius $\sqrt{\lVert \Delta\Lambda_i\rVert^2/(4c^2) + S_i/c}$. Here $\Delta\Lambda_i = \Lambda'(X_i^{k-1}) - \Lambda_i^{k-1} = g^{k-1} - \Lambda_i^{k-1}$, which does not depend on $c$.
2. **Upper ends.** Every upper end therefore satisfies
   $$\max_{\mathcal{R}_i^k(c)} x_t \;\le\; X^{k-1}_{i,t} + \frac{\lVert \Delta\Lambda_i\rVert}{2c} + \sqrt{\frac{\lVert \Delta\Lambda_i\rVert^2}{4c^2} + \frac{S_i}{c}} \;\le\; X^{k-1}_{i,t} + \frac{\lVert \Delta\Lambda_i\rVert}{c} + \sqrt{\frac{S_i}{c}}.$$
3. **EUE.** Each term $(z - K_{s,t})^+$ in a scalar load $z$ is non-decreasing and 1-Lipschitz, so $\text{EUE}(\bar q) \le \text{EUE}(q^{k-1}) + \sum_t \big(\bar q_t - q^{k-1}_t\big)^+$. With step 2 this is at most $\text{EUE}(q^{k-1}) + T\sum_i\big(\lVert \Delta\Lambda_i\rVert/c + \sqrt{S_i/c}\big) \le \bar\epsilon$.
4. **Closed form.** The left side of the condition decreases in $c$. With $\tau = 1/\sqrt c$ it reads $\mu\tau^2 + \nu\tau \le m_k$, where $\mu = T\sum_i\lVert \Delta\Lambda_i\rVert$ and $\nu = T\sum_i \sqrt{S_i}$. Hence $\bar c_k = \big(2\mu / (\sqrt{\nu^2 + 4 \mu m_k} - \nu)\big)^2$. $\blacksquare$

*Proof of (c).* The variable is the usage matrix $Q$ (rows $Q_i$). For two such matrices write $\langle A, B\rangle = \sum_i A_i^\top B_i$, so that $\lVert Q\rVert^2 = \langle Q, Q\rangle$. Write $W = \varphi + \psi$, where:
- $\varphi(Q) = G\big(b + \sum_i Q_i\big)$ is convex, with subgradient the matrix $\Gamma(Q)$ whose every row is $g(q)$;
- $\psi(Q) = \sum_i f_i(Q_i)$.

Fix a posted round $k$ with step $\alpha = 1/c_k$, and write $\Gamma^{k-1} = \Gamma(Q^{k-1})$, $\Delta = Q^k - Q^{k-1}$.
1. **Each round is a proximal subgradient step.** By (B3), (B4) and the sum rule, $0 \in \partial f_i(Q_i^k) + g^{k-1} + c_k\big(Q_i^k - Q_i^{k-1}\big)$ for every $i$. That is, $Q^k = \arg\min_Q\ \psi(Q) + \langle\Gamma^{k-1}, Q\rangle + \frac{1}{2\alpha}\lVert Q - Q^{k-1}\rVert^2$, and $P := -\Gamma^{k-1} - \Delta/\alpha \in \partial\psi(Q^k)$.
2. **The $\psi$ part.** The subgradient inequality gives $\psi(Q^k) - \psi(Q^\star) \le \langle\Gamma^{k-1}, Q^\star - Q^k\rangle + \frac1\alpha\langle\Delta, Q^\star - Q^k\rangle$.
3. **The $\varphi$ part.** By the definition of $\mathcal D_G$, $\varphi(Q^k) = \varphi(Q^{k-1}) + \langle\Gamma^{k-1}, \Delta\rangle + \mathcal D_G(q^k, q^{k-1})$. The Bregman divergence of $\varphi$ equals that of $G$ on the aggregates, because $\langle\Gamma^{k-1}, \Delta\rangle = g^{k-1\top}\Delta q$. Convexity at $Q^{k-1}$ gives $\varphi(Q^\star) \ge \varphi(Q^{k-1}) + \langle\Gamma^{k-1}, Q^\star - Q^{k-1}\rangle$. Hence $\varphi(Q^k) - \varphi(Q^\star) \le \langle\Gamma^{k-1}, Q^k - Q^\star\rangle + \mathcal D_G$.
4. **Combine.** Adding steps 2 and 3, the $\Gamma^{k-1}$ terms cancel:
   $$W(Q^k) - W^\star \;\le\; \mathcal D_G + \tfrac1\alpha \langle\Delta, Q^\star - Q^k\rangle \;=\; \mathcal D_G + \tfrac{1}{2\alpha}\Big(\lVert Q^{k-1} - Q^\star\rVert^2 - \lVert Q^k - Q^\star\rVert^2 - \lVert\Delta\rVert^2\Big).$$
5. **The ISO's profit appears.** By (b), $\alpha \mathcal D_G - \tfrac12\lVert\Delta\rVert^2 = -\alpha\big(\Pi^k - \Pi^{k-1}\big)$. Multiplying step 4 by $\alpha$ therefore gives
   $$\alpha_k\big[W(Q^k) - W^\star + \Pi^k - \Pi^{k-1}\big] \le \tfrac12\lVert Q^{k-1} - Q^\star\rVert^2 - \tfrac12\lVert Q^k - Q^\star\rVert^2 .$$
   A held round makes both sides zero.
6. **Sum over rounds.** The right side telescopes. Since $W(Q^j) \ge W^\star$, the minimum over posted rounds is at most the $\alpha$-weighted average, which gives the middle bound.
7. **The last bound.** By (b), $\mathcal D_G \le (g^k - g^{k-1})^\top\Delta q$. Every expected merit-order price lies in $[0, \text{VoLL}]^T$, so $\lVert g^k - g^{k-1}\rVert \le \text{VoLL}\sqrt T$. Also $\lVert \Delta q\rVert \le \sqrt N\lVert\Delta\rVert$ by Cauchy–Schwarz. So $\alpha \mathcal D_G - \tfrac12\lVert\Delta\rVert^2 \le \alpha L\lVert\Delta\rVert - \tfrac12\lVert\Delta\rVert^2 \le \tfrac12 \alpha^2L^2$. $\blacksquare$

**Corollary CPR.2 (welfare per round).** Under (B1)–(B3), a posted round satisfies $W(Q^{k-1}) - W(Q^k) \ge c_k\sum_i\lVert\Delta Q_i\rVert^2 - \mathcal D_G(q^k, q^{k-1})$.

*Proof.* Welfare split of E2 (an accounting identity): $W(Q^{k-1}) - W(Q^k) = \sum_i (u_i^{k-1} - u_i^k) + (\Pi^k - \Pi^{k-1})$. Insert (a) strict and (b). $\blacksquare$

**Corollary CPR.3 (a certified bound on the ISO's loss).** Let $[\underline q_t, \bar q_t]$ be any certified range of the aggregate in interval $t$; the ball box of E3 suffices. Write $\mathcal D_t(z) = G_t(z) - G_t(q_t^{k-1}) - g_t^{k-1}(z - q_t^{k-1})$. Then before posting, the ISO knows
$$\Pi^{k-1} - \Pi^k \;\le\; \mathcal D_G(q^k, q^{k-1}) \;\le\; \bar{\mathcal D}_k := \sum_t \max\big(\mathcal D_t(\underline q_t),\, \mathcal D_t(\bar q_t)\big).$$
With (c), $\min_{j\le k} W(Q^j) - W^\star \le \big(\tfrac12\lVert Q^0 - Q^\star\rVert^2 + \sum_j\alpha_j\bar{\mathcal D}_j\big)/\sum_j\alpha_j$ is then certified before any round is posted.

*Proof.* $G$ is separable over intervals: dispatch has no inter-temporal constraints, so $G = \sum_t G_t$. Each $\mathcal D_t$ is convex with $\mathcal D_t(q^{k-1}_t) = 0$, so on an interval its maximum sits at an end. The true $q^k_t$ lies in $[\underline q_t, \bar q_t]$ by (r). $\blacksquare$

**Proposition CPR.4 (one log certifies no improvement).** Suppose a prosumer's history is a single pair $(X^0, \Lambda^0)$; for example, only the status-quo day has been logged. Then, for every candidate tariff with $c > 0$, $X^0 \in \mathcal{R}(c)$. Consequently $\bar q^1(c) \ge q^0$ in every interval and $\text{EUE}(\bar q^1(c)) \ge \text{EUE}(q^0)$ for every $c$. From an unreliable status quo ($\text{EUE}(q^0) > \bar\epsilon$), no first round is ever certified, and CPR holds forever.

*Proof.* With one logged pair, the Afriat system has two rows. They are feasible in $(\varphi^0, \varphi)$ exactly when $(\Lambda'(x) - \Lambda^0)^\top(x - X^0) \le S$, with $S \ge 0$ the sum of their slacks. At $x = X^0$ the left side is $0$. The structure rows of (B5) hold at $X^0$, because it is a feasible schedule. So $X^0 \in \mathcal{R}(c)$, and the upper ends are at least $X^0$. Summing over prosumers gives $\bar q^1 \ge q^0$, and EUE is non-decreasing. $\blacksquare$

**What the certificate can and cannot do.**
- *Non-deterioration, not improvement.* By the ball geometry, the last pair's ball reaches above $X^{k-1}$ in every interval unless the price change $\Delta\Lambda_i$ is concentrated in that interval. So certificates bound how much EUE can *rise*. They certify a fall only when older logs cut the ball. A useful limit needs a margin above the current EUE, and recovering from an unreliable status quo needs either uncertified steps or other data (Proposition CPR.4).
- *Scaling with $N$.* The certified per-interval worst case adds every prosumer's worst move, and that coherent worst case is jointly feasible (E3, C3.1(iii)). So the certified curvature grows linearly with the number of prosumers, like the smooth-case condition $c \ge NL$ of E2 §4.4. Herding is exactly this coherent move, so the certificate is pessimistic in the right direction.

## 4. Numerical check (E4)

**Setup** ([cpr.py](cpr.py); same market as E2).
- One synthetic day repeated, with 40 prosumers holding 30% of the energy.
  - 35 of them have batteries: up to 13.5 kWh, at most 2.5 kWh per interval, wear 0.01 per kWh of throughput.
  - 12 capacity-outage scenarios; VoLL 10 per kWh.
- 30 billed rounds from two status quos: flat (EUE 4.61 kWh per day) and time-of-use (EUE 121.74, from herding).
- Limit $\bar\epsilon$ = status-quo EUE + 1 kWh per day.
- Candidate curvatures $\{0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000\}$, then $\bar c_k$.
- Sets use revealed preference plus storage (B5).

**Rules compared.**
- **cpr-ball:** certificate from the monotonicity balls only (E3, Proposition C3.2): closed form, no solver.
- **cpr-exact:** the exact second-order cone programs on the intervals that could shed.
- **fixed $c$:** uncertified rounds at a constant curvature.
- **oracle:** a hindsight benchmark that simulates every grid curvature with the *true* device models and picks the smallest one meeting the limit.
- **oracle-w:** the same, but picks the curvature with the lowest realized social cost. Not implementable.

Full table: [results/cpr_full_seed0.md](results/cpr_full_seed0.md) (seed 0, 420 s).

**Theory checks, all 16 runs.** Every quantity below has the predicted sign or bound.

| Check | Theory | Worst case |
|---|---|---|
| Largest rise in a prosumer's cost, (a) | $\le 0$ | $7.3\times10^{-12}$ (round-off) |
| Profit identity, (b) | exact | error $4.4\times10^{-11}$ |
| True responses inside the certified ranges, (r) | always | 100% of prosumers, every posted round |
| Realized EUE $\le$ certified bound, (r) | always | holds |
| Realized ISO loss $\le$ certified loss $\bar{\mathcal D}_k$, Cor. CPR.3 | always | holds (median ratio 0.04–0.16 for CPR) |
| Convergence inequality, (c) | always | holds in every round |

**Results**, seed 0. The gap is $W - W^\star$ in money per day. The planner's $W^\star = 131.25$.

| status quo | rule | max EUE (limit) | rounds over the limit | final gap (start) | prosumers' gain | ISO's gain |
|---|---|---|---|---|---|---|
| flat | **CPR** (ball = exact) | 3.75 (5.61) | 0 | 2.78 (108.57) | 131.3 | −25.5 |
| flat | fixed $c = 0.1$ | 147.18 | 30 | 1524.92 | 136584 | −138001 |
| flat | fixed $c = 1$ | 1.29 | 0 | 0.38 | 669.4 | −561.2 |
| flat | fixed $c = 10$ | 0 | 0 | 13.70 | 69.5 | 25.4 |
| flat | oracle-w (hindsight) | 0 | 0 | 0.39 | 200.2 | −92.0 |
| TOU | **CPR** (ball = exact) | 117.58 (122.74) | 0 | 3.18 (1310.18) | 958.3 | **348.7** |
| TOU | fixed $c = 0.1$ | 182.35 | 29 | 1896.64 | 196564 | −197150 |
| TOU | fixed $c = 1$ | 70.63 | 0 | 426.51 (oscillates) | 65044 | −64160 |
| TOU | fixed $c = 10$ | 10.28 | 0 | 24.01 | 747.6 | 538.6 |
| TOU | oracle-w (hindsight) | 6.12 | 0 | 0.81 | 2413.2 | −1103.9 |

**What the experiment shows.**
1. **Lagged prices without a certificate are dangerous.**
   - At $c = 0.1$ every prosumer reacts to the same stale price, and the load herds into new peaks. The limit was exceeded in 29–30 of 30 rounds (EUE up to 182 kWh per day).
   - The ISO loses $1.4$–$2.0\times10^5$, exactly as (b) accounts: a large Bregman term against a small curvature revenue.
   - At $c = 1$ the rounds stay reliable, but the ISO pays for the prosumers' gains, and from TOU the aggregate oscillates.
2. **CPR picks a step-size schedule by itself.**
   - From TOU it posts $c = 300, 300, 100, 100, 100, 30, 30, 10, 3, 1, 1, 0.3, \dots$: large curvature while the logs are uninformative and reliability is tight, then smaller as both improve.
   - EUE falls in every round: 121.7 at the status quo, 76.2 at round 5, 9.0 at round 7, and 0 from round 10. The gap falls below 1% of its starting value in 12 rounds.
   - Both sides gain: prosumers 958, the ISO 349. The ISO earned 510 in the first 8 rounds, while large curvatures dissolved the herding peak, and lost 162 over the last 22, at most 25.2 in any one. No fixed curvature does as well on both counts: $c = 10$ is reliable and profitable but still at gap 24 after 30 rounds, and $c = 1$ oscillates.
   - From flat, EUE reaches 0 in round 4 and CPR closes 97.4% of the gap. The ISO's net result is −25.5: it lost money in 22 rounds, at most 9.8 in any one, always within the certified $\bar{\mathcal D}_k$.
   - Near the optimum the lagged price limits accuracy. From flat the gap hovers between 1.3 and 2.8 after round 10 (6.5 in the one round at $c = 0.1$), because a round can raise $W$ by up to $\mathcal D_G$ (Corollary CPR.2). The certificate controls reliability, not welfare.
3. **The convergence bound (c) is informative, and the ISO's profit is what it measures.**
   - At round 30 the after-the-fact bound $\big(\tfrac12\lVert Q^0 - Q^\star\rVert^2 - \sum_j\alpha_j\Delta\Pi^j\big)/\sum_j\alpha_j$ is 9.15 from flat and 17.8 from TOU. The best gaps are 1.31 and 2.37.
   - For uncertified $c = 0.1$ the same bound is 4602 and 6575: the ISO's losses enter one for one.
4. **The closed-form ball certificate is all CPR needs.**
   - On the candidates whose ball bound failed, the exact cone programs lowered the certified EUE by a median 0.25% from flat and 0% from TOU (at most 38%). They never turned a failure into a certificate.
   - So the two rules posted identical curvatures in every round. The cone programs cost 85,000–113,000 solves per run: 91–103 s of certification, against 6–7 s for the ball rule.
5. **Certificates certify non-deterioration, not improvement.**
   - Along CPR's path the certified upper load never fell below the previous aggregate in an interval that could shed load. The minimum of $\bar q_t - q^{k-1}_t$ there was $\ge 0$, as the ball geometry of §3 predicts.
   - From TOU with an absolute limit of 5.61 kWh (below the status quo's 121.74), all 11 candidates had bounds between 121.81 and 1383. CPR held in both rounds of this short run, as Proposition CPR.4 predicts ([results/cpr_tou_absolute_seed0.md](results/cpr_tou_absolute_seed0.md)).
6. **The hindsight welfare oracle is faster** (gap below 1% in 4–5 rounds), but it needs the true device models and still costs the ISO 92–1104. It brackets what a better certificate, for example with exploration (open problem 1), could gain.

### 4.1 Other markets (seeds 1 and 2)

Same protocol on two other synthetic markets. Rules: CPR (ball), oracle-w, and fixed $c \in \{0.1, 1, 10\}$. Files: [results/cpr_full_seed1_main.md](results/cpr_full_seed1_main.md) and [results/cpr_full_seed2_main.md](results/cpr_full_seed2_main.md). Every theory check of §4 holds again: profit-identity error at most $1.2\times10^{-10}$, every true response contained, every bound respected.

| seed | status quo | CPR max EUE (limit) | rounds over the limit | gap closed by round 30 | rounds to 99% | prosumers' gain | ISO's gain |
|---|---|---|---|---|---|---|---|
| 0 | flat | 3.75 (5.61) | 0 | 97.4% | – | 131.3 | −25.5 |
| 1 | flat | 3.55 (5.21) | 0 | 99.0% | 13 | 96.0 | 13.1 |
| 2 | flat | 3.50 (5.09) | 0 | 99.8% | 11 | 111.0 | −8.0 |
| 0 | TOU | 117.58 (122.74) | 0 | 99.8% | 12 | 958.3 | 348.7 |
| 1 | TOU | 75.85 (80.49) | 0 | 99.5% | 12 | 758.9 | 129.2 |
| 2 | TOU | 64.22 (68.75) | 0 | 98.8% | 12 | 863.6 | −102.1 |

**What holds across markets, and what does not.**
- **Holds in all 6 runs.**
  - CPR never exceeds its limit.
  - CPR closes 97–99.8% of the welfare gap, reaching 99% in 11–13 rounds in 5 of the 6 runs.
  - Its curvature schedule has the same shape everywhere: 100–300 first, then down to 0.03–0.3.
  - Uncertified $c = 0.1$ exceeds the limit in 29–30 of 30 rounds, and the ISO loses $1.3$–$2.0\times10^5$.
- **The ISO's net result under CPR is not always positive.** It ranges from −102 to +349; the prosumers always gain (96–958). The seed-0 statement "both sides gain" from TOU does not generalize. What CPR guarantees the ISO is Corollary CPR.3: every round's loss is bounded in advance.
- **Fixed $c = 10$ is reliable and profitable for the ISO in all 6 runs, but slow:** it closes 82–98% of the gap in 30 rounds.
- **Near the optimum the lagged price oscillates.** From TOU on seed 2, the best gap was 0.56 but the final one 9.58. CPR's last rounds alternate between $c = 0.1$ and $1$.

The SLURM job [slurm/cpr.sbatch](slurm/cpr.sbatch) repeats every rule on seeds 0–4 with margins of 0.25, 1 and 4 kWh. [summarize_slurm.py](summarize_slurm.py) collects the 30 result files into one table and lists any failed check.

## 5. Literature and novelty

| Work | What it has | What it lacks for CPR |
|---|---|---|
| Gan, Topcu & Low 2013 | Lagged marginal-cost price plus a proximal term around the agent's own previous profile; convergence for smooth costs | Bills, so no individual rationality or ISO-profit accounting; nonsmooth costs; reliability certificates |
| Duchi & Singer 2009 (FOBOS); Beck 2017, Ch. 9–10 | Proximal subgradient (forward–backward) methods and their $O(\sum\alpha^2/\sum\alpha)$ rates | The market reading: the step-size-weighted error equals the ISO's profit loss (step 5 of (c)) |
| E2 (this repository) | Bill-neutral rounds with equilibrium prices from bids | Rounds without bids, on billed days |
| E3 (this repository); Varian 1982; Blundell, Browning & Crawford 2008 | Revealed-preference identified sets | Their use as a per-round safety certificate inside an iterative mechanism |
| SafeOpt (Sui et al. 2015); safe policy improvement (Laroche et al. 2019) | Safe exploration with certified models | Non-parametric revealed-preference models; markets |

**Verdict.**
- **New as a combination:**
  - per-round reliability certificates for black-box prosumers inside a bill-neutral tariff sequence;
  - the exact profit identity (b) with the merit-order Bregman divergence;
  - the convergence inequality (c), which couples the welfare gap with the ISO's profit;
  - the single-log impossibility (Proposition CPR.4).
- **Known:** the proximal subgradient rate itself (FOBOS) and the revealed-preference machinery.

**Second audit (2026-12-16).** This was a web search with 3-vote checks, run on Sonnet. Verdict: **partially new.** It leans new for the profit identity (b) and the certified rounds, with low–medium confidence.
- **Must cite as the undamped baseline:** Thomas & Tesfatsion, "Braided Cobwebs: Cautionary Tales for Dynamic Pricing in Retail Electric Power Markets", *IEEE Trans. Power Syst.* ([preprint](https://faculty.sites.iastate.edu/tesfatsi/archive/tesfatsi/BraidedCobwebs.ThomasTesfatsion.PreprintIEEETPWRS.pdf); volume and year, believed to be 33(6) 2018, not verified).
  - Their setting is exactly our lagged-price loop without a proximal term. The utility bids yesterday's load, the wholesale price is $a+2b\cdot$load, customers pay $(1+m)$ times it, and demand is linear with slope $d$.
  - Their Prop. 2: the loop converges iff $b<d/(1+m)$, cycles with period 2 at equality, and diverges otherwise.
  - So the instability of lagged marginal-cost prices is **known**. Our contribution is the damping that fixes it with guarantees.
- **Still not found:**
  - proximal, bill-neutral damping;
  - the exact Bregman profit identity;
  - the inequality (c) coupling the welfare gap and profit;
  - per-round revealed-preference certificates.

## 6. Open problems

1. **Exploration.** Probing rounds whose effective prices bracket the next candidate would let older logs cut the latest ball (E3, Proposition C3.3), certifying larger steps. Which probes are optimal?
2. **Recovery** from an unreliable status quo, with a guarantee. Proposition CPR.4 rules out certificates built from the status-quo log alone.
3. **Real (non-stationary) days**, combining the device-space reference of E2 §4.5 with the noisy sets of E3 Proposition C3.5.
4. **Choosing the limit $\bar\epsilon$** to trade speed against reliability, for example as a constraint in MPAC.

## Reproduce

Run from the energy-net repo root. The times are from one desktop machine.

```
# all 8 rules, 6 rounds (about 1.5 minutes)
python -m research.e4_certified_rounds.cpr --quick
# section 4: seed 0, all 8 rules, 30 rounds (about 7 minutes)
python -m research.e4_certified_rounds.cpr --workers 4
# section 4.1: seeds 1 and 2, five rules (about 3 minutes each)
python -m research.e4_certified_rounds.cpr --seed 1 --rules cpr-ball,oracle-w,fixed:0.1,fixed:1,fixed:10 --tag full_seed1_main
python -m research.e4_certified_rounds.cpr --seed 2 --rules cpr-ball,oracle-w,fixed:0.1,fixed:1,fixed:10 --tag full_seed2_main
# Proposition CPR.4: absolute limit below the TOU status quo (seconds)
python -m research.e4_certified_rounds.cpr --status tou --rules cpr-exact --rounds 2 --limit 5.61 --tag tou_absolute_seed0
python -m pytest research/e4_certified_rounds -q
# 5 seeds x 2 status quos x 3 margins = 30 tasks
sbatch research/e4_certified_rounds/slurm/cpr.sbatch
# after the array finishes; writes results/cpr_slurm_summary.md
python -m research.e4_certified_rounds.summarize_slurm
```

## References

- Beck (2017). *First-Order Methods in Optimization*. SIAM.
- Blundell, Browning & Crawford (2008). Best nonparametric bounds on demand responses. *Econometrica*.
- Duchi & Singer (2009). Efficient online and batch learning using forward backward splitting. *Journal of Machine Learning Research*.
- Gan, Topcu & Low (2013). Optimal decentralized protocol for electric vehicle charging. *IEEE Trans. Power Systems*.
- Güler (1991). On the convergence of the proximal point algorithm for convex minimization. *SIAM J. Control and Optimization*.
- Laroche, Trichelair & Tachet des Combes (2019). Safe policy improvement with baseline bootstrapping. *ICML*.
- Sui, Gotovos, Burdick & Krause (2015). Safe exploration for optimization with Gaussian processes. *ICML*.
- Varian (1982). The nonparametric approach to demand analysis. *Econometrica*.
