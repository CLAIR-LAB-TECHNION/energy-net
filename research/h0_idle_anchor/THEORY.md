# H0. The anchored tariff: a strong baseline that needs no history

**Question.** Is the daily problem still hard when nothing repeats from day to day, that is, without assumption (B1) of the proposal?

**Answer in one line.** Mostly no. One tariff with known anchors protects every prosumer at any price. Its welfare loss is bounded by the gap between the posted price and today's realized marginal cost, plus a curvature term. It is priced from today's forecast alone.

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

Code: [core.py](core.py), [run.py](run.py), [test_idle_anchor.py](test_idle_anchor.py), and the exact grid cost [exact_outages.py](../../energy_net/market/exact_outages.py). Results: [results/summary.md](results/summary.md).

## 1. Setting

Fix **one day**. Nothing below refers to another day, so loads, outage probabilities, device costs and starting charge may all change daily.

| Symbol | Meaning | Units |
|---|---|---|
| $h_i(x)$ | prosumer $i$'s private cost of flexible schedule $x$ today, $+\infty$ if its devices cannot produce it | cu |
| $p^0\in\mathbb R^T$ | status-quo price (flat or time-of-use) | cu/kWh |
| $X_i^0$ | what prosumer $i$ would do under the status quo today: a minimizer of $p^{0\top}x+h_i(x)$ | kWh per interval |
| $Q_i^0=D_i+X_i^0$ | its status-quo usage today, called the **anchor** | kWh per interval |
| $u_i^0=p^{0\top}Q_i^0+h_i(X_i^0)$ | its total cost today under the status quo | cu |
| $u_i$ | its total cost today under the new tariff | cu |
| $\Pi$, $\Pi^0$ | ISO profit today under the new tariff and under the status quo: bills plus $p^{0\top}b$ minus $G$ | cu |
| $W(X)=G\big(b+\sum_i(D_i+X_i)\big)+\sum_ih_i(X_i)$, $W^\star$, $X^\star$ | social cost, its minimum and a minimizer | cu, cu, kWh |
| $g\in\partial G(q)$ | a marginal cost of the grid at the load that results. $G$ has kinks, so $g$ may be a set of values. Every bound holds for each choice. | cu/kWh |

**The tariff.** For any price $\lambda\in\mathbb R^T$ and curvature $c\ge0$,
$$\text{bill}_i(y)=\lambda^\top y+\tfrac c2\lVert y-Q_i^0\rVert^2+w_i,\qquad w_i=(p^0-\lambda)^\top Q_i^0 .\tag{1}$$
The fixed charge $w_i$ makes status-quo behaviour cost exactly the status-quo bill: $\text{bill}_i(Q_i^0)=p^{0\top}Q_i^0$. For a battery under a flat price, status-quo behaviour is an idle battery, so $Q_i^0=D_i$.

**Assumptions.**
- **(H1)** Prosumer $i$ picks a minimizer of $\text{bill}_i(D_i+x)+h_i(x)$ (exact and myopic, (B3) of the proposal).
- **(H2)** $G$ is convex and finite everywhere.
- **(H3)** Each $h_i$ is proper, closed and convex, and $X^\star$ exists.
- **(H4)** The ISO knows the anchor $Q_i^0$ of today. This is the strong one. For a battery it means knowing the net load $D_i$. [H3](../h3_unknown_baseline/THEORY.md) drops it.

## 2. Guarantees of one day

**Theorem H0.1.** For every price $\lambda$ and curvature $c$:

**(a) Prosumers.** Under (H1) and (H4), $u_i\le u_i^0$ for every $i$. No convexity is needed. With (H3), $u_i\le u_i^0-\frac c2\lVert X_i-X_i^0\rVert^2$.

**(b) ISO.** Under (H2) and (H4), for any responses, optimal or not, and every $g\in\partial G(q)$,
$$\Pi-\Pi^0\ \ge\ (\lambda-g)^\top\sum_i(X_i-X_i^0)+\tfrac c2\sum_i\lVert X_i-X_i^0\rVert^2 .$$

**(c) Performance.** Under (H1) to (H4), for every $g\in\partial G(q)$,
$$W(X)-W^\star\ \le\ (g-\lambda)^\top\sum_i(X_i-X_i^\star)+\tfrac c4\sum_i\lVert X_i^\star-X_i^0\rVert^2 .$$

**(d) Exact price.** Under (H1) to (H4) and $c>0$, some price satisfies $\lambda\in\partial G(q)$ at the load it produces. With it, $\Pi\ge\Pi^0$ and $W(X)-W^\star\le\frac c4\sum_i\lVert X_i^\star-X_i^0\rVert^2$, which vanishes as $c\to0$.

*Proof of (a).* The schedule $X_i^0$ is available and costs $\text{bill}_i(Q_i^0)+h_i(X_i^0)=u_i^0$ by (1). The prosumer picks a minimizer, so $u_i\le u_i^0$. With (H3) the objective is $c$-strongly convex, which gives the extra term. $\blacksquare$

*Proof of (b).* Put $\Delta_i=X_i-X_i^0$ and $q^0=b+\sum_iQ_i^0$.
1. By (1), $\text{bill}_i(Q_i)-p^{0\top}Q_i^0=\lambda^\top\Delta_i+\frac c2\lVert\Delta_i\rVert^2$. The base load pays $p^{0\top}b$ in both cases.
2. By convexity, $G(q^0)\ge G(q)+g^\top(q^0-q)$, so $G(q)-G(q^0)\le g^\top\sum_i\Delta_i$.
3. Subtract step 2 from the sum of step 1. $\blacksquare$

*Proof of (c).*
1. By (H1), (H3) and the sum rule (the bill is finite and smooth), $-\lambda-c(X_i-X_i^0)\in\partial h_i(X_i)$. So $h_i(X_i)-h_i(X_i^\star)\le\big(\lambda+c(X_i-X_i^0)\big)^\top(X_i^\star-X_i)$.
2. By (H2), $G(q)-G(q^\star)\le g^\top\sum_i(X_i-X_i^\star)$.
3. Add both. The price terms give $(g-\lambda)^\top\sum_i(X_i-X_i^\star)$.
4. With $v=X_i-X_i^0$ and $v^\star=X_i^\star-X_i^0$, the remaining term is $c\,v^\top(v^\star-v)\le\frac c4\lVert v^\star\rVert^2$, because $\lVert v-\frac12v^\star\rVert^2\ge0$. $\blacksquare$

*Proof of (d).* Minimize $W(X)+\frac c2\sum_i\lVert X_i-X_i^0\rVert^2$. A minimizer exists and is unique by strong convexity. Its optimality condition gives one $g\in\partial G(q)$ with $-g-c(X_i-X_i^0)\in\partial h_i(X_i)$ for every $i$. Posting $\lambda=g$ makes it every prosumer's unique best response. Take this $g$ in (b) and (c). Computing this price needs the device costs $h_i$, so the ISO can only approximate it. $\blacksquare$

**What this means.**
- (a) never fails, whatever the price. The ISO's forecast errors are paid by the ISO and by welfare, not by prosumers.
- (b) and (c) contain the same two ingredients. The price error $\lambda-g$ hurts, and the curvature trades robustness against speed.
- None of the steps is new mathematics. (a) is the argument of Theorem 3(a) with today's status quo in place of yesterday's usage. (c) is a standard inexact-gradient bound.

## 3. How much of the guarantee is known, and when

The bound in (c) uses $X^\star$, which nobody knows. The next result removes it.

**Proposition H0.2 (a certificate after the day).** Assume (H1) to (H4). Let the ISO know the net load $D_i$, and therefore $X_i=Q_i-D_i$, and a convex compact set $\mathcal X_i$ that contains every schedule device $i$ can produce (for a battery: nameplate capacity and power, any starting charge). Put $\Lambda_i=\lambda+c(X_i-X_i^0)$. For every $g\in\partial G(q)$,
$$W(X)-W^\star\ \le\ \sum_i\max_{x\in\mathcal X_i}(\Lambda_i-g)^\top(x-X_i).$$

*Proof.* By steps 1 and 2 above, $W(X)-W^\star\le\sum_i(\Lambda_i-g)^\top(X_i^\star-X_i)$, and $X_i^\star\in\mathcal X_i$. $\blacksquare$

Each maximum is a linear program. The certificate needs meters, net loads and the grid model. It needs no device cost, no forecast and no other day. Under a flat price the net load is the anchor. Under a time-of-use status quo it is extra information.

**Before the day.** If the days are exchangeable, the $(1-\alpha)$ conformal quantile of past certificates bounds today's certificate with probability at least $1-\alpha$. Persistent outages and seasons break exchangeability, so this is a heuristic here and not a theorem about our simulator.

**No worst-case guarantee before the day.** If the price may be wrong by any amount, the right side of (c) is unbounded. The loss itself stays bounded by the device limits, but that bound can be far worse than doing nothing: at small $c$ a wrong price herds every battery into one interval. A useful guarantee before the day therefore needs an assumption on the forecast error.

## 4. Why yesterday's price does not work

**Proposition H0.3 (yesterday's price can be worse than doing nothing, every day).** There is an instance with $T=2$ and one lossless battery in which the peak alternates between the two intervals and the following holds in the periodic regime. Posting yesterday's marginal cost is worse than the status quo on every day, for every $c>1$ with the anchored tariff (1), and for every $c>\frac12$ with yesterday's schedule as the reference. The exact price of the same day reaches the optimum as $c\to0$.

*Proof.* Let $G(q)=\frac12\lVert q\rVert^2$. On odd days $b=(\beta,0)$, on even days $b=(0,\beta)$, with $\beta>0$ (kWh). The battery moves energy, $X=\xi\,(1,-1)$, at no cost, $|\xi|\le\bar\xi$ with $\bar\xi$ large enough for the given $c$, and it may start with any charge. A constant base load in both intervals keeps every load positive and changes no price difference, so we leave it out. Write $\sigma=1$ on odd days and $\sigma=-1$ on even days, and $\xi=\sigma\zeta$. Then $W=\frac12\big[(\beta+\zeta)^2+\zeta^2\big]$. It is minimized at $\zeta=-\beta/2$, and every $\zeta>0$ is worse than idle, $\zeta=0$.
1. Yesterday's marginal cost is yesterday's load. Its price difference (first minus second interval) is $\sigma'(\beta+2\zeta')$, where primes mean yesterday and $\sigma'=-\sigma$.
2. **Anchored at idle.** The battery minimizes $\sigma'(\beta+2\zeta')\xi+c\xi^2$, so $\xi=-\sigma'(\beta+2\zeta')/(2c)$, that is $\zeta=(\beta+2\zeta')/(2c)$. The fixed point is $\zeta=\beta/(2(c-1))>0$, and it attracts for $c>1$.
3. **Referenced to yesterday.** The quadratic is $c(\xi-\xi')^2$, so $\xi=\xi'-\sigma'(\beta+2\zeta')/(2c)$, that is $\zeta=-\zeta'(1-\frac1c)+\frac\beta{2c}$. The fixed point is $\zeta=\beta/(2(2c-1))>0$, and it attracts for $c>\frac12$.
4. The exact price is Theorem H0.1(d). $\blacksquare$

So the difficulty that certificates solve in certified Pareto rounds is created by the lagged price. When the ISO can forecast the day, it can avoid that difficulty.

## 5. What the baseline assumes

| Assumption | Where it is dropped |
|---|---|
| the anchor (net load) of every prosumer is known | H3 |
| one price vector per day, fixed before the day | H1 |
| outage probabilities are roughly right | stress rows of the results |
| prosumers do not influence their own anchor | (B3) accepted by the user |
