# H1. Final prices on a sliding window

**Question.** Each time an interval ends, the ISO posts the final price of the next unposted interval, so prosumers always see 24 hours ahead. Which guarantees survive, and is the problem hard?

**Answer in one line.** With bounded prices, the idle anchor keeps every prosumer's loss below a one-time constant, however long the program runs. The new effect is that each posted price changes plans for hours whose prices are already final, and the size of that effect is bounded by the change in the value of stored energy.

Notation follows [../README.md](../README.md#notation). Code: [core.py](core.py), [run.py](run.py), [test_sliding_window.py](test_sliding_window.py). Results: [results/summary.md](results/summary.md).

The posting scheme is known ([Kienscherf et al. 2020](https://doi.org/10.1186/s42162-020-00117-5)). That paper has no storage, no reaction of prices to news and no theorem.

## 1. Setting

Time is $t=1,2,\dots$ (hours). Just before hour $\tau+1$ the final prices of hours $\tau+1,\dots,\tau+L$ are known, with $L=24$. We follow **one prosumer** and drop its index.

| Symbol | Meaning | Units |
|---|---|---|
| $D_t$, $x_t$ | net load and battery net charge in hour $t$, so the meter shows $D_t+x_t$ | kWh |
| $\sigma_t\in[0,\bar s]$ | stored energy at the end of hour $t$, $\bar s$ the capacity | kWh |
| $p^0_t$, $\lambda_t$ | status-quo price and final posted price | cu/kWh |
| $h_t\ge0$ | wear cost of hour $t$, zero when idle | cu |
| $\ell_t=\lambda_tx_t+\frac c2x_t^2+h_t$ | extra cost of hour $t$ over the status quo | cu |
| $\phi(\sigma)$ | cost that a plan assigns to ending the window with $\sigma$ stored, for example $-v\sigma$ with a fixed value $v$ (cu/kWh) | cu |
| $V_\tau(\sigma)$ | least planned cost $\sum_{t=\tau+1}^{\tau+L}\ell_t+\phi(\sigma_{\tau+L})$ from $\sigma_\tau=\sigma$ | cu |

The bill of hour $t$ for a reading $y$ is $\lambda_ty+\frac c2(y-D_t)^2+(p_t^0-\lambda_t)D_t$. Subtracting the old bill $p_t^0D_t$ leaves
$$\lambda_tx_t+\tfrac c2x_t^2 .\tag{1}$$
The net load cancels, so prosumers need no forecast of it.

**Assumptions.**
- **(S1)** Posted prices are final.
- **(S2)** The battery may idle in any hour, keeps its energy when it does, and idling is optimal under the status quo.
- **(S3)** Each hour the prosumer finds an optimal plan for the known window with the **same** function $\phi$, and carries out its first hour.
- **(S4)** The ISO knows $D_t$ after hour $t$ (dropped in [H3](../h3_unknown_baseline/THEORY.md)).
- **(S5)** Plans exist, $\phi$ is finite and convex on $[0,\bar s]$ unless stated otherwise, and posted prices are bounded.

## 2. Protection: losses never accumulate

**Theorem H1.1.** Under (S1) to (S5), for every $K\ge1$,
$$\sum_{t=1}^K\ell_t\ \le\ \phi(\sigma_0)-V_K(\sigma_K).$$
The right side is what the prosumer's current plan still promises to earn, measured against idling from the start. If $|\lambda_t|\le\bar\lambda$ and $c>0$, it is at most $\phi(\sigma_0)-\min\phi+L\bar\lambda^2/(2c)$ for every $K$.

*Proof.*
1. After hour $\tau+1$, the rest of the old plan followed by an idle hour $\tau+L+1$ is feasible in the new window. Prices of the old hours have not changed (S1), idling costs $0$ by (1), and the final level is the same (S2). So $V_{\tau+1}(\sigma_{\tau+1})\le V_\tau(\sigma_\tau)-\ell_{\tau+1}$.
2. Sum over $\tau=0,\dots,K-1$. This gives $\sum_{t\le K}\ell_t\le V_0(\sigma_0)-V_K(\sigma_K)$.
3. Idling through the first window costs $\phi(\sigma_0)$, so $V_0(\sigma_0)\le\phi(\sigma_0)$.
4. Each hour satisfies $\ell_t\ge-|\lambda_tx_t|+\frac c2x_t^2\ge-\lambda_t^2/(2c)$, so $V_K\ge\min\phi-L\bar\lambda^2/(2c)$. $\blacksquare$

**What it says.**
- No news, no pricing error and no length of the program can turn into a growing loss.
- A prosumer can be behind for a while, because it charged at a cost and has not yet discharged.
- A rule that ends every window at one fixed target level is covered, with $\phi=0$ at the target and $+\infty$ elsewhere, as long as the target can be reached. The bound is then $V_0(\sigma_0)-V_K(\sigma_K)$. The rule "end at today's starting level" (`keep` in the code) is not covered, because its target moves every hour.

**Which assumption matters.**
- If final prices may be revised, step 1 fails.
- With a reference that depends on the prosumer's own past usage, today's choice changes tomorrow's bill. Idling is then no longer free in step 1, because the reference may be a day with a large trade.

## 3. How far a new price moves old plans

Posting the price of hour $\tau+L+1$ replaces $\phi$, seen from the old window, by
$$\phi^+(\sigma)=\min_{x}\{\ell_{\tau+L+1}(x)+\phi(\sigma')\},$$
where $\sigma'$ is the level after the new hour. Let $\kappa$ (cu/kWh) be a Lipschitz constant of $\phi^+-\phi$ on $[0,\bar s]$: how much the new price changes the value of one stored kWh.

**Theorem H1.2.** Assume (S5). Let $c>0$, let $\phi$ be convex and the battery model convex. Let $x$ and $x^+$ be the plans for the remaining hours of the old window with end costs $\phi$ and $\phi^+$ from the same level. Then
$$\lVert x^+-x\rVert^2\ \le\ \frac{\kappa}{c}\,\big|\sigma^+_{\rm end}-\sigma_{\rm end}\big|\ \le\ \frac{\kappa\,\bar s}{c}.$$

*Proof.* Both problems minimize the same $c$-strongly convex cost in $x$, plus $\phi$ or $\phi^+$. The function $\phi^+$ is convex as a partial minimum of a convex function. Strong convexity at each minimizer, evaluated at the other plan, gives two inequalities with $\frac c2\lVert x^+-x\rVert^2$. Adding them cancels the common cost and leaves $c\lVert x^+-x\rVert^2\le(\phi^+-\phi)(\sigma_{\rm end})-(\phi^+-\phi)(\sigma^+_{\rm end})$. $\blacksquare$

- Curvature buys predictability, at least at the rate $1/\sqrt c$ in kWh. For a lossless battery the final level is the sum of the $n$ remaining charges, so $|\sigma^+_{\rm end}-\sigma_{\rm end}|\le\sqrt n\,\lVert x^+-x\rVert$ and the rate improves to $\lVert x^+-x\rVert\le\kappa\sqrt n/c$.
- If the ISO already published the right value of stored energy, then $\kappa=0$ and nothing moves.

## 4. Performance over the whole horizon

Let $X$ be the realized battery schedules of all prosumers over hours $1,\dots,K$, and $X^\star$ any feasible schedules, for example the best with full foresight. Let $W$ be realized grid cost plus wear, $q$ the realized load and $g\in\partial G(q)$ its realized marginal cost. Let $\text{Reg}_i=\sum_t\ell_{i,t}(X_i)-\sum_t\ell_{i,t}(X_i^\star)$ be the regret of prosumer $i$, on the prices that were posted, for not seeing beyond the window.

**Proposition H1.3.** Assume (S1) to (S5) and convex $G$. For every feasible $X^\star$ that starts from the same stored energy,
$$W(X)-W(X^\star)\ \le\ (g-\lambda)^\top\sum_i(X_i-X_i^\star)+\tfrac c2\sum_i\big(\lVert X_i^\star\rVert^2-\lVert X_i\rVert^2\big)+\sum_i\text{Reg}_i ,$$
and, with $\text{osc}$ the maximum minus the minimum over $[0,\bar s_i]$,
$$\text{Reg}_i\ \le\ V_K(\sigma_K^\star)-V_K(\sigma_K)+\sum_{\tau=0}^{K-1}\text{osc}(\phi^+_{i,\tau}-\phi_i)\ \le\ \text{const}+\bar s_i\sum_{\tau=0}^{K-1}\kappa_{i,\tau}.$$

*Proof.*
1. By convexity, $G(q)-G(q^\star)\le g^\top\sum_i(X_i-X_i^\star)$. Wear equals $\sum_t\ell_{i,t}-\lambda^\top X_i-\frac c2\lVert X_i\rVert^2$. Add the two.
2. Let $\tilde V_{\tau+1}$ be the value of the old window without its first hour. Then $\ell_{\tau+1}=V_\tau(\sigma_\tau)-\tilde V_{\tau+1}(\sigma_{\tau+1})$ for the prosumer and $\ell_{\tau+1}\ge V_\tau(\sigma^\star_\tau)-\tilde V_{\tau+1}(\sigma^\star_{\tau+1})$ for the comparison schedule.
3. Sum both over $\tau$ and subtract. The first terms cancel because $\sigma_0=\sigma_0^\star$. What remains is $V_K(\sigma_K^\star)-V_K(\sigma_K)$ plus, for each $\tau$, the difference of $V_{\tau+1}-\tilde V_{\tau+1}$ between two levels.
4. $V_{\tau+1}$ and $\tilde V_{\tau+1}$ minimize the same cost with end costs $\phi^+$ and $\phi$. So their difference lies between the minimum and the maximum of $\phi^+-\phi$ at every level. $\blacksquare$

**What this means.**
- The price term is that of the daily theorem H0.1(c). When a prosumer sees the whole horizon, $\text{Reg}_i\le-\frac c2\lVert X_i-X_i^\star\rVert^2$, and the last two terms combine to at most the $\frac c4\lVert X_i^\star\rVert^2$ of H0.1(c). What is new is regret from not seeing the whole horizon.
- The regret bound grows with every posted hour, at a rate set by how badly $\phi$ prices stored energy. It is a guarantee on the average loss per day, and not a vanishing one.
- With full foresight as $X^\star$, the price error $g-\lambda$ includes news that no ISO could have had. The bound is therefore after the fact.

## 5. Does the clairvoyant bound mean anything? (check H2)

A planner that knows the future saves more than any tariff can. The difference mixes two things: what the tariff does badly, and what nobody could have known. This section separates them. Code: [bound.py](bound.py). Results: [results/bound.md](results/bound.md).

| Symbol | Meaning | Units |
|---|---|---|
| $\mathcal F_t$ | everything known just before hour $t$, by the ISO and the prosumers | |
| $m_t$ | penalty per kWh charged in hour $t$ | cu/kWh |
| $k_t$ | penalty per kWh stored at the end of hour $t$ | cu/kWh |

**Theorem H2.1 (a bound for every tariff).** Let prices depend only on information available when they are posted, and let outages not depend on schedules. Let $m_t$ and $k_t$ be integrable, with $\mathbb E[m_t\mid\mathcal F_t]=0$ and $\mathbb E[k_t\mid\mathcal F_t]=0$ for every $t$. Then the expected cost of the tariff is at least
$$\mathbb E\Big[\min_{X\text{ feasible}}\ W(X)-\sum_tm_t\sum_iX_{i,t}+\sum_tk_t\sum_i\sigma_{i,t}\Big].$$

*Proof.* The charge $X_{i,t}$ and the level $\sigma_{i,t}$ are decided before hour $t$, so they are $\mathcal F_t$-measurable and the penalties have mean zero under the tariff. The tariff's schedule is feasible in the minimum on every path. $\blacksquare$

This is the standard information relaxation. The content is in the penalties. We use
- $m_t$: the realized marginal cost of hour $t$ minus its conditional mean, both at the tariff's own load,
- $k_t$: the revision, after hour $t$, of the forecast price of the hours in which stored energy would be sold.

Both conditional means are exact sums over outage states, because a forecast of a fixed quantity is a martingale.

**Proposition H2.2 (one daily commitment).** Suppose all schedules are fixed once, before the day. Then the least expected cost is $W^\star=\min_X\mathbb E[W(X)]$. Take $\mathcal F_t$ to be the information before the day. There is a choice of realized marginal costs $g_\omega\in\partial G_\omega$ at the minimizer $X^\star$, one per outage state $\omega$, with which $m=g-\mathbb E[g]$ and $k=0$ make the bound of Theorem H2.1 equal to $W^\star$. At kinks of $G_\omega$ other choices give valid but possibly looser bounds.

*Proof.* The first claim is the definition. For the second, optimality of $X^\star$ and the sum rule give a choice $g_\omega\in\partial G_\omega$ with $-\mathbb E[g]\in\partial h_i(X_i^\star)$ for every $i$. In state $\omega$ the penalized problem has marginal cost $g_\omega-m_\omega=\mathbb E[g]$ at $X^\star$. It is convex, so $X^\star$ solves it in every state, and the penalty has mean zero. $\blacksquare$

- So in the daily problem no clairvoyant is needed. The optimum $W^\star$ used in H0 is already the tight benchmark, and one convex program computes it.
- If the expectation is replaced by sampled scenarios, the sampled optimum is a lower bound on average. This is the known sample-average bound.

**Lemma H2.3 (free references remove the second level).** Consider a prosumer who plans the whole horizon at once. Let $c>0$ and let the ISO choose a reference $R_i$ in $\lambda^\top y+\frac c2\lVert y-R_i\rVert^2$. If $s_i\in\partial h_i(\hat x_i)$, then $\hat x_i$ is the unique best response to $R_i=D_i+\hat x_i+(\lambda+s_i)/c$.

*Proof.* The gradient of the bill at $D_i+\hat x_i$ is $\lambda+c(D_i+\hat x_i-R_i)=-s_i$. The problem is strongly convex, so this condition is sufficient and the solution is unique. $\blacksquare$

So the clairvoyant's problem over tariffs, which looks bilevel, has the value of one convex program over schedules. This needs full knowledge of the devices, a schedule at which every $\partial h_i$ is nonempty, and prosumers who plan the whole horizon. We did not prove it for the window of (S3).

## 6. Is learning needed? (check H4)

No theorem here, only a measurement. Code: [learning.py](learning.py) and [no_news.py](no_news.py). Results: [results/learning.md](results/learning.md) and [results/no_news.md](results/no_news.md).

- The ISO can read capacity, efficiency and stored energy from the net charges $x_t$ on the meter.
- It cannot read the power limit. The curvature keeps the battery below it, and a limit that never binds leaves no trace. The largest rate seen is about half of the true limit.
- Once the capacity identifies the product, the datasheet gives the limit. The tariff is then within 1.5 points of one that knows every battery.

## 7. Verdict on theory

| Statement | Status |
|---|---|
| cumulative protection up to a constant | proved (Theorem H1.1), short telescoping argument |
| effect of a new price on old plans | proved (Theorem H1.2), standard strong-convexity argument |
| average performance | proved up to price error and look-ahead regret (Proposition H1.3) |
| tight benchmark for one daily commitment | proved (Proposition H2.2), known duality |
| benchmark for the sliding window | valid bound (Theorem H2.1), its tightness is measured and not proved |
