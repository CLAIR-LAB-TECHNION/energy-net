# H3. The baseline is never observed

**Question.** The anchored tariff of [H0](../h0_idle_anchor/THEORY.md) needs prosumer $i$'s net load $D_i$. Once the tariff moves the battery, the meter shows only $Q_i=D_i+X_i$. What is lost when the ISO must estimate $D_i$?

**Answer in one line.** Once the tariff moves a device to a reading that an inactive prosumer could also show, certain protection of every prosumer costs the ISO money on some population. Welfare is affected only through the curvature term and the price. Whether that effect is small is measured.

Notation follows [../README.md](../README.md#notation). Code: [core.py](core.py), [run.py](run.py), [test_unknown_baseline.py](test_unknown_baseline.py). Results: [results/summary.md](results/summary.md).

## 1. Setting

Fix one day. The status quo is a flat price, so an idle device ($X_i=0$) is optimal under it.

| Symbol | Meaning | Units |
|---|---|---|
| $D_i$ | net load of prosumer $i$ today, known to the prosumer only | kWh per interval |
| $A_i$ | the ISO's estimate of $D_i$, used as the anchor | kWh per interval |
| $E_i=A_i-D_i$ | baseline error | kWh per interval |
| $h_i(x)$ | private cost of flexible schedule $x$, with $h_i(0)=0$ | cu |
| $p^0$ | flat status-quo price | cu/kWh |
| $m_i\ge0$ | discount given to prosumer $i$, the safety margin | cu |
| $s_i=(p^0-\lambda)^\top E_i+\frac c2\lVert E_i\rVert^2$ | what the baseline error costs an idle prosumer $i$ | cu |
| $u_i$, $u_i^0=p^{0\top}D_i$ | total cost today under the new tariff and under the status quo | cu |

The tariff is
$$\text{bill}_i(y)=\lambda^\top y+\tfrac c2\lVert y-A_i\rVert^2+(p^0-\lambda)^\top A_i-m_i .\tag{1}$$

**Assumptions.** (H1) exact and myopic best responses, (H2) convex finite $G$, and (H3) convex $h_i$ are those of H0. Assumption (H4), a known anchor, is dropped.

## 2. No tariff that moves a device can protect everyone for certain without risking a loss

A **meter-only tariff** charges $\tau(y)$ for today's reading $y$. The function $\tau$ may depend on everything the ISO knew before today, including earlier readings. A **type** is a pair $(D,h)$. A prosumer is **inactive** today if its device is absent, broken or empty, so $X=0$ is its only schedule.

**Theorem H3.1.** Let $\mathcal D$ be the set of net loads that the ISO cannot rule out for an inactive prosumer. Suppose no type may ever pay more in total than under the status quo. If some type $(D,h)$ chooses a schedule $X\ne0$ with reading $y=D+X\in\mathcal D$, then an inactive prosumer with net load $y$ pays
$$\tau(y)\ \le\ p^{0\top}y-r,\qquad r=h(X)+p^{0\top}X .$$
The number $r$ (cu) is what the move would cost under the status quo. If $r>0$, the ISO loses at least $r$ per prosumer on any population of such inactive prosumers.

*Proof.* Protection of the type $(D,h)$ gives $\tau(y)+h(X)\le p^{0\top}D=p^{0\top}y-p^{0\top}X$, which is the first claim. An inactive prosumer with net load $y$ has the same reading $y$, so it pays the same $\tau(y)$. The grid cost of that population does not change, so the ISO's profit falls by at least $r$ per prosumer. $\blacksquare$

**What it says.**
- Under a flat price every battery cycle has $r>0$, because it wears the battery and loses energy.
- So a tariff that never harms a prosumer and never costs the ISO money, whatever the population, moves no device to a reading in $\mathcal D$.
- A free choice of the old tariff does not escape. The menu charges $\tau(y)=\min\{\text{bill}(y),p^{0\top}y\}$, which is again meter-only.

**What it does not say.**
- It does not rule out guarantees **with high probability** or **on average**. Section 3 gives both.
- It does not say the loss is large. The amount $r$ is the wear and energy loss of one day. The results table reports its mean.
- It is an elementary hidden-information argument. The ISO must leave a rent to types it cannot tell apart, as in adverse selection with type-dependent outside options. We do not claim the principle as new.

## 3. What an error costs

**Proposition H3.2.** For any anchors $A_i$, price $\lambda$, curvature $c\ge0$ and margins $m_i$:

**(a) Prosumers.** Under (H1), $u_i\le u_i^0+s_i-m_i$.

**(b) ISO.** Under (H2), for every $g\in\partial G(q)$,
$$\Pi-\Pi^0\ \ge\ (\lambda-g)^\top\sum_iX_i+\sum_i\Big[(p^0-\lambda)^\top E_i+\tfrac c2\lVert X_i-E_i\rVert^2-m_i\Big].$$

**(c) Performance.** Under (H1) to (H3), for every $g\in\partial G(q)$,
$$W(X)-W^\star\ \le\ (g-\lambda)^\top\sum_i(X_i-X_i^\star)+\tfrac c4\sum_i\lVert X_i^\star-E_i\rVert^2 .$$

*Proof.*
1. An idle prosumer has $y=D_i$, and (1) gives $\text{bill}_i(D_i)=p^{0\top}D_i+s_i-m_i$. The prosumer does at least as well, which is (a).
2. By (1), $\text{bill}_i(Q_i)-p^{0\top}D_i=\lambda^\top X_i+(p^0-\lambda)^\top E_i+\frac c2\lVert X_i-E_i\rVert^2-m_i$. By (H2), $G(q)-G(q^0)\le g^\top\sum_iX_i$, where $q^0=b+\sum_iD_i$. Sum the first and subtract the second, which is (b).
3. Optimality gives $-\lambda-c(X_i-E_i)\in\partial h_i(X_i)$. The steps of Theorem H0.1(c), with $E_i$ in place of a zero deviation, give (c). $\blacksquare$

**What this means.**
- The money term $(p^0-\lambda)^\top E_i$ appears in (a) and (b) with opposite roles, and it is absent from (c). It is a transfer.
- An error reaches welfare only through the curvature term of (c) and through the price $\lambda$, which the ISO plans from its estimates.

**Corollary H3.3 (protection on average and with high probability).** Assume (H1).
1. If $\mathbb E[E_i\mid\lambda]=0$, then $\mathbb E[u_i-u_i^0]\le\frac c2\mathbb E\lVert E_i\rVert^2-\mathbb E[m_i]$.
2. If $m_i\ge s_i$ with probability at least $1-\alpha$, then $u_i\le u_i^0$ with probability at least $1-\alpha$. When $s_i$ is exchangeable with $n$ earlier values, their $\lceil(1-\alpha)(n+1)\rceil$-th smallest value is such a margin.

Both follow from (a) and the standard conformal argument.
- The condition in 1 is fragile, because the ISO computes $\lambda$ from its estimates. It holds, for example, if $\lambda$ is computed without prosumer $i$'s estimate and $E_i$ has mean zero independently of it.
- The earlier values in 2 are computed with today's $\lambda$ and $c$ on days when $D_i$ was seen, that is, under the old tariff. If $\lceil(1-\alpha)(n+1)\rceil>n$, the margin is infinite.
- Our code pools the values of all prosumers. This targets a randomly drawn prosumer and not each one.

In our simulator consumption drifts, so exchangeability is only approximate, and the achieved frequency is measured.

## 4. Why a free opt-out is an expensive repair

Let $z_i=(p^0-\lambda)^\top E_i$, and take inactive prosumers and $c\to0$ to isolate the effect.
- **Without a choice**, the ISO collects $\sum_iz_i$. If the $z_i$ are independent with mean zero and standard deviation $\sigma$, this has mean zero and size $\sigma\sqrt N$.
- **With a choice**, everyone with $z_i>0$ leaves. The ISO keeps $\sum_i\min(z_i,0)$, whose mean is $-N\,\mathbb E[\max(-z_i,0)]$. For normal $z_i$ this is $-N\sigma/\sqrt{2\pi}$.

The errors no longer cancel. In addition, active prosumers with a large positive $z_i$ leave, and their flexibility is lost. A margin avoids both effects because it does not depend on who is overcharged.

## 5. Verdict on theory

| Statement | Status |
|---|---|
| certain protection and no ISO loss for every population | impossible once a device moves, at a cost $r>0$, to a reading in $\mathcal D$ (Theorem H3.1), elementary |
| protection with probability $1-\alpha$ | possible with a conformal margin, known tool |
| performance | H0 bound with $E_i$ in the curvature term only, direct extension |
