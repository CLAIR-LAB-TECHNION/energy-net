# N0: a general prosumer and the convexity of its net-position cost

This folder holds the device model shared by N1–N3. It extends the battery-only prosumer of `energy_net/market/response.py` to the PartEC setting: shiftable and curtailable load, rooftop PV and a dispatchable generator, billed under net billing. The theorems of N1–N3 need only one fact about it, Lemma 0: the private cost of a net position is convex.

## Symbols

A day has $T$ intervals $t=1,\dots,T$ (here $T=48$ half-hours). A vector without an index $t$ has one entry per interval. cu is the currency unit.

| Symbol | Meaning | Units |
|---|---|---|
| $q\in\mathbb{R}^T$ | net metered position (positive = import, negative = export) | kWh per interval |
| $n$ | scheduled position, $n=L^{\text{base}}+L^{\text{flex}}+L^{\text{curt}}-PV$: the position with no flexibility used | kWh per interval |
| $L^{\text{base}}, L^{\text{flex}}, L^{\text{curt}}$ | inflexible, shiftable and curtailable parts of the scheduled load | kWh per interval |
| $PV$ | rooftop generation (given, not controlled) | kWh per interval |
| $u_t, w_t$ | shiftable energy served in $t$ beyond schedule, and removed from $t$; $0\le u_t\le\bar u$, $0\le w_t\le L^{\text{flex}}_t$ | kWh per interval |
| $E_t$ | deferred shiftable energy still to be served: $E_t=E_{t-1}-u_t+w_t$, $E_0=E_T=0$, $\lvert E_t\rvert\le\bar E$ | kWh |
| $a_t$ | curtailed load, $0\le a_t\le L^{\text{curt}}_t$ | kWh per interval |
| $c_t, d_t$ | battery charge and discharge, $0\le c_t\le\bar c$, $0\le d_t\le\bar d$ | kWh per interval |
| $s_t$ | battery level: $s_t=s_{t-1}+\eta_c c_t-d_t/\eta_d$, $0\le s_t\le\bar s$, $s_T\ge s_0$ | kWh |
| $\eta_c,\eta_d$ | charge and discharge efficiencies, in $(0,1]$ | – |
| $g_t$ | dispatchable generation, $0\le g_t\le\bar g$ | kWh per interval |
| $z$ | all device decisions $(u,w,E,a,c,d,s,g)$ stacked | – |
| $Z$ | the set of feasible $z$: every constraint in this table | – |
| $\varphi(z)$ | private cost of a plan, defined below | cu |
| $f(q)$ | private cost of a net position, defined below | cu |
| $\lambda^b_t,\lambda^s_t$ | buy and sell (feed-in) prices | cu/kWh |

The net position of a plan is
$$q = n + u - w - a - g + c - d =: n + Mz,$$
where $M$ is the fixed matrix that picks these entries of $z$ with these signs.

The private cost of a plan (PartEC Eq. 6, plus battery wear and generator fuel) is
$$\varphi(z)=\sum_t \Big(\theta_1\lvert E_t\rvert+\tfrac{\theta_2}{2}E_t^2+\phi_1 a_t+\tfrac{\phi_2}{2}a_t^2+\omega\,(c_t+d_t)+\gamma_1 g_t+\tfrac{\gamma_2}{2}g_t^2\Big),$$
with non-negative coefficients:

- $\theta_1$ (cu/kWh) and $\theta_2$ (cu/kWh²): discomfort of postponing or advancing shiftable load;
- $\phi_1$ (cu/kWh) and $\phi_2$ (cu/kWh²): discomfort of curtailing;
- $\omega$ (cu/kWh): battery wear per kWh moved;
- $\gamma_1$ (cu/kWh) and $\gamma_2$ (cu/kWh²): generator fuel cost.

The private cost of a net position is the cheapest plan that reaches it:
$$f(q)=\inf\{\varphi(z): z\in Z,\ n+Mz=q\},\qquad f(q)=+\infty \text{ if no feasible plan reaches } q.$$

## Lemma 0

**(a) Convexity.** $f$ is convex, and $f(q)\ge0$ for every $q$.

*Assumptions used:* (i) $Z$ is convex; (ii) the map $z\mapsto n+Mz$ is affine; (iii) $\varphi$ is convex on $Z$; (iv) $\varphi\ge0$ on $Z$.

*Proof.*
- By (iv), $f(q)\ge 0$, so $f$ never takes the value $-\infty$.
- Take $q^1,q^2$ with $f(q^1),f(q^2)<\infty$, a weight $\tau\in[0,1]$ and any $\delta>0$.
- Choose feasible plans $z^1,z^2\in Z$ with $n+Mz^j=q^j$ and $\varphi(z^j)\le f(q^j)+\delta$.
- The mixed plan $z^\tau=\tau z^1+(1-\tau)z^2$ lies in $Z$ by (i).
- It reaches the mixed position: $n+Mz^\tau=\tau q^1+(1-\tau)q^2$, by (ii).
- By (iii), $f(\tau q^1+(1-\tau)q^2)\le\varphi(z^\tau)\le\tau\varphi(z^1)+(1-\tau)\varphi(z^2)\le\tau f(q^1)+(1-\tau)f(q^2)+\delta$.
- Let $\delta\to0$. If $f(q^1)$ or $f(q^2)$ is $+\infty$, the inequality holds trivially. $\blacksquare$

This is the partial-minimization rule (Boyd and Vandenberghe, *Convex Optimization*, §3.2.5). In the model above, (i) and (ii) hold because every constraint and the net-position map are linear. (iii) and (iv) hold because every term of $\varphi$ is a non-negative multiple of a convex function ($\lvert\cdot\rvert$, a square, or a variable that is non-negative on $Z$).

**(b) Polyhedral case.** If $\theta_2=\phi_2=\gamma_2=0$, then $f$ is polyhedral: its epigraph is a polyhedron. When $f(q)<\infty$, the infimum is attained.

*Assumptions used:* (i') $Z$ is a polyhedron; (ii) as above; (iii') $\varphi$ is a finite sum of terms, each the maximum of finitely many affine functions of $z$.

*Proof.*
- Write $\varphi(z)=\sum_m\max_l(\alpha_{ml}^\top z+\beta_{ml})$, by (iii'), and give each term an auxiliary variable $v_m$ (cu).
- Let $P=\{(q,z,v,r): z\in Z,\ n+Mz=q,\ v_m\ge\alpha_{ml}^\top z+\beta_{ml}\ \text{for all } m,l,\ r\ge\textstyle\sum_m v_m\}$. Every condition is linear, and $Z$ is a polyhedron by (i'), so $P$ is a polyhedron.
- Let $\Pi$ be the projection of $P$ onto $(q,r)$. A projection of a polyhedron is a polyhedron (Fourier–Motzkin elimination; Rockafellar, *Convex Analysis*, Thm 19.3), so $\Pi$ is closed.
- $(q,r)\in\Pi$ exactly when some feasible plan reaches $q$ with $\varphi(z)\le r$. Hence $\Pi\subseteq\operatorname{epi}f$.
- Conversely, if $r\ge f(q)$, then for every $\delta>0$ some plan reaches $q$ with $\varphi(z)\le r+\delta$, so $(q,r+\delta)\in\Pi$. Letting $\delta\to0$ and using closedness gives $(q,r)\in\Pi$. So $\operatorname{epi}f=\Pi$, a polyhedron.
- Attainment: if $f(q)$ is finite (always the case when $f(q)<\infty$ and $\varphi\ge0$, as here), then $(q,f(q))\in\operatorname{epi}f=\Pi$, so some feasible plan reaches $q$ at cost exactly $f(q)$. $\blacksquare$

The term $\theta_1\lvert E_t\rvert=\max(\theta_1E_t,-\theta_1E_t)$ satisfies (iii'). In code, it is the auxiliary variable `level_abs` $\ge\pm E_t$.

**(c) Net billing.** The energy bill $B(q)=\sum_t\big(\lambda^b_t q_t^+-\lambda^s_t q_t^-\big)$, where $x^+=\max(x,0)$ and $x^-=\max(-x,0)$, is convex if and only if $\lambda^b_t\ge\lambda^s_t$ for every $t$. In that case $B$ is also subadditive: $B(x+y)\le B(x)+B(y)$.

*Assumptions used:* none beyond the definition of $B$.

*Proof.*
- $B$ is a sum of one-dimensional functions $b_t(x)=\lambda^b_tx^+-\lambda^s_tx^-$. Each is linear with slope $\lambda^s_t$ for $x<0$ and slope $\lambda^b_t$ for $x>0$.
- A piecewise-linear function of one variable is convex if and only if its slopes are non-decreasing, i.e. if and only if $\lambda^s_t\le\lambda^b_t$.
- If every $b_t$ is convex, so is the sum $B$.
- If some $b_t$ is not convex, restrict $B$ to the line through $0$ along the $t$-th unit vector. That restriction is $b_t$, which is not convex, so $B$ is not convex either.
- Each $b_t$ is positively homogeneous: $b_t(\kappa x)=\kappa b_t(x)$ for $\kappa\ge0$.
- A convex, positively homogeneous function is subadditive: $B(x+y)=2B\big(\tfrac{x+y}{2}\big)\le B(x)+B(y)$. $\blacksquare$

Part (c) is what makes a community's netting worth money. The aggregator's starting surplus satisfies $A^0\ge0$ in N2.1.

## Flagged limits of the model

- **On/off appliances.** Integer decisions (an appliance that runs at full power or not at all) make $Z$ non-convex, and Lemma 0 fails. The N1–N3 results then hold for the convex hull of the device model, not for the device itself.
- **Battery complementarity.** Like `LPBestResponse`, the battery model omits the condition $c_td_t=0$ (no charging and discharging in the same interval), because that condition is not convex. This is a relaxation. It is the standard one, and it is the same one the existing substrate uses.
- **Linear discomfort is the polyhedral case.** With $\theta_2=\phi_2=\gamma_2=0$ (case (b)), best responses can tie. With positive quadratic coefficients, curtailment and generation have unique optima, but shifting and the battery still need not.

## What the code checks (`test_prosumer_model.py`)

- With only a battery, the best response equals `LPBestResponse(tie_break="none", quadratic="exact")` to $10^{-5}$.
- The social optimum's cost equals `energy_net.market.planner.plan` on the same fleet.
- The balance-row sensitivities, posted as a price, reproduce the social optimum with a proximal term:
  - under economic dispatch;
  - under net billing, where the price lies in $[\lambda^s,\lambda^b]$.
- Midpoint convexity of `position_cost` (Lemma 0(a)) on random pairs of positions.
