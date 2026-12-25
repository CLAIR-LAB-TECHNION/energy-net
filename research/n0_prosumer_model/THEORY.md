# N0: what the theorems need from a prosumer

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## Bottom line

Every theorem in e2–e4 and N1–N3 sees a prosumer through one function only:
$$f_i(y)=\text{the cheapest private cost at which the prosumer's devices can produce the net metered position } y .$$
Those theorems need $f_i$ to be **convex**. Two results also use the **polyhedral** special case (Section 3): finite termination of the rounds, and ties that cause herding.

**Lemma 0** shows that $f_i$ is convex for *every* prosumer whose devices obey **linear constraints** and have **convex operating costs**. Any combination of battery, shiftable load, curtailable load, rooftop PV and dispatchable generator qualifies. So the results are not battery results.

What Lemma 0 needs, and what it does not need:
- **Needed:** the device constraints, and the map from device actions to the meter reading, are linear.
- **Not needed:** linear costs. Any convex cost works; the linear and quadratic terms below are only the ones we coded.
- **Linear costs give the polyhedral case.** If every cost is (piecewise) linear, $f_i$ is polyhedral.
- **Where it fails:** on/off appliances (Section 5).

## 1. The model

A day has $T$ intervals $t=1,\dots,T$ ($T=48$ half-hours). Vectors have one entry per interval; cu is the currency unit.

| Symbol | Meaning | Units |
|---|---|---|
| $i$ | the prosumer (this note describes one) | – |
| $y$ | a net metered position, the usage argument of $f_i$ (positive = import, negative = export) | kWh per interval |
| $D_i$ | scheduled net load: base load + shiftable load + curtailable load − PV, i.e. $y$ with no flexibility used (code: `scheduled`) | kWh per interval |
| $u_t,\ v_t$ | shiftable energy served in $t$ beyond schedule, and removed from $t$; $0\le u_t\le\bar u$, $0\le v_t\le$ scheduled shiftable load (code: `up`, `down`) | kWh per interval |
| $e_t$ | deferred shiftable energy not yet served: $e_t=e_{t-1}-u_t+v_t$, $e_0=e_T=0$, $\lvert e_t\rvert\le\bar e$ (code: `level`) | kWh |
| $a_t$ | curtailed load, $0\le a_t\le$ scheduled curtailable load | kWh per interval |
| $c_t,\ d_t$ | battery charge and discharge, $0\le c_t\le\bar c$, $0\le d_t\le\bar d$ | kWh per interval |
| $s_t$ | battery level: $s_t=s_{t-1}+\eta_c c_t-d_t/\eta_d$, $0\le s_t\le\bar s$, $s_T\ge s_0$; efficiencies $\eta_c,\eta_d\in(0,1]$ | kWh |
| $g_t$ | dispatchable generation, $0\le g_t\le\bar g$ | kWh per interval |
| $M$ | the meter matrix: $Mz$ is the change of the net position due to plan $z$ | – |
| $\varphi(z)$, $f_i(y)$ | private cost of a plan, and of a net position (defined below) | cu |
| $\text{bill}_i(y)$ | the prosumer's bill at usage $y$ | cu |
| $z$, $\mathcal Z$ | a plan (all of $u,v,e,a,c,d,s,g$), and the set of plans that meet every constraint above | – |

**Net position of a plan.** Every device adds to or subtracts from the meter linearly:
$$y=D_i+u-v-a-g+c-d=:D_i+Mz .$$

**Private cost of a plan** (PartEC Eq. 6, plus battery wear and generator fuel). All coefficients are $\ge0$:
$$\varphi(z)=\sum_t\Big(\underbrace{\theta_1\lvert e_t\rvert+\tfrac{\theta_2}{2}e_t^2}_{\text{shifting discomfort}}+\underbrace{\phi_1a_t+\tfrac{\phi_2}{2}a_t^2}_{\text{curtailment discomfort}}+\underbrace{\omega\,(c_t+d_t)}_{\text{battery wear}}+\underbrace{\gamma_1g_t+\tfrac{\gamma_2}{2}g_t^2}_{\text{fuel}}\Big).$$
Units: $\theta_1,\phi_1,\omega,\gamma_1$ in cu/kWh; $\theta_2,\phi_2,\gamma_2$ in cu/kWh².

**Private cost of a net position.** This is the cheapest plan that produces it:
$$f_i(y)=\min\{\varphi(z):\ z\in \mathcal Z,\ D_i+Mz=y\},$$
with $f_i(y)=+\infty$ when no plan produces $y$.

A prosumer facing a bill $\text{bill}_i$ chooses $y$ to minimize $\text{bill}_i(y)+f_i(y)$. That is the only way the prosumer enters our theorems.

## 2. Lemma 0(a): $f_i$ is convex

*Uses:* $\mathcal Z$ is convex; $z\mapsto D_i+Mz$ is linear; $\varphi$ is convex on $\mathcal Z$.

*Proof.*
- Take two positions $y^1,y^2$ produced by plans $z^1,z^2$, and a weight $\tau\in[0,1]$.
- The mixed plan $\tau z^1+(1-\tau)z^2$ is feasible, because $\mathcal Z$ is convex.
- It produces the mixed position $\tau y^1+(1-\tau)y^2$, because the meter map is linear.
- Its cost is at most $\tau\varphi(z^1)+(1-\tau)\varphi(z^2)$, because $\varphi$ is convex.
- Taking the cheapest $z^1,z^2$ gives $f_i(\tau y^1+(1-\tau)y^2)\le\tau f_i(y^1)+(1-\tau)f_i(y^2)$. $\blacksquare$

In this model:
- every constraint in the table is linear, so $\mathcal Z$ is convex;
- every term of $\varphi$ is a non-negative multiple of $\lvert\cdot\rvert$, a square, or a variable, so $\varphi$ is convex.

## 3. Lemma 0(b): with linear costs, $f_i$ is polyhedral

**Definition.** A function is *polyhedral* if it is the maximum of finitely many affine functions on a domain cut out by finitely many linear inequalities, and $+\infty$ outside that domain. In words: convex and piecewise linear, with finitely many pieces. Equivalently, its epigraph is a polyhedron.

**The plan cost being linear does not make $f_i$ linear.** Take a battery alone, with $\eta_c=\eta_d=1$:
- The plan cost $\omega(c_t+d_t)$ is linear in the plan.
- For a given $y_t$, the cheapest plan sets $c_t=\max(y_t,0)$ and $d_t=\max(-y_t,0)$.
- So $f_i(y)=\omega\sum_t\lvert y_t\rvert$ on its domain (rate, capacity and end-level limits). This is kinked at $y_t=0$: polyhedral, not linear.
- In general, a kink of $f_i$ appears wherever the set of binding device constraints changes.

**Why polyhedral matters.**
- *Ties.* A polyhedral $f_i$ is flat along some directions, so a linear price can leave a whole set of best responses.
  - Example: the same battery over $T=3$, with prices $(1,1,3)$ cu/kWh, charges $\chi$ kWh to sell in interval 3.
  - Every split of the charging between intervals 1 and 2 costs the same, $(2\omega-2)\chi$.
  - Which split each controller picks is arbitrary. If all pick the same one, they herd. A strictly convex term, such as $\theta_2>0$ or the personal quadratic charge, removes the tie.
- *Finite termination.* For a polyhedral social cost, proximal rounds reach the exact optimum in finitely many rounds (Ferris 1991).

**Claim.** If $\theta_2=\phi_2=\gamma_2=0$, then $f_i$ is polyhedral, and when $f_i(y)$ is finite the minimum over plans is attained.

*Uses:* $\mathcal Z$ is cut out by finitely many linear inequalities; the meter map is linear; $\varphi$ is linear after writing $\lvert e_t\rvert$ as an auxiliary variable $\tilde e_t\ge\pm e_t$; $\varphi\ge0$.

*Proof (LP duality).*
- Stack the plan and the auxiliary variables into a vector $\zeta$. Then
  $$f_i(y)=\min\{p^\top \zeta:\ A\zeta\ge h+By\}$$
  for fixed vectors $p,h$ and matrices $A,B$. The position $y$ enters only the right-hand side.
- The dual is $\max\{\mu^\top(h+By):\ \mu\in\mathcal M\}$, with $\mathcal M=\{\mu\ge0:\ A^\top \mu=p\}$, where $\mu$ is the vector of dual variables. The dual feasible set $\mathcal M$ does not depend on $y$.
- Since $\varphi\ge0$, the primal is bounded below, so $\mathcal M$ is non-empty.
- $\mathcal M$ lies in $\mu\ge0$, so it has finitely many vertices $\mu^1,\dots,\mu^J$.
- Whenever the primal is feasible, LP strong duality gives attainment and
  $$f_i(y)=\max_{j\le J}\,(\mu^j)^\top(h+By),$$
  a maximum of $J$ affine functions of $y$.
- The domain is where the primal is feasible. By Farkas' lemma, this is the set of $y$ with $\nu^\top(h+By)\le0$ for each of the finitely many extreme rays $\nu$ of $\{\nu\ge0:\ A^\top \nu=0\}$: finitely many linear inequalities. $\blacksquare$

The vertices $\mu^j$ are shadow prices of the device constraints. Each affine piece of $f_i$ corresponds to one set of binding constraints.

*Same fact, another route.* The epigraph of $f_i$ is $\{(y,r):\ \exists \zeta \text{ with } A\zeta\ge h+By,\ p^\top \zeta\le r\}$. Fourier–Motzkin elimination is exactly quantifier elimination for linear inequalities over $\mathbb{R}$. It removes "$\exists \zeta$" and leaves finitely many linear inequalities in $(y,r)$, i.e. a polyhedron. The duality route gives the same conclusion and also names the pieces.

## 4. Lemma 0(c): net billing

With buy price $\lambda^b_t$ and sell price $\lambda^s_t$ (cu/kWh), the energy bill is $\text{bill}_i(y)=\sum_t\big(\lambda^b_t\max(y_t,0)-\lambda^s_t\max(-y_t,0)\big)$.

**Claim.** $\text{bill}_i$ is convex if and only if $\lambda^b_t\ge\lambda^s_t$ for every $t$. In that case $\text{bill}_i$ is also subadditive: $\text{bill}_i(y+y')\le \text{bill}_i(y)+\text{bill}_i(y')$.

*Uses:* nothing beyond the definition of $\text{bill}_i$.

*Proof.*
- **Convexity.** Each term is linear with slope $\lambda^s_t$ for $y_t<0$ and slope $\lambda^b_t$ for $y_t>0$. A one-variable piecewise-linear function is convex exactly when its slopes do not decrease, i.e. $\lambda^s_t\le\lambda^b_t$. A sum of convex terms is convex. If one term is not convex, then $\text{bill}_i$ restricted to that coordinate is not convex either.
- **Subadditivity.** $\text{bill}_i$ is positively homogeneous: $\text{bill}_i(\kappa y)=\kappa \text{bill}_i(y)$ for $\kappa\ge0$. Convex and positively homogeneous imply $\text{bill}_i(y+y')=2\,\text{bill}_i\big(\tfrac{y+y'}2\big)\le \text{bill}_i(y)+\text{bill}_i(y')$. $\blacksquare$

This is why netting inside a community saves money, and why the aggregator's starting surplus satisfies $\Pi_{\mathcal C}^0\ge0$ in N2.1.

## 5. Where the model stops

- **On/off appliances.** An appliance that runs at full power or not at all needs integer variables. Then $\mathcal Z$ is not convex and Lemma 0 fails. This does not mean only the convex hull is covered: `n7_onoff_devices/THEORY.md` shows which guarantees hold without convexity, and proves an $O(T)$ bound, independent of $N$, on the gap to the true optimum.
- **Battery complementarity.** As in `LPBestResponse`, the model does not forbid charging and discharging in the same interval ($c_td_t=0$), because that condition is not convex. This is the standard relaxation, and the same one the existing substrate uses.

## 6. What the code checks (`test_prosumer_model.py`)

- **Battery only:** the best response equals `LPBestResponse(tie_break="none", quadratic="exact")` to $10^{-5}$.
- **Social optimum:** its cost equals `energy_net.market.planner.plan`.
- **Posted prices:** the balance-row sensitivities, posted as a price, reproduce the social optimum with a proximal term.
  - This holds under economic dispatch.
  - It holds under net billing, where the price lies in $[\lambda^s,\lambda^b]$.
- **Convexity:** midpoint convexity of `position_cost` (Lemma 0(a)) on random pairs of positions.

## 7. Novelty status (checked 2026-12-16)

**Verdict: known in every part.** Present Lemma 0 as a *cited enabling lemma*, not as a contribution. A web search with 3-vote checks, run on Sonnet, found the following.
- **(a) Convexity by partial minimization.**
  - Boyd & Vandenberghe §3.2.5 (textbook; not re-fetched).
  - Mueller, Szabo, Sundström & Lygeros ([arXiv 1705.02815](https://arxiv.org/abs/1705.02815), *IEEE TSG* 2017): linear device constraints give a convex "resource polytope" (after Trangbaek & Bendtsen 2012). Their aggregate cost is a partial minimization of convex per-device costs, and stays piecewise-linear convex when those costs are.
- **(b) Polyhedrality** follows from the same source and LP duality.
- **(c) Net billing.**
  - [arXiv 1708.05889](https://arxiv.org/abs/1708.05889), Thms 2 and 5: the net-metering coalition cost is subadditive, with a nonempty core, iff the buy price is at least the sell price. Their loads are fixed and their prices constant.
  - Alahmed & Tong, NEM X ([arXiv 2109.09977](https://arxiv.org/abs/2109.09977), *IEEE TSG* 2023) and Engelman Lado et al. ([arXiv 2602.02284](https://arxiv.org/abs/2602.02284), 2026) assume buy ≥ sell to make the prosumer problem convex.
- **Not found stated:** the packaged multi-device form, "$f_i$ of the net metered position is convex, so every price-coordination theorem applies". At most this is new presentation.
- **Refuted (1–2), so do not cite it this way.** Kraning, Chu, Lavaei & Boyd 2014 *does* model convex devices and a cost per power schedule. The claim was refuted on its wording: that paper does not state the composite-prosumer partial minimization.
