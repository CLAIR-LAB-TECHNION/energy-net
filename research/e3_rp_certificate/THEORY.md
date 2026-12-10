# E3. Revealed-preference certificates (C3) and safe deployment (#4)

**One-line summary.** Prosumers minimize their bill plus an unknown convex device cost. From metered usage under past tariffs, the ISO can compute, for any new tariff, the exact set of responses consistent with *some* convex device cost. Summing these sets certifies worst-case peaks, unserved energy and cost *before* the tariff is posted (C3). Deploying only certified tariffs gives safety from day one (#4).

The finding: the sets are always valid, but they are informative only for *local* changes of the tariff. Proposition C3.3 explains why.

Code: [identified_set.py](identified_set.py) (Afriat systems and second-order cone programs), [certificate.py](certificate.py) (aggregation, certificates, the deployment loop), [test_identified_set.py](test_identified_set.py). Results: [results/certificate_full.md](results/certificate_full.md).

---

## 1. Setting and notation

A day has $T = 48$ half-hour intervals. Every vector has one entry per interval. One prosumer is described; its index $i$ is dropped where it is not needed.

| Symbol | Meaning | Units |
|---|---|---|
| $q \in \mathbb{R}^T$ | metered usage (import positive) | kWh per interval |
| $n \in \mathbb{R}^T$ | net load: consumption minus PV, before any battery action. Estimated by the ISO (for example D3.1). | kWh per interval |
| $b = q - n$ | device schedule: what the battery adds (charging positive) | kWh per interval |
| $h(b)$ | private cost of schedule $b$: wear; $+\infty$ if the battery cannot produce it. Convex. Unknown to the ISO. | money |
| $\text{bill}(q)$ | the posted tariff, a differentiable convex function of usage | money |
| $\pi = \nabla\text{bill}(q)$ | effective marginal price: what the last kWh in each interval costs | money per kWh |
| $k = 1,\dots,K$ | logged days | – |
| $(b_k, \pi_k)$ | logged pair: schedule $b_k = q_k - n_k$ and effective price $\pi_k$ on day $k$ | kWh; money per kWh |
| $\varphi_k$ | auxiliary unknown standing for $h(b_k)$ | money |
| $c' > 0$, $a' \in \mathbb{R}^T$ | the new tariff in device space: its marginal price at schedule $b$ is $\pi'(b) = a' + c' b$ | money per kWh$^2$; money per kWh |
| $\epsilon \ge 0$ | slack allowed in the Afriat inequalities: numerical tolerance, or measurement error (§4) | money |
| $\lVert x\rVert = \sqrt{\textstyle\sum_t x_t^2}$ | size of a vector over the day | units of $x$ |

**Device space.** A personal-reference tariff with buy = sell price $\lambda$, curvature $c$ and reference $\hat q$ has marginal price
$$\pi(q) = \lambda + c\,(q - \hat q).$$
In terms of $b$ this is $\pi = a + c\,b$, with $a = \lambda + c\,(n - \hat q)$. So a tariff acts on the device only through the pair $(a, c)$.
- Flat, time-of-use and dynamic tariffs are the case $c = 0$, where $\pi = \lambda$.
- In the code, `device_price` computes $a$ and `device_tariff` inverts it.

**Assumption (S).**
- The same convex $h$ generated every logged day, and the prosumer best-responds: $b_k \in \arg\min_b\ \text{bill}_k(n_k + b) + h(b)$.
- In the simulator this holds exactly, because the battery, its initial charge and its end-of-day condition are the same every day.
- In reality it is an assumption: the device stays the same and only $n$ changes.

## 2. Identified sets

**Lemma C3.0 (rationalization; Afriat 1967; Rockafellar 1970, Thm 24.8).**
1. Because $\text{bill}_k(n_k + \cdot) + h$ is convex, $b_k$ is optimal on day $k$ if and only if $-\pi_k \in \partial h(b_k)$.
2. A convex $h$ with these subgradients exists if and only if there are numbers $\varphi_1,\dots,\varphi_K$ with
   $$\varphi_l \ \ge\ \varphi_k - \pi_k^\top(b_l - b_k) \qquad \text{for all } k, l. \tag{Afriat}$$
3. One such function is $h(x) = \max_k\big[\varphi_k - \pi_k^\top(x - b_k)\big]$.

The ISO needs only the posted tariff and the meter reading to compute $\pi_k$; no model is involved. If no $\varphi$ exists, the logs *refute* the model "a convex optimizer of its own bill". [identified_set.py](identified_set.py) `afriat_slack` returns the smallest $\epsilon$ that makes (Afriat) feasible.

**Definition (identified set).** The responses to the new tariff that some admissible $h$ could produce:

$$\mathcal{R} = \Big\{ b \ :\ \exists\,\varphi_1,\dots,\varphi_K,\varphi \text{ such that (Afriat) holds with slack } \epsilon \text{ for } \{(b_k,\pi_k)\}_{k\le K}\cup\{(b,\ a' + c' b)\} \Big\}.$$

**Theorem C3.1.**
- **(i) Convex, and exactly computable.** $\mathcal{R}$ is convex. Each range $\big[\min_{b\in\mathcal{R}} b_t,\ \max_{b\in\mathcal{R}} b_t\big]$ is a second-order cone program with $T + K + 2$ variables.
- **(ii) Sharp** (for $\epsilon = 0$). $b \in \mathcal{R}$ if and only if some convex $h$ explains every logged day and makes $b$ the response to the new tariff. That response is unique, because $c' > 0$.
- **(iii) Aggregates.** Prosumers have separate device costs. So the set of possible aggregate loads is the Minkowski sum $B + \sum_i (n_i' + \mathcal{R}_i)$, where $B$ is the base load and $n_i'$ the new day's net load. Its largest value in interval $t$ is $B_t + \sum_i \big(n'_{i,t} + \max_{b\in\mathcal{R}_i} b_t\big)$: $N$ independent programs per interval.

*Proof.*
1. **(i) Inequalities among logged pairs** involve only the $\varphi$'s.
2. **(i) The new point supported by a logged pair**, $\varphi \ge \varphi_k - \pi_k^\top(b - b_k) - \epsilon$, is linear in $(b,\varphi,\varphi_k)$.
3. **(i) A logged pair supported by the new point** reads
   $$\varphi_k \ge \varphi - (a' + c' b)^\top (b_k - b) - \epsilon \iff \varphi_k - \varphi + a'^\top(b_k - b) + c'\, b^\top b_k + \epsilon \ \ge\ c'\lVert b\rVert^2 .$$
   This is a convex quadratic $c'\lVert b\rVert^2$ bounded by an affine function, so it defines a convex set.
4. **(i) Making it a cone program.** Introduce $w$ with $w \ge \lVert b\rVert^2$. This is the second-order cone constraint $(w+1,\ 2b,\ w-1) \in \mathcal{Q}^{T+2}$. Replace $c'\lVert b\rVert^2$ by $c' w$. The replacement is exact: a smaller $w$ only loosens the constraint, and $w = \lVert b\rVert^2$ is allowed. $\mathcal{R}$ is the projection of this convex set onto $b$, so it is convex.
5. **(ii) "If".** Given a feasible point, define $h(x) = \max_j[\varphi_j - \pi_j^\top(x - b_j)]$ over all $K + 1$ pairs. By (Afriat), $h(b_j) = \varphi_j$ and $-\pi_j \in \partial h(b_j)$ for every $j$. So every logged $b_k$ is optimal on its day, and $b$ is optimal under the new tariff (Lemma C3.0, part 1). Optimality is unique because the new problem is $c'$-strongly convex.
6. **(ii) "Only if".** Take $\varphi_j = h(b_j)$ and use the subgradient inequality.
7. **(iii)** The prosumers' constraints involve disjoint variables, so the joint set is a product and its image under the sum is a Minkowski sum. A linear objective separates across prosumers. $\blacksquare$

**Proposition C3.2 (monotonicity balls: a cheap outer bound).** For each logged $k$ let
$$u_k = a' + c' b_k - \pi_k \qquad \text{(money per kWh)}.$$
This is how much the new marginal price at $b_k$ differs from the price logged on day $k$. Then
$$\mathcal{R} \subseteq \bigcap_{k}\ \mathcal{B}\!\left(b_k - \frac{u_k}{2c'},\ \sqrt{\frac{\lVert u_k\rVert^2}{4c'^2} + \frac{2\epsilon}{c'}}\right),$$
where $\mathcal{B}(x, r)$ is the ball with centre $x$ and radius $r$ (kWh).

*Proof.*
1. Add the two Afriat inequalities between pair $k$ and the new point. The $\varphi$'s cancel, leaving monotonicity: $(a' + c' b - \pi_k)^\top(b - b_k) \le 2\epsilon$.
2. Write $a' + c'b - \pi_k = u_k + c'(b - b_k)$. Then $c'\lVert b - b_k\rVert^2 + u_k^\top(b - b_k) \le 2\epsilon$.
3. Complete the square. $\blacksquare$

The code uses the box around this intersection in two ways: as a fallback when the cone solver fails, and to clip solver output, so that reported ranges are never narrower than what is certified.

**Proposition C3.3 (why local is tight and global is loose).** Suppose the new tariff is a logged one: $(a', c') = (a_k, c_k)$ with $c_k > 0$. Then $u_k = 0$, and $\mathcal{R}$ lies in a ball of radius $\sqrt{2\epsilon/c'}$ around $b_k$. With $\epsilon = 0$ it is the single point $\{b_k\}$. More generally, if $c' = c_k$, then
$$\operatorname{diam}\mathcal{R} \ \le\ \sqrt{\frac{\lVert a' - a_k\rVert^2}{c'^2} + \frac{8\epsilon}{c'}}.$$
The certified width grows at most linearly with the size of the price step $\lVert a' - a_k\rVert / c'$.

*Proof.* With $c' = c_k$ and $\pi_k = a_k + c_k b_k$, we get $u_k = a' - a_k$. The diameter is at most twice the radius in Proposition C3.2. $\blacksquare$

**Consequence.**
- A tariff far from all logged ones has $\lVert u_k\rVert / c'$ large for every $k$. Then only the other constraints (convexity across all pairs, and the structure below) limit the set.
- Logs under flat and time-of-use tariffs ($c_k = 0$) give flat marginal prices. Those are far from any personal-reference tariff with $c' > 0$.

**Optional device structure.** These are *assumptions*, not revealed preference. They are used in the rows labelled "RP + storage".
- **Power limit.** $\lvert b_t\rvert \le r$, with $r$ the largest $\lvert b_{k,t}\rvert$ seen in the logs. This is valid if the logs reached the power limit.
- **No energy creation.** $\sum_t b_t \ge 0$: a lossy battery cannot end the day with more energy than it got.

Both are linear, so (i)–(iii) still hold, with sharpness relative to the restricted class.

**Proposition C3.4 (certificates).** Let $U_t = B_t + \sum_i \big(n'_{i,t} + \max_{b\in\mathcal{R}_i} b_t\big)$ be the certified per-interval upper load. For a capacity scenario $s$, let $\text{cap}_{s,t}$ be the available capacity in interval $t$ (kWh). Then for every aggregate $Q$ in the identified aggregate set:
- **unserved energy:** $\text{EUE}(Q) = \operatorname{mean}_s \sum_t (Q_t - \text{cap}_{s,t})^+ \le \text{EUE}(U)$;
- **cost:** $G(Q) \le G(U)$, where $G$ is the expected dispatch cost including VoLL.

*Proof.* $Q \le U$ in every interval. Both functions are non-decreasing in every interval's load: more demand never lowers shedding, and never lowers the cost when all unit costs are non-negative. $\blacksquare$

The per-interval maxima are not attained by one common aggregate, so these bounds are valid but not sharp. A sharp bound on $\text{EUE}$ would maximize a convex function over the set, which is a harder problem. Possible future work: an exact peak (a single maximum of $\max_t Q_t$, which is again a cone program per interval).

## 3. Safe deployment (#4)

**Rule.** Keep a menu of candidate tariffs and the logged history $\mathcal{D}$. Set the reliability limit $\bar\epsilon$ (kWh per day). In the experiment it is the EUE the day would have *without any battery action*, i.e. "certified no worse than no flexibility".
- A tariff is *certified* if $\text{EUE}(U) \le \bar\epsilon$.
- Each day, post a certified tariff, or the status quo if none is certified.
- Add the day's (schedule, price) pair to $\mathcal{D}$.

**Theorem #4.1.** Assume (S) and exact net loads.
- **(a) Safety from day one.** Every posted tariff meets the limit on the day it is posted. There is no unsafe learning phase.
- **(b) More data never hurts.** For a fixed day context (net loads, base load, capacity scenarios) and a fixed candidate:
  - every $\mathcal{R}_i$ shrinks as $\mathcal{D}$ grows;
  - so $\text{EUE}(U)$ and $G(U)$ do not increase;
  - so the certified part of a fixed menu can only grow.

*Proof.*
1. **(a)** By Theorem C3.1(ii), the true device cost is one of the admissible ones, so each true response lies in its $\mathcal{R}_i$. Then Proposition C3.4 applies.
2. **(b)** Adding a logged pair adds constraints to the system that defines $\mathcal{R}_i$ (the existing $\varphi$'s keep their constraints), so $\mathcal{R}_i$ can only shrink. The per-interval maxima, and hence $U$, do not increase. The bounds are non-decreasing in $U$. $\blacksquare$

**The pessimism trap (observed).** Rule "post the certified tariff with the lowest cost bound":
- By Proposition C3.3, the tariff the prosumers just saw has a near-zero-width set, so its cost bound is almost exact.
- Any change has a wider set and a larger cost bound.
- So this rule keeps posting the last tariff forever. It is safe, but it never learns and never improves.

Rule "take the largest certified step toward the target design" makes progress (§5). Choosing the step that shrinks the sets the most is an exploration problem, open below.

## 4. Noisy net loads

In reality $n_k$ is estimated, so the logged schedules $\hat b_k = q_k - \hat n_k$ contain errors. The pairs are then usually not exactly rationalizable.

**What the experiment does.** It uses the smallest feasible slack $\epsilon^\star$, times 1.01. This makes the set non-empty but **does not guarantee containment** (§5: 83–88% of prosumers contained).

**Proposition C3.5 (sound sets under bounded errors; stated, not yet run).** Suppose:
- each history error is bounded: $\lvert \hat n_{k,t} - n_{k,t}\rvert \le \delta$ for every logged day and interval, with $\delta$ in kWh;
- the new responses obey the power limit $\lvert b_t\rvert \le r$.

Give each Afriat inequality its own slack:
- $2\delta\lVert\pi_k\rVert_1$ for logged pairs $(k, l)$;
- $\delta\lVert\pi_k\rVert_1$ for "new supported by $k$";
- $\delta\,(\lVert a'\rVert_1 + c' T r)$ for "$k$ supported by new".

Here $\lVert x\rVert_1 = \sum_t \lvert x_t\rvert$. Then the true response lies in the resulting set. The set is still convex and still a second-order cone program.

*Proof.*
1. The true pairs satisfy (Afriat) exactly. Write $b_k = \hat b_k + e_k$ with $\lVert e_k\rVert_\infty \le \delta$.
2. Substituting, each true inequality equals the hat-version plus a term $\pi^\top(e_l - e_k)$, $\pi_k^\top e_k$ or $\pi'(b)^\top e_k$.
3. Each such term is bounded in absolute value by the stated slack (Hölder's inequality).
4. The slacks are constants, so convexity is kept. $\blacksquare$

An error in the *new* day's net load adds $\pm\delta$ to every interval of the usage range.

## 5. Numerical check (E3)

**Setup.**
- 40 prosumers; 12 logged days cycling through flat, time-of-use, dynamic and personal-reference tariffs ($c \in \{1, 0.1\}$).
- Evaluation on day 12 with a personal-reference tariff at the planner's price and reference.
- Full results are in [results/certificate_full.md](results/certificate_full.md) (763 s).

**Containment and validity.** With exact net loads:
- every true response lies in its set (100%, checked by re-solving the Afriat system with the true point);
- every realized aggregate lies inside the certified range;
- every realized EUE and cost is below its bound.

**Global sets are loose.** At $c' = 1$ with storage structure:
- mean width is 1.6 kWh per prosumer and interval;
- the certified peak is 79.6 against a realized 44.6;
- the EUE bound is 51.1 against a realized 0.

With revealed preference only, at $c' = 0.03$: width 4.7, peak 136.8. Larger curvature gives smaller sets, as Proposition C3.2 predicts.

**Local steps are tight** (Proposition C3.3). Device prices $a_\theta = (1-\theta)\,a_{\text{last}} + \theta\, a_{\text{target}}$:

| $\theta$ | mean width (kWh) | certified peak | realized peak | EUE bound |
|---|---|---|---|---|
| 0 | 0.001 | 43.9 | 43.9 | 0 |
| 0.25 | 0.53 | 55.0 | 43.7 | 0 |
| 0.5 | 0.94 | 63.7 | 43.5 | 0.84 |
| 1 | 1.63 | 79.6 | 44.6 | 51.1 |

The width grows roughly linearly in $\theta$, as the proposition predicts.

**More data, smaller sets** (Theorem #4.1(b)), with the same evaluation day, logs nested, $c' = 0.3$:

| history days | mean width | EUE bound |
|---|---|---|
| 3 | 3.38 | 1052 |
| 6 | 2.74 | 577 |
| 12 | 1.92 | 135 |

**Noisy net loads** ($\sigma = 0.02$ and $0.05$ kWh; minimal slack, not Proposition C3.5):
- the Afriat slack is 0.11–0.18;
- containment drops to 0.875 and 0.825;
- the aggregate is still inside its range.

**Deployment loop (#4), 5 days.** The menu has $\theta \in \{0, 0.25, 0.5, 1\}$ from the last posted tariff toward each day's target. Both rules respected the limit every day (realized EUE 0).

| rule | days posting $\theta > 0$ | realized cost |
|---|---|---|
| lowest cost bound | 0 of 5 (always $\theta = 0$) | the last tariff's cost (the trap) |
| largest certified step | 5 of 5 ($\theta = 0.25$) | lower than the first rule's on 4 of 5 days (e.g. 133.8 vs 136.9), higher on 1 (106.8 vs 105.4) |

Cost bounds for $\theta = 0.25$ are loose: about twice the realized cost.

## 6. Literature and novelty

| Work | What it has | What it lacks for C3 / #4 |
|---|---|---|
| Afriat 1967; Varian 1982 | Rationalization; counterfactual demand bounds for linear budgets | Quadratic (non-linear) tariffs; aggregation; reliability |
| Blundell, Browning & Crawford 2008 | Sharp convex bounds on demand responses | Linear budgets; no grid certificate |
| Brown & Calsamiglia 2007; Castillo & Freer 2023 (Remark 1) | Quasi-linear rationalization is cyclic monotonicity of the linearized data | Forecast sets for a new non-linear tariff |
| Forges & Minelli 2009 | Afriat's theorem for general budget sets | Identified sets; aggregation |
| Manski 2014; Kline & Tartari 2016 | Revealed-preference bounds for policy counterfactuals | Energy; dynamic devices |
| Saez-Gallego et al. 2016 | Inverse optimization of price-responsive consumers | Point estimates, no guaranteed sets |
| Hutchinson, Turan & Alizadeh 2023 | Safe demand-response pricing | Parametric, high-probability (not deterministic) |
| SafeOpt (Sui et al. 2015); SPIBB (Laroche et al. 2019) | Safe exploration / safe policy improvement | Revealed-preference sets as the safety model |

**Verdict.**
- **C3: partially new.**
  - Known: the rationalization test is classical, and quasi-linear cyclic monotonicity is known (Castillo & Freer).
  - Not found: the identified set for a *quadratic* personal tariff, written as one exact second-order cone program; its aggregation into a grid-reliability certificate; and the local-width result (Proposition C3.3).
- **#4: partially new.**
  - Known: safe exploration with certified models.
  - Not found: non-parametric revealed-preference sets as the safety model, which give a deterministic day-one guarantee on an EUE limit.
- **The honest limitation.** The certificate is informative only for local tariff changes (Proposition C3.3 and the data). So the natural use is *certified local steps*, for example each round of E2. This leads to the combination below.

## 7. Open problems

1. **Exploration (#4):** which certified step shrinks the sets fastest? Is there a SafeOpt-style reachability result, i.e. the planner's tariff becomes certified in finitely many days under a margin condition?
2. **Certified Pareto rounds:** certify each E2 round ([../e2_pareto_tariffs/THEORY.md](../e2_pareto_tariffs/THEORY.md)) before posting it. E2 rounds are local steps, which is exactly the regime where these sets are tight.
3. **Run Proposition C3.5** (sound sets under bounded net-load errors) and measure the price of soundness.
4. **Sharper aggregate bounds:** joint (not per-interval) worst cases for EUE and cost.

## Reproduce

```
python -m research.e3_rp_certificate.certificate --quick   # about 2.5 minutes
python -m research.e3_rp_certificate.certificate           # about 13 minutes
python -m pytest research/e3_rp_certificate -q
```

## References

- Afriat (1967). The construction of utility functions from expenditure data. *International Economic Review*.
- Blundell, Browning & Crawford (2008). Best nonparametric bounds on demand responses. *Econometrica*.
- Brown & Calsamiglia (2007). The nonparametric approach to applied welfare analysis. *Economic Theory*.
- Castillo & Freer (2023). Quasi-linear revealed preference (Remark 1), as located by our literature search.
- Forges & Minelli (2009). Afriat's theorem for general budget sets. *Journal of Economic Theory*.
- Hutchinson, Turan & Alizadeh (2023). Safe demand-response pricing, as located by our literature search.
- Kline & Tartari (2016). Bounding the labor supply responses to a randomized welfare experiment: a revealed preference approach. *American Economic Review*.
- Laroche, Trichelair & Tachet des Combes (2019). Safe policy improvement with baseline bootstrapping. *ICML*.
- Manski (2014). Identification of income–leisure preferences and evaluation of income tax policy. *Quantitative Economics*.
- Rockafellar (1970). *Convex Analysis*. Princeton.
- Saez-Gallego, Morales, Zugno & Madsen (2016). A data-driven bidding model for a cluster of price-responsive consumers of electricity. *IEEE Trans. Power Systems*.
- Sui, Gotovos, Burdick & Krause (2015). Safe exploration for optimization with Gaussian processes. *ICML*.
- Varian (1982). The nonparametric approach to demand analysis. *Econometrica*.
