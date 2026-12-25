# E3. Revealed-preference certificates (C3) and safe deployment (#4)

**One-line summary.** Prosumers minimize their bill plus an unknown convex device cost. From metered usage under past tariffs, the ISO can compute, for any new tariff, the exact set of responses consistent with *some* convex device cost. Summing these sets certifies worst-case peaks, unserved energy and cost *before* the tariff is posted (C3). Deploying only certified tariffs gives safety from day one (#4).

The finding: the sets are always valid, but they are informative only for *local* changes of the tariff. Proposition C3.3 explains why.

Code: [identified_set.py](identified_set.py) (Afriat systems and second-order cone programs), [certificate.py](certificate.py) (aggregation, certificates, the deployment loop), [test_identified_set.py](test_identified_set.py). Results: [results/certificate_full.md](results/certificate_full.md).

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

---

## 1. Setting and notation

A day has $T = 48$ half-hour intervals. Every vector has one entry per interval. One prosumer is described; its index $i$ is dropped where it is not needed, so the rows of the matrices $Q$, $D$ and $X$ are logged days. Capital letters are matrices and lowercase letters are vectors: $Q_k$ is row $k$ of $Q$ (the usage on day $k$), and $q_t$ is entry $t$ of $q$. Without a day index, $Q$, $D$ and $X$ stand for the row of a single day, and $Q_t$ is its entry in interval $t$.

| Symbol | Meaning | Units |
|---|---|---|
| $Q \in \mathbb{R}^T$ | metered usage (import positive) | kWh per interval |
| $D \in \mathbb{R}^T$ | net load: consumption minus PV, before any battery action. Estimated by the ISO (for example D3.1). | kWh per interval |
| $X = Q - D$ | device schedule: what the battery adds (charging positive) | kWh per interval |
| $x \in \mathbb{R}^T$, $y \in \mathbb{R}^T$ | a generic device schedule and a generic usage (arguments of functions and variables of programs) | kWh per interval |
| $h(x)$ | private cost of schedule $x$: wear; $+\infty$ if the battery cannot produce it. Convex. Unknown to the ISO. | money |
| $\text{bill}(y)$ | the posted tariff, a differentiable convex function of usage (assumption (D)) | money |
| $\Lambda = \nabla\text{bill}(Q)$ | effective marginal price: what the last kWh in each interval costs | money per kWh |
| $k = 1,\dots,M$ | logged days | – |
| $(X_k, \Lambda_k)$ | logged pair: schedule $X_k = Q_k - D_k$ and effective price $\Lambda_k$ on day $k$ | kWh; money per kWh |
| $\varphi_k$ | auxiliary unknown standing for $h(X_k)$ | money |
| $c' > 0$, $a' \in \mathbb{R}^T$ | the new tariff in device space: its marginal price at schedule $x$ is $\Lambda'(x) = a' + c' x$ | money per kWh$^2$; money per kWh |
| $\epsilon \ge 0$ | slack allowed in the Afriat inequalities: numerical tolerance, or measurement error (§4) | money |
| $\lVert x\rVert = \sqrt{\textstyle\sum_t x_t^2}$ | size of a vector over the day | units of $x$ |
| $b \in \mathbb{R}^T$ | inflexible base load | kWh per interval |
| $D'$, $D_i'$ | net load on the new day (of prosumer $i$) | kWh per interval |
| $q \in \mathbb{R}^T$, $\bar q \in \mathbb{R}^T$ | aggregate load, and its certified upper bound (Proposition C3.4) | kWh per interval |
| $K_{s,t}$ | available capacity in scenario $s$, interval $t$ | kWh |
| $\Xi_k \in \mathbb{R}^T$ | new marginal price at $X_k$ minus the price logged on day $k$ (Proposition C3.2) | money per kWh |
| $A_k \in \mathbb{R}^T$, $c_k$ | intercept and curvature of the tariff of logged day $k$, so that $\Lambda_k = A_k + c_k X_k$ | money per kWh; money per kWh$^2$ |
| $S_k$ | sum of the two Afriat slacks between day $k$ and the new point | money |
| $\mathcal{Q}^{T+2}$ | second-order cone of dimension $T+2$ (a set, not usage) | – |

**Device space.** A personal-reference tariff with buy = sell price $\lambda$, curvature $c$ and reference $\hat Q$ has marginal price
$$\Lambda(y) = \lambda + c\,(y - \hat Q).$$
In terms of $x$ this is $\Lambda = a + c\,x$, with $a = \lambda + c\,(D - \hat Q)$. So a tariff acts on the device only through the pair $(a, c)$.
- Flat, time-of-use and dynamic tariffs are the case $c = 0$, where $\Lambda = \lambda$.
- In the code, `device_price` computes $a$ and `device_tariff` inverts it.

**Assumptions.**

| Label | Statement |
|---|---|
| (S) | The same proper convex $h$ generated every logged day and the new one, and the prosumer best-responds: $X_k \in \arg\min_x\ \text{bill}_k(D_k + x) + h(x)$. In the simulator this holds exactly, because the battery, its initial charge and its end-of-day condition are the same every day. In reality it is an assumption: the device stays the same and only $D$ changes. |
| (D) | Every logged and new bill is differentiable: buy price = sell price in every interval. Then $\Lambda_k = \nabla\text{bill}_k(Q_k)$ is well defined. With a lower export price the bill has a kink at $Q_t = 0$, and Lemma C3.0 would need the whole subdifferential of the bill. |
| (N) | Exact net loads: the ISO knows $D_k$ and $D'$. §4 replaces this by bounded errors. |

Every result below uses (S) and (D); (N) is used until §4.

## 2. Identified sets

**Lemma C3.0 (rationalization; Afriat 1967; Rockafellar 1970, Thm 24.8).**
1. Because $\text{bill}_k(D_k + \cdot) + h$ is convex and the bill is differentiable and finite everywhere (D), $X_k$ is optimal on day $k$ if and only if $-\Lambda_k \in \partial h(X_k)$.
2. A convex $h$ with these subgradients exists if and only if there are numbers $\varphi_1,\dots,\varphi_M$ with
   $$\varphi_l \ \ge\ \varphi_k - \Lambda_k^\top(X_l - X_k) \qquad \text{for all } k, l. \tag{Afriat}$$
3. One such function is $h(x) = \max_k\big[\varphi_k - \Lambda_k^\top(x - X_k)\big]$.

The ISO needs only the posted tariff and the meter reading to compute $\Lambda_k$; no model is involved. If no $\varphi$ exists, the logs *refute* the model "a convex optimizer of its own bill". [identified_set.py](identified_set.py) `afriat_slack` returns the smallest $\epsilon$ that makes (Afriat) feasible.

**Definition (identified set).** The responses to the new tariff that some admissible $h$ could produce:

$$\mathcal{R} = \Big\{ x \ :\ \exists\,\varphi_1,\dots,\varphi_M,\varphi \text{ such that (Afriat) holds with slack } \epsilon \text{ for } \{(X_k,\Lambda_k)\}_{k\le M}\cup\{(x,\ a' + c' x)\} \Big\}.$$

**Theorem C3.1.**
- **(i) Convex, and exactly computable.** $\mathcal{R}$ is convex. Each range $\big[\min_{x\in\mathcal{R}} x_t,\ \max_{x\in\mathcal{R}} x_t\big]$ is a second-order cone program with $T + M + 2$ variables.
- **(ii) Sharp** (for $\epsilon = 0$). $x \in \mathcal{R}$ if and only if some convex $h$ explains every logged day and makes $x$ the response to the new tariff. That response is unique, because $c' > 0$.
- **(iii) Aggregates.** Prosumers have separate device costs. So the set of possible aggregate loads is the Minkowski sum $b + \sum_i (D_i' + \mathcal{R}_i)$, where $b$ is the base load and $D_i'$ the new day's net load. Its largest value in interval $t$ is $b_t + \sum_i \big(D'_{i,t} + \max_{x\in\mathcal{R}_i} x_t\big)$: $N$ independent programs per interval.

*Proof.*
1. **(i) Inequalities among logged pairs** involve only the $\varphi$'s.
2. **(i) The new point supported by a logged pair**, $\varphi \ge \varphi_k - \Lambda_k^\top(x - X_k) - \epsilon$, is linear in $(x,\varphi,\varphi_k)$.
3. **(i) A logged pair supported by the new point** reads
   $$\varphi_k \ge \varphi - (a' + c' x)^\top (X_k - x) - \epsilon \iff \varphi_k - \varphi + a'^\top(X_k - x) + c'\, x^\top X_k + \epsilon \ \ge\ c'\lVert x\rVert^2 .$$
   This is a convex quadratic $c'\lVert x\rVert^2$ bounded by an affine function, so it defines a convex set.
4. **(i) Making it a cone program.** Introduce $w$ with $w \ge \lVert x\rVert^2$. This is the second-order cone constraint $(w+1,\ 2x,\ w-1) \in \mathcal{Q}^{T+2}$. Replace $c'\lVert x\rVert^2$ by $c' w$. The replacement is exact: a smaller $w$ only loosens the constraint, and $w = \lVert x\rVert^2$ is allowed. $\mathcal{R}$ is the projection of this convex set onto $x$, so it is convex.
5. **(ii) "If".** Given a feasible point, define $h(x) = \max_j[\varphi_j - \Lambda_j^\top(x - X_j)]$ over all $M + 1$ pairs. By (Afriat), $h(X_j) = \varphi_j$ and $-\Lambda_j \in \partial h(X_j)$ for every $j$. So every logged $X_k$ is optimal on its day, and $x$ is optimal under the new tariff (Lemma C3.0, part 1). Optimality is unique because the new problem is $c'$-strongly convex.
6. **(ii) "Only if".** Take $\varphi_j = h(X_j)$ and use the subgradient inequality.
7. **(iii)** The prosumers' constraints involve disjoint variables, so the joint set is a product and its image under the sum is a Minkowski sum. A linear objective separates across prosumers. $\blacksquare$

**Proposition C3.2 (monotonicity balls: a cheap outer bound).** For each logged $k$ let
$$\Xi_k = a' + c' X_k - \Lambda_k \qquad \text{(money per kWh)}.$$
This is how much the new marginal price at $X_k$ differs from the price logged on day $k$. Let $S_k$ (money) be the sum of the slacks of the two Afriat rows between pair $k$ and the new point: $S_k = 2\epsilon$ here, larger with the noisy slacks of §4. Then
$$\mathcal{R} \subseteq \bigcap_{k}\ \mathcal{B}\!\left(X_k - \frac{\Xi_k}{2c'},\ \sqrt{\frac{\lVert \Xi_k\rVert^2}{4c'^2} + \frac{S_k}{c'}}\right),$$
where $\mathcal{B}(x, r)$ is the ball with centre $x$ and radius $r$ (kWh).

*Proof.*
1. Add the two Afriat inequalities between pair $k$ and the new point. The $\varphi$'s cancel, leaving monotonicity: $(a' + c' x - \Lambda_k)^\top(x - X_k) \le S_k$.
2. Write $a' + c'x - \Lambda_k = \Xi_k + c'(x - X_k)$. Then $c'\lVert x - X_k\rVert^2 + \Xi_k^\top(x - X_k) \le S_k$.
3. Complete the square. $\blacksquare$

The code uses the box around this intersection in two ways: as a fallback when the cone solver fails, and to clip solver output, so that reported ranges are never narrower than what is certified.

**Proposition C3.3 (why local is tight and global is loose).** Suppose the new tariff is a logged one: $(a', c') = (A_k, c_k)$ with $c_k > 0$. Then $\Xi_k = 0$, and $\mathcal{R}$ lies in a ball of radius $\sqrt{2\epsilon/c'}$ around $X_k$. With $\epsilon = 0$ it is the single point $\{X_k\}$. More generally, if $c' = c_k$, then
$$\operatorname{diam}\mathcal{R} \ \le\ \sqrt{\frac{\lVert a' - A_k\rVert^2}{c'^2} + \frac{8\epsilon}{c'}}.$$
The certified width grows at most linearly with the size of the price step $\lVert a' - A_k\rVert / c'$.

*Proof.* With $c' = c_k$ and $\Lambda_k = A_k + c_k X_k$, we get $\Xi_k = a' - A_k$. The diameter is at most twice the radius in Proposition C3.2. $\blacksquare$

**Consequence.**
- A tariff far from all logged ones has $\lVert \Xi_k\rVert / c'$ large for every $k$. Then only the other constraints (convexity across all pairs, and the structure below) limit the set.
- Logs under flat and time-of-use tariffs ($c_k = 0$) give flat marginal prices. Those are far from any personal-reference tariff with $c' > 0$.

**Optional device structure (B).** These are *assumptions*, not revealed preference. They are used in the rows labelled "RP + storage".
- **Nameplate power ratings.** The ISO knows each battery's charge and discharge ratings $r^c, r^d$ (kWh per interval), for example from the device registration. Since $x_t = (\text{charge}_t) - (\text{discharge}_t)$ with both terms non-negative and within their ratings, $-r^d \le x_t \le r^c$.
- **End-of-day charge.** The battery ends the day with at least its initial charge, and its round-trip efficiency is at most one ($\eta_c\eta_d \le 1$).
  - Then $\sum_t x_t \ge 0$: no energy is created over the day.
  - *Proof.* The stored energy changes by $\sum_t(\eta_c\,\text{charge}_t - \text{discharge}_t/\eta_d) \ge 0$. So $\sum_t \text{charge}_t \ge \sum_t\text{discharge}_t/(\eta_c\eta_d) \ge \sum_t \text{discharge}_t$.

Both restrictions are linear, so (i)–(iii) still hold, with sharpness relative to the restricted class.

An earlier version bounded the power by the largest $\lvert X_{k,t}\rvert$ seen in the logs. That is valid only if the logs happened to reach the rating, so it was replaced by the nameplate ratings.

**Proposition C3.4 (certificates).** Let $\bar q_t = b_t + \sum_i \big(D'_{i,t} + \max_{x\in\mathcal{R}_i} x_t\big)$ be the certified per-interval upper load. For a capacity scenario $s$, let $K_{s,t}$ be the available capacity in interval $t$ (kWh). Then for every aggregate $q$ in the identified aggregate set:
- **peak (sharp):** $\max_t q_t \le \max_t \bar q_t$, and some aggregate in the set attains it;
- **unserved energy:** $\text{EUE}(q) = \operatorname{mean}_s \sum_t (q_t - K_{s,t})^+ \le \text{EUE}(\bar q)$, the expected unserved energy under the ISO's capacity scenarios;
- **cost:** $G(q) \le G(\bar q)$, where $G$ is the expected dispatch cost including VoLL.

*Proof.*
1. $q \le \bar q$ in every interval.
2. **Peak.** For the interval $t^\star$ where $\bar q$ is largest, the maximizers of $x_{t^\star}$ over each $\mathcal{R}_i$ form one aggregate in the set, by Theorem C3.1(iii). It attains $\bar q_{t^\star}$.
3. **EUE and cost.** Both functions are non-decreasing in every interval's load. More demand never lowers shedding, and never lowers the cost when all unit costs and VoLL are non-negative. $\blacksquare$

**Which bounds are sharp.**
- The peak bound is sharp: it is the worst case over all responses consistent with the logs.
- The EUE and cost bounds are valid relaxations, not sharp. They add up per-interval maxima that different aggregates attain.
- A sharp EUE bound would maximize a convex function over the set, which is a harder problem (open problem 4).

## 3. Safe deployment (#4)

**Rule.** Keep a menu of candidate tariffs and the logged history $\mathcal{D}$. Set the reliability limit $\bar\epsilon$ (kWh per day). In the experiment it is the EUE the day would have *without any battery action*, i.e. "certified no worse than no flexibility".
- A tariff is *certified* if $\text{EUE}(\bar q) \le \bar\epsilon$.
- Each day, post a certified tariff, or the status quo if none is certified.
- Add the day's (schedule, price) pair to $\mathcal{D}$.

**Theorem #4.1.** Assume (S), (D) and (N); add (B) when the sets use it.
- **(a) Safety from day one.** Every posted tariff meets the limit on the day it is posted: its expected unserved energy under the ISO's capacity scenarios is at most $\bar\epsilon$. There is no unsafe learning phase. The guarantee is about this expectation, not about the outages that actually occur.
- **(b) More data never hurts.** For a fixed day context (net loads, base load, capacity scenarios) and a fixed candidate:
  - every $\mathcal{R}_i$ shrinks as $\mathcal{D}$ grows;
  - so $\text{EUE}(\bar q)$ and $G(\bar q)$ do not increase;
  - so the certified part of a fixed menu can only grow.

*Proof.*
1. **(a)** By Theorem C3.1(ii), the true device cost is one of the admissible ones, so each true response lies in its $\mathcal{R}_i$. Then Proposition C3.4 applies.
2. **(b)** Adding a logged pair adds constraints to the system that defines $\mathcal{R}_i$ (the existing $\varphi$'s keep their constraints), so $\mathcal{R}_i$ can only shrink. The per-interval maxima, and hence $\bar q$, do not increase. The bounds are non-decreasing in $\bar q$. $\blacksquare$

**The pessimism trap (observed).** Rule "post the certified tariff with the lowest cost bound":
- By Proposition C3.3, the tariff the prosumers just saw has a near-zero-width set, so its cost bound is almost exact.
- Any change has a wider set and a larger cost bound.
- So this rule keeps posting the last tariff forever. It is safe, but it never learns and never improves.

Rule "take the largest certified step toward the target design" makes progress (§5). Choosing the step that shrinks the sets the most is an exploration problem, open below.

## 4. Noisy net loads

In reality $D_k$ is estimated, so the logged schedules $\hat X_k = Q_k - \hat D_k$ contain errors. The pairs are then usually not exactly rationalizable. The effective prices $\Lambda_k$ need only the posted tariff and the meter, so they are exact.

**Two ways to handle the errors.**
- **Minimal slack (unsound).** Use the smallest slack that makes the logs rationalizable. This makes the set non-empty but **does not guarantee containment**: an earlier run contained the true response for only 83–88% of prosumers.
- **Sound slacks (Proposition C3.5).** Bound the errors, and give each Afriat row the slack that the worst error could need. This is what the code does now (§5).

| Symbol | Meaning | Units |
|---|---|---|
| $E_k = \hat D_k - D_k$, $E' = \hat D' - D'$ | net-load errors on logged day $k$ and on the new day | kWh per interval |
| $\tilde x$ | a generic value of $\tilde X$ (the variable of the programs) | kWh per interval |
| $\delta$ | bound on every net-load error: $\lvert\hat D_{k,t} - D_{k,t}\rvert \le \delta$ on logged days and $\lvert\hat D'_t - D'_t\rvert \le \delta$ on the new day | kWh per interval |
| $\tilde X = Q - \hat D'$ | the new schedule as the ISO computes it; the true one is $X = Q - D'$ | kWh per interval |
| $\lambda'$, $c'$, $\hat Q'$ | the new tariff in usage space: marginal price $\Lambda'(y) = \lambda' + c'(y - \hat Q')$ | money per kWh; money per kWh$^2$; kWh |
| $\hat a' = \lambda' + c'(\hat D' - \hat Q')$ | its device-space intercept with the estimated net load, so that $\Lambda'(Q) = \hat a' + c'\tilde X$ | money per kWh |
| $r^c$, $r^d$; $r = \max(r^c, r^d)$ | nameplate ratings of (B) | kWh per interval |
| $\bar p = \lVert\lambda' - c'\hat Q'\rVert_1 + c'\sum_t\big(\lvert\hat D'_t\rvert + r + \delta\big)$ | a bound on $\lVert\Lambda'(Q)\rVert_1$ over every response the battery can produce | money per kWh |
| $\lVert x\rVert_1 = \sum_t\lvert x_t\rvert$, $\lVert x\rVert_\infty = \max_t\lvert x_t\rvert$ | 1-norm and max-norm | units of $x$ |

**Proposition C3.5 (sound sets under bounded net-load errors).** Assume (S), (D) and (B), and that every net-load estimate, logged and new, is within $\delta$ of the truth. Build the identified set for $\tilde X$ from the estimated pairs $(\hat X_k, \Lambda_k)$ and the new marginal price $\hat a' + c'\tilde x$ at a candidate schedule $\tilde x$, with these per-row slacks:
- every row supported by logged day $k$ (towards another logged day or the new point): $2\delta\lVert\Lambda_k\rVert_1$;
- every row supported by the new point: $2\delta\bar p$;
- the structure of (B) widened by $\delta$: $-r^d - \delta \le \tilde x_t \le r^c + \delta$ and $\sum_t\tilde x_t \ge -T\delta$.

Then the true response satisfies $Q \in \hat D' + \tilde{\mathcal R}$, where $\tilde{\mathcal R}$ is the resulting set. It is still convex and still a second-order cone program. The ball of Proposition C3.2 applies with $S_k = 2\epsilon + 2\delta\lVert\Lambda_k\rVert_1 + 2\delta\bar p$.

*Proof.*
1. **The true pairs are exact.** With $\varphi_j = h(X_j)$, the true logged pairs $(X_k, \Lambda_k)$ and the true new pair $(X, \Lambda'(Q))$ satisfy (Afriat) exactly (Theorem C3.1(ii), "only if").
2. **Substitute the estimates.** Write $X_k = \hat X_k + E_k$ and $X = \tilde X + E'$, with $E_k = \hat D_k - D_k$ and $E' = \hat D' - D'$, so $\lVert E_k\rVert_\infty, \lVert E'\rVert_\infty \le \delta$.
   - A row supported by $k$ becomes its estimated version plus $-\Lambda_k^\top(E_l - E_k)$, where $E_l$ is the other point's error ($E'$ for the new point).
   - A row supported by the new point becomes its estimated version plus $-\Lambda'(Q)^\top(E_k - E')$.
3. **Bound the error terms** with Hölder's inequality.
   - $\lvert\Lambda_k^\top(E_l - E_k)\rvert \le 2\delta\lVert\Lambda_k\rVert_1$.
   - $\lvert\Lambda'(Q)^\top(E_k - E')\rvert \le 2\delta\lVert\Lambda'(Q)\rVert_1 \le 2\delta\bar p$. The last step holds because $\Lambda'(Q) = (\lambda' - c'\hat Q') + c'Q$ and $\lvert Q_t\rvert \le \lvert D'_t\rvert + r \le \lvert\hat D'_t\rvert + \delta + r$ by (B).
4. **Structure.** The true $X$ satisfies (B), and $\tilde X = X - E'$, which gives the widened rows.
5. **Convexity.** All slacks are constants, so the proof of Theorem C3.1(i) is unchanged. $\blacksquare$

The new day's error matters twice. It enters every row through $E'$, and it shifts the reported usage range by $\hat D'$. An earlier version of this note counted only the shift, with slack $\delta\lVert\Lambda_k\rVert_1$ on the new rows; that was not sufficient.

## 5. Numerical check (E3)

**Setup.**
- 40 prosumers; 12 logged days cycling through flat, time-of-use, dynamic and personal-reference tariffs ($c \in \{1, 0.1\}$).
- Evaluation on day 12 with a personal-reference tariff at the planner's price and reference.
- Full results are in [results/certificate_full.md](results/certificate_full.md) (628 s).

**Containment and validity.** With exact net loads:
- every true response lies in its set (100%, checked by re-solving the Afriat system with the true point);
- every realized aggregate lies inside the certified range;
- every realized EUE and cost is below its bound.

**Global sets are loose.** At $c' = 1$ with storage structure (B):
- mean width is 1.63 kWh per prosumer and interval;
- the certified peak is 79.4 against a realized 44.6. The peak bound is sharp (Proposition C3.4): some device costs consistent with all 12 logs would produce a peak of 79.4 under this tariff;
- the EUE bound is 51.1 against a realized 0.

With revealed preference only, at $c' = 0.03$: width 4.7, peak 136.8. Larger curvature gives smaller sets, as Proposition C3.2 predicts.

**Local steps are tight** (Proposition C3.3). Device prices $a_\theta = (1-\theta)\,a_{\text{last}} + \theta\, a_{\text{target}}$:

| $\theta$ | mean width (kWh) | certified peak | realized peak | EUE bound |
|---|---|---|---|---|
| 0 | 0.001 | 43.9 | 43.9 | 0 |
| 0.25 | 0.53 | 55.0 | 43.7 | 0 |
| 0.5 | 0.94 | 63.7 | 43.5 | 0.89 |
| 1 | 1.63 | 79.4 | 44.6 | 51.1 |

The width grows roughly linearly in $\theta$, as the proposition predicts.

**More data, smaller sets** (Theorem #4.1(b)), with the same evaluation day, logs nested, $c' = 0.3$:

| history days | mean width | EUE bound |
|---|---|---|
| 3 | 3.38 | 1052 |
| 6 | 2.75 | 577 |
| 12 | 1.92 | 138 |

**Bounded net-load errors** (Proposition C3.5, sound slacks; RP + storage, $c' = 0.3$). Every net-load estimate, logged and new, is off by an error drawn uniformly from $[-\delta, \delta]$ in each interval. The same tariffs and responses are used for every $\delta$.

| $\delta$ (kWh) | mean width | certified peak | EUE bound | true responses contained | realized EUE |
|---|---|---|---|---|---|
| 0 | 1.92 | 85.2 | 138 | 100% | 0 |
| 0.02 | 3.24 | 121.6 | 928 | 100% | 0 |
| 0.05 | 3.46 | 133.1 | 1104 | 100% | 0 |

- **Sound.** Every true response is contained at every $\delta$. The earlier minimal-slack sets missed 12–18% of prosumers.
- **The price of soundness is large.** An error of 0.02 kWh per interval, about 1% of a battery's rating, multiplies the EUE bound by 6.7. One reason is the slack $2\delta\bar p$ of the new-point rows: it must cover every response the battery could produce, not only plausible ones (open problem 5).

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
- **The honest limitation.** The certificate is informative only for local tariff changes (Proposition C3.3 and the data). So the natural use is *certified local steps*, for example each round of E2. E4 ([../e4_certified_rounds/THEORY.md](../e4_certified_rounds/THEORY.md)) builds this.

**Second audit (2026-12-16, targeted rerun).** A web search with 3-vote checks, run on Sonnet. Several sources were read only as abstracts.

| Claim | Verdict | Closest work and the difference |
|---|---|---|
| Theorem C3.1: the identified set for a new quadratic tariff is one exact SOCP | **Partially new**, medium confidence | Chambers & Echenique, "Empirical Welfare Economics", *Theor. Econ.* 20 (2025) 911–939 ([arXiv 2108.03277](https://arxiv.org/abs/2108.03277)): revealed preference plus convexity gives "counterfactual choices for a single consumer", with an iff (sharp) result, but for welfare and efficiency. Deb, Kitamura, Quah & Stoye, *REStud* 90(2) 2023 ([pdf](https://kitamura.sites.yale.edu/sites/default/files/files/DKQS.pdf)): rationalization by $U(x,-p\cdot x)$, which includes quasi-linear utility, and they say it extends to non-linear prices; their object is the welfare ranking of observed price changes. Banzhaf, NBER WP 33225 (2024): counterfactuals from revealed preference by an LP, for discrete alternatives only. Not found: quadratic tariffs, the exact projection as one SOCP, battery data. Cite Chambers–Echenique as the closest antecedent; claim a sharp, tractable specialization, not a new principle. |
| Proposition C3.4 (aggregated sharp peak and EUE certificate), Proposition C3.3 (local width), safe deployment (#4) | **New as far as found**, low confidence | No source sums identified sets over prosumers, builds a reliability certificate, or bounds the set's diameter. |

**Full-text check (2026-12-16).** Each paper below was read to the end, from text extracted from its PDF.
- **Krishnamurthy**, *Inverse Reinforcement Learning using Revealed Preferences and Passive Stochastic Optimization* ([arXiv 2507.04396](https://arxiv.org/abs/2507.04396), a monograph).
  - Its eq. (1.12) is the textbook prediction set: responses at a new *linear* budget that keep the data GARP-consistent.
  - It claims neither convexity, a computable LP/SOCP form, nor sharpness. Its "confidence intervals around these predictions" are promised but never built.
  - Thm 1.4 is the Forges–Minelli test for *known* nonlinear budgets, an LP in $(\varphi,\lambda)$.
  - Missing: quadratic tariffs, aggregation, certificates and conformal methods. **Partial on C3.1 only** (lineage); cite it.
- **Chambers & Echenique**, *Theor. Econ.* 2025. Its "counterfactual choices for a single consumer" are welfare *rankings*: is $u(x)>u(y)$ for every rationalizing $u$ (Thm 1)? It never builds a set of choices at a given new budget. Budgets are linear; the tools are LP. This is weaker prior art than the audit above said: **lineage only**.
- **Deb, Kitamura, Quah & Stoye**, *REStud* 2023.
  - It bounds compensating variation at unposted prices (Sec. 3.3), and its GAPP test extends to non-linear price systems (Sec. 4, Thm 2).
  - It never computes a set of *demands* at a new price. **Partial on C3.1 only** (lineage).
- **Verdict:** C3.1 is partially new (a sharp, tractable specialization of a known principle). Proposition C3.4, Proposition C3.3 and #4 are new, *as far as read*.
- **Newly flagged, unread (paywalled): Hoiles & Krishnamurthy**, "Nonparametric Demand Forecasting and Detection of Energy Aware Consumers", *IEEE TSG* 6(2):695–704, 2015 (doi 10.1109/TSG.2014.2376291).
  - By its abstract, it uses Afriat-type tests on Ontario time-of-day tariff data and forecasts demand under *unobserved tariffs*. This is the closest possible threat to C3.1.
  - Read it before claiming anything.

## 7. Open problems

1. **Exploration (#4):** which certified step shrinks the sets fastest? Is there a SafeOpt-style reachability result, i.e. the planner's tariff becomes certified in finitely many days under a margin condition?
2. ~~**Certified Pareto rounds:** certify each E2 round before posting it.~~ Done in E4 ([../e4_certified_rounds/THEORY.md](../e4_certified_rounds/THEORY.md)).
3. ~~**Run Proposition C3.5** and measure the price of soundness.~~ Done (§5): sound, but the bounds grow several-fold.
4. **Sharper aggregate bounds:** joint (not per-interval) worst cases for EUE and cost. The peak is already sharp.
5. **Cheaper soundness.** The slack $2\delta\bar p$ bounds $\lVert\Lambda'(Q)\rVert_1$ over every response the battery could produce. Bounding it only over the certified box, and iterating, would keep the set convex and could shrink it.

## Reproduce

```
python -m research.e3_rp_certificate.certificate --quick   # about 5 minutes
python -m research.e3_rp_certificate.certificate           # about 11 minutes
python -m pytest research/e3_rp_certificate -q
sbatch research/e3_rp_certificate/slurm/certificate.sbatch  # 5 seeds, delta up to 0.1 kWh
```

`--seed S` builds a different market, `--sections` runs a subset of {cert, local, mono, noise, loop}, and `--deltas` sets the error bounds of the noise section.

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
