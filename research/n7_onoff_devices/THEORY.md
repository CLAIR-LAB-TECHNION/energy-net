# N7: on/off devices: what survives without convexity, and an $O(T)$ result

## Bottom line

On/off appliances make a prosumer's cost non-convex (n0, Section 5). These results describe what still holds.

- **Most per-round guarantees never used convexity** (N7.1). The rounds keep every prosumer individually rational, keep the ISO's profit monotone with the identity unchanged, make social cost monotone, and stop in finitely many rounds. Each stopping point comes with a computable regret certificate.
- **The $O(T)$ theorem** (N7.2). Choose the hull price and assign personal references by Shapley–Folkman. Then every prosumer's unique best response gives a total gap to the optimum of at most
  $$\tfrac{L}{4}\,T\,\bar d^2\qquad(\text{for one appliance per prosumer: }\tfrac{L}{2}\,T\,\ell\,p^2),$$
  *independent of the number of prosumers $N$*. Each prosumer is also individually rational.
- **Uniform prices are enough only up to $T^2$, and only for generic costs. Profit-safe sticky rounds can fail outright** (N7.3).
  - If no more than $T$ prosumers can tie at once (generic costs), the uniform hull price alone gives a gap of at most $\frac L2T^2\bar d^2$, independent of $N$ (N7.3(d)). This is the smooth-cost analogue of Vujanic et al. (Automatica 2016).
  - Small random *personal price tilts*, followed by a re-solved price, make any costs generic. In the experiment this route removes herding and stays within 2× of the personal reference. It pays a tilt term that grows with $N$ and needs the price to a matching precision.
  - Under a uniform price, identical prosumers herd, with gap $\Theta(LN^2\bar d^2)$. Independent random tie-breaking reduces this to $\Theta(LN\bar d^2)$.
  - The lagged-price rounds that keep ISO profit monotone can stop at $\Theta(LN\bar d^2)$ (async) or $\Theta(LN^2\bar d^2)$ (sync).
  - So the personal reference buys three things: it needs neither generic costs nor tilts (identical prosumers are fine), it gives $T$ instead of $T^2$, and the best response is unique.
- **Novelty, checked against the literature** (last section). The counting behind $O(T)$ is classic (Shapley–Folkman), and near-convexity of aggregated on/off loads is published (Hreinsson et al., TPWRS 2021). What we did not find elsewhere is the tariff layer: a cost-free, IR implementation with the exact ISO identity. N7.3(b)–(c) and N7.4 are new but narrow. Overall this is a modest contribution.
- **The coordination step needs no private costs** (N7.4). It uses only the prosumers' best responses to linear prices near the hull price. Finding that price model-free, and doing all this round by round, are open.
- **Experiment** (Numerical check): every inequality, identity and lower bound holds on exact instances.

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## Symbols

| Symbol | Meaning | Units |
|---|---|---|
| $N$, $T$ | number of prosumers; intervals per day | – |
| $\mathcal X_i\subset\mathbb{R}^T$ | prosumer $i$'s **finite** set of feasible positions, one per on/off schedule (e.g. per start time) | kWh per interval |
| $f_i(s)$ | prosumer $i$'s private cost of option $s\in \mathcal X_i$ (discomfort) | cu |
| $Q_i\in \mathcal X_i$, $q=\sum_iQ_i$ | prosumer position; aggregate | kWh per interval |
| $Q$ | all prosumers' positions stacked, rows $Q_i$ | kWh per interval |
| $G(q)$ | ISO's cost of the aggregate; convex and differentiable, $\nabla G$ is $L$-Lipschitz | cu |
| $L$ | curvature bound of $G$ ($L_G$ in other files) | cu/kWh² |
| $W(Q)=\sum_if_i(Q_i)+G(q)$, $W^\star=\min W$ | social cost and its optimum | cu |
| $m_i(\lambda)=\min_{s\in \mathcal X_i}f_i(s)+\lambda^\top s$ | prosumer's best cost against a linear price $\lambda$ (cu/kWh) | cu |
| $\mathcal S_i(\lambda)$ | its minimizers: the prosumer's **tie set** at $\lambda$ | – |
| $\hat W^\star$ | optimum of the **hull problem**, where each prosumer may mix its options (below); $\hat W^\star\le W^\star$ | cu |
| $d(\lambda)=\sum_im_i(\lambda)-G^*(\lambda)$ | dual function; $G^*$ is the convex conjugate of $G$ | cu |
| $e_i(\lambda)=f_i(Q_i)+\lambda^\top Q_i-m_i(\lambda)$ | prosumer $i$'s regret against price $\lambda$ | cu |
| $\operatorname{diam}_i$, $\operatorname{diam}_i(\lambda)$ | diameter of $\mathcal X_i$, of $\mathcal S_i(\lambda)$ | kWh |
| $\bar d=\max_i\operatorname{diam}_i$ | bound on all diameters | kWh |
| $\mathcal D_G(x,y)=G(x)-G(y)-\nabla G(y)^\top(x-y)$ | curvature gap (Bregman divergence) of $G$; $0\le \mathcal D_G(x,y)\le\frac L2\lVert x-y\rVert^2$ | cu |
| $\theta_i$, $\theta_{is}$ | prosumer $i$'s probability vector over its options; the probability of option $s$ | – |
| $z_i$, $\sigma_i^2$ | mean and variance (mean squared distance from $z_i$) of prosumer $i$'s randomly drawn position | kWh per interval; kWh² |
| $\mathcal F$ | prosumers with more than one option of positive probability | – |
| $\mathcal U_k$ | prosumers updated in round $k$ | – |
| $w_i$, $w_i^k$ | fixed charge in prosumer $i$'s bill (in round $k$) | cu |
| $u_i^k$, $\Pi^k$ | prosumer $i$'s cost and the ISO's profit in round $k$ | cu |

**Hull problem.** Each prosumer picks a probability vector $\theta_i$ over its options:
$$\hat W^\star=\min_{\theta}\ \sum_i\sum_{s\in \mathcal X_i}\theta_{is}f_i(s)+G\Big(\sum_i\sum_{s}\theta_{is}\,s\Big),\qquad \theta_{is}\ge0,\ \sum_s\theta_{is}=1 .$$
This is convex, and equals $\min\sum_i\hat f_i(Q_i)+G(\sum_iQ_i)$ with $\hat f_i$ the convex envelope (n0's "convex hull"). Let $\hat \theta$ be a solution, $\hat q$ its aggregate and $\hat\lambda=\nabla G(\hat q)$ the **hull price**.

## N7.1 What holds without convexity

**Rounds.** These are the rounds of e4 (lagged price), with an update set:
- Round $k\ge1$ posts the price $\lambda^k=\nabla G(q^{k-1})$.
- Prosumers in an update set $\mathcal U_k$ receive the bill-neutral tariff
  $$\text{bill}_i^k(y)=\lambda^{k\top}y+\tfrac c2\lVert y-Q_i^{k-1}\rVert^2+w_i^k,\qquad w_i^k=\text{bill}_i^{k-1}(Q_i^{k-1})-\lambda^{k\top}Q_i^{k-1}.$$
  They choose $Q_i^k\in\arg\min_{s\in \mathcal X_i}f_i(s)+\text{bill}_i^k(s)$, and keep $Q_i^{k-1}$ if it is among the minimizers.
- Prosumers outside $\mathcal U_k$ keep their tariff and their position.
- Write $u_i^k=f_i(Q_i^k)+\text{bill}_i^k(Q_i^k)$ for prosumer costs and $\Pi^k=\sum_i\text{bill}_i^k(Q_i^k)-G(q^k)$ for the ISO's profit.
- *Sync:* $\mathcal U_k$ is everyone. *Async:* one prosumer per round, in round-robin order.

**Proposition N7.1.**
- (a) $u_i^k\le u_i^{k-1}$ for every prosumer and round.
- (b) $\Pi^k-\Pi^{k-1}=\tfrac c2\sum_{i\in \mathcal U_k}\lVert\Delta Q_i\rVert^2-\mathcal D_G(q^k,q^{k-1})\ \ge\ \tfrac{c-\lvert \mathcal U_k\rvert L}{2}\sum_{i\in \mathcal U_k}\lVert\Delta Q_i\rVert^2$. "Profit-safe" means $c\ge\lvert \mathcal U_k\rvert L$: $c\ge NL$ for sync, $c\ge L$ for async.
- (c) $W(Q^k)\le W(Q^{k-1})-(\Pi^k-\Pi^{k-1})$, so $W$ is non-increasing when the rounds are profit-safe.
- (d) Suppose every $\mathcal X_i$ is finite, the rounds are profit-safe, and every prosumer is in infinitely many $\mathcal U_k$. Then after finitely many rounds nobody moves.
- (e) **Certificate.**
  - For every $\lambda$: $d(\lambda)\le\hat W^\star\le W^\star$.
  - For every profile $Q$, with $\lambda=\nabla G(q)$: $W(Q)-d(\lambda)=\sum_ie_i(\lambda)$, so $W(Q)-W^\star\le\sum_ie_i(\nabla G(q))$.
  - At a point where nobody moves: $e_i\le\frac c2\,\text{dist}\big(Q_i,\mathcal S_i(\lambda)\big)^2\le\frac c2\operatorname{diam}_i^2$.

*Proof.*
- (a) *Uses: $Q_i^{k-1}\in \mathcal X_i$.* Bill neutrality gives $\text{bill}_i^k(Q_i^{k-1})=\text{bill}_i^{k-1}(Q_i^{k-1})$. The prosumer can repeat $Q_i^{k-1}$, so $u_i^k\le u_i^{k-1}$.
- (b) *Uses: $\nabla G$ is $L$-Lipschitz.*
  - For $i\in \mathcal U_k$: $\text{bill}_i^k(Q_i^k)-\text{bill}_i^{k-1}(Q_i^{k-1})=\lambda^{k\top}\Delta Q_i+\frac c2\lVert\Delta Q_i\rVert^2$.
  - Sum over $\mathcal U_k$ and subtract $G(q^k)-G(q^{k-1})=\lambda^{k\top}\Delta q+\mathcal D_G(q^k,q^{k-1})$.
  - The descent lemma gives $\mathcal D_G\le\frac L2\lVert\Delta q\rVert^2$, and Cauchy–Schwarz gives $\lVert\sum_{i\in \mathcal U_k}\Delta Q_i\rVert^2\le\lvert \mathcal U_k\rvert\sum\lVert\Delta Q_i\rVert^2$.
- (c) The bills cancel: $W=\sum_iu_i-\Pi$. Use (a).
- (d) *Uses: (a)–(c) and the stay-if-tied rule.*
  - A prosumer moves only if it strictly gains, so in a round with a move $\sum_i(u_i^k-u_i^{k-1})<0$. By (b) and (c), $W$ then strictly decreases.
  - $W$ takes finitely many values on $\prod_i\mathcal X_i$. So there are only finitely many rounds with a move.
- (e) *Uses: $G$ convex and differentiable.*
  - *Weak duality.* $s\mapsto m_i(\lambda)-\lambda^\top s$ is an affine minorant of $f_i$, so $\hat f_i(Q_i)\ge m_i(\lambda)-\lambda^\top Q_i$. Fenchel–Young gives $G(q)\ge\lambda^\top q-G^*(\lambda)$. Add, and minimize over the hull problem.
  - *Identity.* At $\lambda=\nabla G(q)$, Fenchel–Young is an equality: $G^*(\lambda)=\lambda^\top q-G(q)$. Substituting into $W(Q)-d(\lambda)$ gives $\sum_i\big(f_i(Q_i)+\lambda^\top Q_i-m_i(\lambda)\big)$.
  - *Fixed point.* $Q_i$ minimizes $f_i(s)+\lambda^\top s+\frac c2\lVert s-Q_i\rVert^2$, so for every $\tilde s\in \mathcal S_i(\lambda)$: $f_i(Q_i)+\lambda^\top Q_i\le m_i(\lambda)+\frac c2\lVert\tilde s-Q_i\rVert^2$. $\blacksquare$

**Remark.** The certificate in (e) needs no $f_i$ beyond the prosumer's own regret. Its bound $\frac c2\sum_i\operatorname{diam}_i^2$ grows linearly in $N$. N7.3 shows that this growth is real.

## N7.2 Shapley–Folkman accuracy with personal references (the $O(T)$ theorem)

**Theorem N7.2.** Let $\mathcal X_i$ be finite and $G$ convex with $L$-Lipschitz gradient.
- (a) **At most $T$ prosumers need to mix.** Some hull solution $\theta^\circ$ puts positive weight only on options in $\mathcal S_i(\hat\lambda)$, and has at most $T$ prosumers with more than one positive weight. Call these prosumers $\mathcal F$.
- (b) **Rounding.** For each $i\in \mathcal F$, draw $Q_i^\circ=s$ with probability $\theta^\circ_{is}$, independently. Every other prosumer takes its single option. Then for every draw
  $$W(Q^\circ)-\hat W^\star=\mathcal D_G(q^\circ,\hat q),$$
  and
  $$\mathbb E\,W(Q^\circ)-W^\star\ \le\ \mathbb E\,W(Q^\circ)-\hat W^\star\ \le\ \frac L2\sum_{i\in \mathcal F}\sigma_i^2\ \le\ \frac L4\,T\,\max_i\operatorname{diam}_i(\hat\lambda)^2,$$
  where $\sigma_i^2=\sum_s\theta^\circ_{is}\lVert s-z_i\rVert^2$ and $z_i=\sum_s\theta^\circ_{is}s$. Some draw does at least as well as the mean. For quadratic $G$, the middle inequality is an equality.
- (c) **Implementation and IR.** Post the price $\hat\lambda$, the personal reference $\hat Q_i=Q^\circ_i$, any curvature $c>0$, and the bill-neutral charge $w_i=\text{bill}_i^0(Q_i^0)-\hat\lambda^\top Q_i^0-\frac c2\lVert Q_i^0-Q_i^\circ\rVert^2$, where $Q^0$ is the status quo. Then $Q^\circ_i$ is prosumer $i$'s *unique* best response. The prosumer's cost falls by at least $\frac c2\lVert Q_i^0-Q_i^\circ\rVert^2$.
- (d) **ISO.** The ISO's profit change is
  $$\Pi-\Pi^0=\mathcal D_G(q^0,\hat q)-\mathcal D_G(q^\circ,\hat q)-\tfrac c2\sum_i\lVert Q_i^0-Q_i^\circ\rVert^2 .$$
  Every term is known before posting.

*Proof.*
- **Step 0: weights sit on tie sets.** *Uses: $G$ convex and differentiable.* The hull objective is convex in $\theta$, and its derivative in $\theta_{is}$ is $f_i(s)+\hat\lambda^\top s$. First-order optimality over a product of simplices puts positive weight only on minimizers of this derivative in each block, i.e. on $\mathcal S_i(\hat\lambda)$.
- **(a)** This is Shapley–Folkman, by basic solutions. Consider
  $$\mathcal P=\Big\{\theta\ge0:\ \sum_s\theta_{is}=1\ \forall i,\ \sum_{i,s}\theta_{is}s=\hat q,\ \theta_{is}=0\text{ for }s\notin \mathcal S_i(\hat\lambda)\Big\},$$
  which contains $\hat \theta$ by Step 0.
  - On $\mathcal P$, $\sum_{i,s}\theta_{is}f_i(s)=\sum_{i,s}\theta_{is}\big(m_i(\hat\lambda)-\hat\lambda^\top s\big)=\sum_im_i(\hat\lambda)-\hat\lambda^\top\hat q$, a constant. The $G$-term is also constant, because the aggregate is fixed. So every point of $\mathcal P$ is a hull optimum.
  - A vertex $\theta^\circ$ of $\mathcal P$ has at most $N+T$ positive coordinates, one per equality row.
  - Every prosumer needs at least one positive coordinate, so at most $T$ prosumers have two or more.
- **(b)**
  - Every $Q^\circ_i$, and every $s$ with $\theta^\circ_{is}>0$, lies in $\mathcal S_i(\hat\lambda)$. So $f_i(Q^\circ_i)+\hat\lambda^\top Q^\circ_i=m_i(\hat\lambda)=\sum_s\theta^\circ_{is}\big(f_i(s)+\hat\lambda^\top s\big)$.
  - Summing over $i$: $\sum_if_i(Q_i^\circ)-\sum_{i,s}\theta^\circ_{is}f_i(s)=-\hat\lambda^\top(q^\circ-\hat q)$.
  - Adding $G(q^\circ)-G(\hat q)$ gives $\mathcal D_G(q^\circ,\hat q)\le\frac L2\lVert q^\circ-\hat q\rVert^2$.
  - $q^\circ-\hat q=\sum_{i\in \mathcal F}(Q_i^\circ-z_i)$ is a sum of independent, mean-zero terms. So its expected squared norm is $\sum_{i\in \mathcal F}\sigma_i^2$.
  - Finally, $\sigma_i^2=\frac12\mathbb E\lVert y-y'\rVert^2\le\frac12\operatorname{diam}_i(\hat\lambda)^2$ for independent copies $y,y'$ of $Q_i^\circ$, and $\lvert \mathcal F\rvert\le T$.
- **(c)**
  - *Uniqueness.* For $s\ne Q_i^\circ$: $f_i(s)+\hat\lambda^\top s+\frac c2\lVert s-Q_i^\circ\rVert^2\ge m_i(\hat\lambda)+\frac c2\lVert s-Q_i^\circ\rVert^2>f_i(Q_i^\circ)+\hat\lambda^\top Q_i^\circ$.
  - *IR.* The new cost is $m_i(\hat\lambda)+w_i$. Because $f_i(Q^0_i)+\hat\lambda^\top Q_i^0\ge m_i(\hat\lambda)$, the old cost $u_i^0=f_i(Q_i^0)+\hat\lambda^\top Q_i^0+\frac c2\lVert Q_i^0-Q_i^\circ\rVert^2+w_i$ is at least the new cost plus $\frac c2\lVert Q_i^0-Q_i^\circ\rVert^2$.
- **(d)**
  - Bills change by $\hat\lambda^\top(q^\circ-q^0)-\frac c2\sum_i\lVert Q_i^0-Q_i^\circ\rVert^2$.
  - Subtract $G(q^\circ)-G(q^0)$.
  - Expand $G(q^0)-G(q^\circ)+\hat\lambda^\top(q^\circ-q^0)=\mathcal D_G(q^0,\hat q)-\mathcal D_G(q^\circ,\hat q)$. $\blacksquare$

**Reading.**
- *Device form.* Suppose prosumer $i$'s options are placements of one appliance drawing $p_i$ kWh per interval for $\ell_i$ intervals. Two placements differ in at most $2\ell_i$ entries, each by $p_i$, so $\operatorname{diam}_i^2\le2\ell_ip_i^2$. The bound becomes $\frac L2\,T\max_i\ell_ip_i^2$: half an appliance-run's worth of curvature cost per interval of the day, whatever $N$ is.
- *Realistic scaling.* If the system grows with $N$ at fixed prices, then $L\propto1/N$, and the total gap itself vanishes like $T/N$.
- *Why the randomization.* Picking arbitrary options for the $\le T$ mixing prosumers gives only $\lVert q^\circ-\hat q\rVert\le T\bar d$, i.e. a bound of $\frac L2T^2\bar d^2$. Independent rounding replaces $T^2$ by $T$; this is Starr's argument.
- *Role of $c$.* Here $c$ only needs to be positive: it breaks ties in favour of the assigned option. A small $c$ leaves the ISO almost all of $\mathcal D_G(q^0,\hat q)$ in (d).

## N7.3 Lower bounds: uniform prices and profit-safe sticky rounds

**Two instances.** Both have $T=2$ and an even $N$. Each prosumer runs one unit of energy in interval 1 or 2, so $\mathcal X_i=\{e_1,e_2\}$ and $\operatorname{diam}_i^2=2$. The ISO's cost is $G(q)=\frac L2\lVert q\rVert^2$.
- **Herd** $H_N$: every $f_i\equiv0$. Then $W^\star=\hat W^\star=LN^2/4$, at a 50/50 split.
- **Pairs** $P_N$: half the prosumers have $f(e_1)=0$ and $f(e_2)=\beta$; the other half the reverse; $0<\beta$ (cu). Then $W^\star=\hat W^\star=LN^2/4$, with everyone at its preferred slot.

**Proposition N7.3.**
- (a) *Uniform tariffs.* On $H_N$, consider any tariff that treats the identical prosumers identically.
  - With a common deterministic tie-breaking rule, everyone picks the same slot and $W-W^\star=LN^2/4$.
  - With independent fair coin flips, $\mathbb E\,W-W^\star=LN/4$.
  - N7.2 has no mixing prosumer here, and its gap is $0$.
- (b) *Sync lagged rounds* on $H_N$, starting with everyone in slot 1.
  - If $c\ge NL$ (profit-safe), nobody ever moves and the gap stays $LN^2/4$.
  - If $c<NL$, everyone switches every round, $W$ never improves, and the ISO loses $N(NL-c)$ per round.
- (c) *Any lagged rounds* on $P_N$, starting with everyone at its worse slot and with $c\ge \beta$ (sync or async, any update order): nobody ever moves, and the gap is $N\beta$.
  - Async profit-safety allows $c=L$. As $\beta\uparrow L$ the gap tends to $NL=\frac L2\sum_i\operatorname{diam}_i^2$, which equals N7.1(e)'s bound, so that bound is tight.
  - N7.2 gives gap $0$ here: there are no ties at $\hat\lambda$.

*Proof.*
- (a)
  - Identical prosumers with identical tariffs have identical tie sets and pick the same element of them.
  - For the coin flips, let $M\sim\text{Bin}(N,\frac12)$ count the prosumers in slot 1. Then $W=\frac L2\big(M^2+(N-M)^2\big)=L(M-\frac N2)^2+\frac{LN^2}4$, and $\mathbb E(M-\frac N2)^2=N/4$.
- (b)
  - The price is $\lambda=L(N,0)$. Staying costs $LN$; switching costs $0+\frac c2\lVert e_2-e_1\rVert^2=c$. Prosumers stay exactly when $c\ge LN$.
  - After a switch the state is the mirror image, so prosumers switch back.
  - By N7.1(b), the ISO's change is $\frac c2\cdot2N-\frac L2\cdot2N^2=N(c-NL)$.
- (c)
  - The aggregate is $(N/2,N/2)$, so $\lambda=\frac{LN}2(1,1)$.
  - Staying costs $\beta+\frac{LN}2$; moving costs $\frac{LN}2+c$. So prosumers stay when $\beta\le c$. The price never changes.
  - $W=\frac{LN^2}4+N\beta$. $\blacksquare$

**When a uniform price is enough.** The herd is the worst case because its prosumers tie *exactly*. Generic costs rule this out.

**Proposition N7.3(d) (generic costs).** Assume the costs are in *general position*: for any $k>T$ distinct prosumers, and any two distinct options $s_i\ne s_i'$ in each $\mathcal X_i$, the $k$ equations
$$\lambda^\top(s_i-s_i')=f_i(s_i')-f_i(s_i)$$
have no common solution $\lambda\in\mathbb R^T$ (cu/kWh). Then:
- At any price $\lambda$, at most $T$ prosumers have more than one option in $\mathcal S_i(\lambda)$.
- Under the uniform price $\hat\lambda$, *any* choice of best responses $Q_i\in \mathcal S_i(\hat\lambda)$ satisfies
  $$W(Q)-\hat W^\star=\mathcal D_G(q,\hat q)\ \le\ \frac L2\Big(\sum_{i:\,\lvert \mathcal S_i(\hat\lambda)\rvert\ge2}\operatorname{diam}_i(\hat\lambda)\Big)^2\ \le\ \frac L2\,T^2\max_i\operatorname{diam}_i(\hat\lambda)^2 .$$
- General position holds with probability 1 if each value $f_i(s)$ carries an independent, continuously distributed perturbation.

*Proof.*
- *At most $T$ ties.* *Uses: general position.* A prosumer ties at $\lambda$ when $f_i(s)+\lambda^\top s=f_i(s')+\lambda^\top s'$ for two distinct options, which is one equation of the displayed form. If more than $T$ prosumers tied at $\lambda$, then $\lambda$ would solve more than $T$ such equations.
- *Gap.* *Uses: $G$ convex, differentiable, $\nabla G$ $L$-Lipschitz.*
  - The identity in the proof of N7.2(b) used only $Q_i\in \mathcal S_i(\hat\lambda)$ and a hull solution supported on tie sets. Take $\hat \theta$, supported on tie sets by Step 0, with prosumer means $z_i\in\operatorname{conv}\mathcal S_i(\hat\lambda)$.
  - An untied prosumer has $\mathcal S_i(\hat\lambda)=\{Q_i\}$, so $Q_i=z_i$. A tied one has $\lVert Q_i-z_i\rVert\le \operatorname{diam}_i(\hat\lambda)$.
  - Apply the triangle inequality to $q-\hat q=\sum_{\text{tied}}(Q_i-z_i)$, then the descent lemma.
- *Probability 1.* Fix the prosumers and the pairs. The rows $(s_i-s_i')^\top$ span a subspace of $\mathbb R^k$ of dimension at most $T<k$. The right-hand side has independent coordinates, each with a density, so it lies in that subspace with probability 0. There are finitely many choices. $\blacksquare$

*Evidence.* On the "all distinct" instances only 9–19 prosumers tie on average, below $T=24$, and the uniform price is about as accurate as the personal reference (Results table). On "5 types" ties are exact and the uniform price herds.

**Consequence.**
- Profit-safe lagged rounds can stop at $\Theta(NL\bar d^2)$ (async) or $\Theta(N^2L\bar d^2)$ (sync).
- A uniform price is enough, up to $T^2$, only when ties are rare (d). Identical prosumers, e.g. one appliance model on factory settings, make exact ties common. Then (a) applies.
- The personal reference covers both cases. The ISO assigns *which* tied prosumers go where, N7.2 needs no genericity, and the bound has $T$ instead of $T^2$.

**Remark (perturbation route).** The ISO can create general position itself, as Vujanic et al.'s footnote suggests and in the spirit of Dalkilic et al.'s randomized prices.
- *Mechanism.*
  - Draw personal tilts $\delta_i\in\mathbb R^T$ (cu/kWh), independent across prosumers, each with a density.
  - Let $W_\delta(Q)=W(Q)+\sum_i\delta_i^\top Q_i$ be the tilted social cost, with hull optimum $\hat W^\star_\delta$ and hull price $\lambda_\delta$.
  - Bill prosumer $i$ the linear personal price $\lambda_\delta+\delta_i$. Its best responses are then exactly the tie sets of the tilted problem at $\lambda_\delta$.
- *Generic.* In the equation for a pair $(s_i,s_i')$, the right side gains $\delta_i^\top(s_i'-s_i)$. This term has a density (because $s_i\ne s_i'$) and is independent across prosumers. So the tilted costs are in general position with probability 1, and (d) applies to them.
- *Gap.* With $z_i$ the prosumer means of the untilted hull solution $\hat \theta$:
  $$W(Q)-\hat W^\star\ \le\ \big[W_\delta(Q)-\hat W^\star_\delta\big]+\sum_i\delta_i^\top(z_i-Q_i)\ \le\ \frac L2T^2\max_i\operatorname{diam}_i^2+\sum_i\lVert\delta_i\rVert \operatorname{diam}_i .$$
  - *Proof.* $W(Q)=W_\delta(Q)-\sum_i\delta_i^\top Q_i$. Evaluating the tilted hull objective at $\hat \theta$ gives $\hat W^\star_\delta\le\hat W^\star+\sum_i\delta_i^\top z_i$. Then apply (d) to the bracket. $\blacksquare$
- *Cost of the route.* The last term grows with $N$, so the tilts must be small. Small tilts in turn need $\lambda_\delta$ to a matching precision, since only the tilts separate tied prosumers.
  - In the experiment, tilts of $10^{-3}$ times the price fell within the solver's tolerance on the $N=1000$ herd (3 prosumers "tied", with $T=2$). Tilts of $10^{-2}$ fixed it.
- *Tilts at the untilted price $\hat\lambda$ do not help.* On the herd they reduce to coin flips. On random instances they do no better than random tie-breaking.

## N7.4 The coordination step needs only best responses

**Proposition N7.4.** Suppose the ISO knows $\hat\lambda$ and $G$, and $\nabla G$ is invertible, so the ISO can compute $\hat q=(\nabla G)^{-1}(\hat\lambda)$. Then the ISO can compute a $\theta^\circ$ with the properties of N7.2(a), without knowing any $f_i$:
1. **Reveal the tie sets.** Query every prosumer's best response to the linear prices $\hat\lambda+\varepsilon v_r$, for random directions $v_r$ and a small $\varepsilon>0$. These are unbilled queries, like the bids of e2's C2.4.
2. **Solve an LP.** Find a vertex of $\{\theta\ge0:\ \sum_s\theta_{is}=1,\ \sum_{i,s}\theta_{is}s=\hat q\}$, with $\theta$ supported on the revealed points.

*Proof.*
- **Each response is a tie point.** Let $\gamma_i>0$ be prosumer $i$'s gap between $m_i(\hat\lambda)$ and its best option outside $\mathcal S_i(\hat\lambda)$ (positive because $\mathcal X_i$ is finite). If $\varepsilon\lVert v_r\rVert \operatorname{diam}_i<\gamma_i$, the response to $\hat\lambda+\varepsilon v_r$ lies in $\mathcal S_i(\hat\lambda)$ and minimizes $v_r^\top s$ over it.
- **All vertices are eventually revealed.** Each vertex of $\operatorname{conv}\mathcal S_i(\hat\lambda)$ minimizes $v^\top s$ for a set of directions $v$ of positive measure. So random directions reveal all vertices with probability tending to 1. The hull points $z_i$ are convex combinations of these vertices, so the LP is feasible.
- **No costs are needed.** Every revealed point has the same tilted cost $m_i(\hat\lambda)$. So, exactly as in N7.2(a), every feasible $\theta$ is a hull optimum, and a vertex has at most $T$ mixing prosumers. $\blacksquare$

**Open.**
- (i) *Finding $\hat\lambda$ model-free.* Dual ascent on $d$ using best responses converges only approximately. With an approximate price, the tilt errors add a term that can grow with $N$ unless the price error is $O(1/N)$; an $\varepsilon$-version of N7.2 is not proved.
- (ii) *A round-by-round version.* We have no rounds that keep IR and ISO profit in every round *and* reach $O(T)$; N7.3 rules out the plain sticky rounds.
- (iii) *Mixed devices.* N7.1 holds verbatim for compact $\mathcal X_i$ (e.g. battery plus appliance), except (d). Shapley–Folkman holds for arbitrary sets, but the vertex argument of N7.2(a) and the LP of N7.4 need finite $\mathcal X_i$ or a polyhedral description.

## Novelty status (checked 2026-12-15)

**How checked.** About 15 web searches, then the closest papers. Read depth varies and is stated per source:
- *main parts read:* Vujanic et al.; Falsone et al.; Udell–Boyd; Azizan et al.;
- *abstract or summary only:* the others;
- *not accessible:* Hreinsson (dissertation) and Flath–Gottwalt (beyond the abstract).

Starr, Aubin–Ekeland, Bertsekas et al. and Gribik–Hogan–Pope are cited from memory; they are standard.

**Verdict per claim.**

| Claim | Verdict | Closest work and the difference |
|---|---|---|
| N7.1(a)–(c): IR, ISO profit identity, monotone $W$ without convexity | **Known ingredients.** Not a contribution on its own. | These are e4's identities, and they never used convexity. Lineage: planning procedures (utility monotone along the path) and Dalkilic et al.'s proximal charge (COUP). |
| N7.1(d): finite termination | **Known.** | Finite improvement in (mixed-integer) potential games: Sagratella 2017; Cenedese et al. 2019 (sequential best response for EV charging reaches an $\varepsilon$-equilibrium); Fabiani et al. 2022 (proximal-like best responses for mixed-integer games). Ours adds only IR and the profit identity. |
| N7.1(e): regret certificate | **Standard.** | Weak duality plus Fenchel–Young. The fixed-point bound $\frac c2\operatorname{diam}_i^2$ is one line. |
| N7.2(a): at most $T$ mixing prosumers | **Classic.** | Starr 1969; Aubin–Ekeland 1976; Bertsekas et al. 1983 (unit commitment). Basic-solution form: Udell–Boyd 2016, Bi–Tang (refined), and Vujanic et al. 2016, Thm 2.5 (at most $m$ agents differ from the LP relaxation, $m$ = coupling constraints). |
| N7.2(b): rounding identity $W-\hat W^\star=\mathcal D_G$ and the $\frac L2\sum \sigma_i^2$ bound | **Probably folklore; not found stated.** | This is Starr's variance argument with a smooth coupling cost. The papers above have linear costs, where worst-case selection already gives a bound linear in $m$ and the $T$-versus-$T^2$ question does not arise. Udell–Boyd randomize differently: a random linear objective picks an extreme point. |
| N7.2(c)–(d): tariff implementation with unique best response, IR, exact ISO identity, no costs needed given $\hat\lambda$ | **Partially new, about 60%.** | IP pricing (O'Neill et al. 2005) and convex-hull pricing (Gribik–Hogan–Pope 2007; Borokhov's modified version) dispatch and pay uplift, and need bids. Azizan et al. 2020 design personalized payments, but the operator knows the costs. Our assigned points lie in the tie sets, so each prosumer's lost opportunity cost at $\hat\lambda$ is zero and no uplift is needed. This follows from convex-hull pricing theory. The quadratic reference that makes the assignment strict, IR against the status quo, and the ISO identity we did not find. |
| N7.3(a): herding under uniform prices | **Known in spirit.** | Dalkilic et al. 2014/2017 (randomized and proximal prices against synchronization); Flath–Gottwalt 2016 (desynchronized posted prices; abstract only); Vujanic et al. Example 2.6 (selection fails without uniqueness). The numbers $LN^2/4$ and $LN/4$ are one-line calculations, used here as baselines. |
| N7.3(d): uniform price enough for generic costs | **Not ours.** | The smooth-cost analogue of Vujanic et al. Thm 2.5 with their Assumption 2.4 (unique LP and dual solutions). Their footnote: degeneracy "can always be avoided by adding negligible perturbations". |
| Assigning *which* tied prosumers go where | **Known for identical devices.** | Abdelghany et al. 2020 assign tied identical deferrable loads by random numbers and an auctioneer cutoff, with a start-count error independent of $N$ (summary only). No IR guarantee; budget balance only in expectation. Ours covers heterogeneous options and gives IR in every instance. |
| N7.3(b)–(c): lower bounds for profit-safe lagged rounds, tightness of N7.1(e) | **New, narrow.** | They concern our own rounds; no comparable mechanism has a profit-safety condition. |
| N7.4: tie sets from best responses at perturbed prices, then a vertex LP | **Minor, about 50%.** | The ingredients are standard: primal recovery in dual decomposition, and a random linear objective to pick a vertex (Udell–Boyd), as well as perturbation (Vujanic et al.). Running the vertex LP on the operator's side from revealed points we did not find. |

**Not yet ruled out.**
- ~~Hreinsson (ASU dissertation)~~ Checked on 2026-12-16; see the second audit below.
- Gatsis–Giannakis, CDC 2011: residential demand response with interruptible tasks, where the duality gap vanishes in discrete time (abstract). This shows that Lagrangian pricing for on/off residential loads is known.

**Second audit (2026-12-16).** This was a web search with 3-vote checks, run on Sonnet.
- **Hreinsson, Scaglione, Alizadeh & Chen**, "New Insights From the Shapley–Folkman Lemma on Dispatchable Demand in Energy Markets", *IEEE Trans. Power Syst.* 36(5):4028–4041, 2021 ([doi 10.1109/TPWRS.2021.3065913](https://doi.org/10.1109/TPWRS.2021.3065913)). This is the journal version of the ASU dissertation. Checked from the abstract and reference list only; the full text is closed and the dissertation PDF now returns 404.
  - **What it has:** aggregates of convex and non-convex demand-response loads (deferrable appliances, TCLs) are approximately convex in both action set and cost, and strictly convex under mild conditions. It uses this to justify reduced-order convex aggregate models (a polytope and an ellipsoid) passed to the system operator.
  - **What its abstract and references lack:** prices or tariffs that steer individual prosumers to a Shapley–Folkman point, personal references, bill-neutral charges, IR and private costs.
  - **Consequence:** near-convexity of the aggregate (N7.2(a)) is **known** in this exact setting, so cite it next to Starr. N7.2(c)–(d) stay **partially new**.
  - **Risk:** if the full text has a Udell–Boyd-type bound, the bound in N7.2(b) is also known. Read it (e.g. via the Technion library) before submitting.
- **Liu, Oudjane & Wan**, [arXiv 2011.12604](https://arxiv.org/abs/2011.12604) (vote 2–1): approximate pure Nash equilibria with $\varepsilon=O(1/n^\gamma)$ per player in large non-convex aggregative games, including a demand-side management example. That is a per-player $\varepsilon$, not a total social-cost gap $O(T)$ independent of $N$, and there is no tariff design. Cite as related.

**Full-text check (2026-12-16).**
- **Liu, Oudjane & Wan**, read to the end.
  - Every result bounds a per-player *Nash deviation*, $O(n^{-\gamma})$, under Hölder costs (Prop. 2.4, Thm 2.7, Thm 3.3). None bounds a social-cost gap.
  - Shapley–Folkman is applied in the aggregate space (dimension $q$ in their notation) ("$x_i\in S_i$ except for at most $q$ values of $i$" in their notation, Lemma 5.4) to round an equilibrium of the convexified game.
  - Their EV example has the bill (endogenous average-cost prices) plus a comfort term $\gamma_i\lVert l_i-l_i^{\text{ref}}\rVert^2$ inside each player's own cost. No operator designs a tariff.
  - **Overlap:** partial on N7.2(a) (the same rounding tool); none on N7.2(b)–(d), N7.3.
- **Abdelghany, Tindemans, de Weerdt & La Poutré** (*SEGAN* 2020), read to the end.
  - Tie-breaking by random numbers and a broadcast cutoff, verified (Sec. 2.3).
  - The deviation bound counts *started devices*: $-D-1\le n_t-n_t^\star\le D$ in their notation (Cor. 9), "independent of the total number of devices". It is not a cost bound.
  - Budget balance holds only "in expectation" (prose). There is no IR theorem.
  - Thm 4: the cost-optimal allocation is a Nash equilibrium when marginal cost is affine.
  - **Overlap:** partial on N7.3(a) (herding recognized and fixed by random ties, with no loss formula); none otherwise.
- **Gatsis & Giannakis** (CDC 2011), read to the end.
  - The problem has *one* prosumer and exogenous prices, with on/off sets $\{0\}\cup[p_{\min},p_{\max}]$.
  - Duality gap: zero in continuous time (Prop. 1, proof in an unpublished manuscript); $O(1/N)$ in the number of *time steps* (Prop. 2).
  - Primal recovery from dual prices is left open: "an issue that requires further research".
  - **Overlap:** none on our claims. It is a loose antecedent only.
- **Still unread (blocked):**
  - **Hreinsson et al.**: the ASU PDF returns an empty response, and TPWRS is paywalled. This remains the main risk for N7.2(b).
  - **Flath & Gottwalt 2016**: Springer redirects to a login page, and CORE returns 403.


**Open item (i).** Falsone et al. 2019 (decentralized MILP; agents report only their resource use; finite-time feasibility by adaptive tightening) and Vujanic et al. 2016 are the starting points for finding $\hat\lambda$ model-free. Both assume linear costs and hard constraints, not a smooth $G$.

**What a paper could claim.** "A cost-free, IR tariff that implements a Shapley–Folkman point with gap $O(LT\bar d^2)$, needing neither generic costs nor uplift. A uniform price needs generic costs, or random personal tilts with a precisely re-solved price, and gives $O(LT^2\bar d^2)$. Profit-safe sticky rounds can stall at $\Theta(N)$." The counting is classic. The claim rests on the tariff layer and the $T$-versus-$T^2$, genericity-free comparison.

## Numerical check

See `onoff.py` and `results/`. Instances use exact enumeration of every best response. Every gap is measured against the certified lower bound $d(\hat\lambda)\le\hat W^\star\le W^\star$, so reported gaps over-state the true ones.

`test_onoff.py` asserts:
- N7.3(a)–(c) exactly on $H_N$ and $P_N$;
- $\lvert \mathcal F\rvert\le T$, and the mean of the rounding within 4 standard errors of $\frac L2\sum_{i\in \mathcal F}\sigma_i^2$;
- unique implementation, IR, and the profit identity of N7.2(c)–(d);
- N7.1(a)–(e) for sync and async rounds;
- N7.4's construction from best responses only;
- the perturbation route (Remark after N7.3(d)): at most $T$ tied prosumers and a gap within the bound, on the herd ($N=200$, 10 draws, gap $\le4L$ against coin flips' $N/4$) and on a random instance.

**Results** (`results/onoff_seeds012.md`). The setup:
- $T=24$; one appliance per prosumer (1–3 kWh per interval, for 1–3 intervals, start window of 4–17 intervals); $G(q)=\frac a2\lVert b+q\rVert^2$ with base load $b$ (kWh per interval) and $a=0.2/N$, so $L=a$ and prices stay $O(1)$.
- 3 seeds per cell; "5 types" means many identical prosumers.
- Gaps are total cu over all prosumers.

| setting | $N$ | mixing prosumers $\lvert \mathcal F\rvert$ / $T$ | uniform $\hat\lambda$, common tie-break | personal reference (N7.2), mean | N7.2 bound | sync rounds, $c=NL$ | async rounds, $c=L$ |
|---|---|---|---|---|---|---|---|
| all distinct | 25 | 9.3 / 24 | 0.160 | 0.101 | 1.48 | 2.42 (status quo) | 0.069 |
| all distinct | 400 | 19.0 / 24 | 0.013 | 0.0085 | 0.108 | 25.6 (status quo) | 0.0052 |
| 5 types | 25 | 9.7 / 24 | 1.53 | 0.114 | 1.55 | 5.73 (status quo) | 0.081 |
| 5 types | 400 | 15.0 / 24 | 24.6 | 0.0087 | 0.097 | 91.7 (status quo) | 0.0037 |

- **N7.2 holds as an identity.**
  - At most 19 of 24 prosumers mix ($\lvert \mathcal F\rvert\le T$ in all 30 instances).
  - The mean gap of the rounding matches $\frac L2\sum_{i\in \mathcal F}\sigma_i^2$ within Monte-Carlo error.
  - It stays below the bound, which is about 10–15 times loose.
  - The tariff implements the rounded point exactly, and every prosumer gains.
  - The ISO identity holds to $10^{-12}$, and the ISO gains in every instance (at least 0.38 cu).
  - The total gap falls like $1/N$, as $L\propto1/N$ predicts. Against the certified lower bound, it shows $W^\star-\hat W^\star\le0.003$ cu at $N=400$.
- **Uniform prices with many identical prosumers herd.** The gap grows linearly in $N$ (1.5 to 24.6 cu), i.e. $\Theta(LN^2)$.
  - With all prosumers distinct, ties are rare: 9–19 tied prosumers on average, below $T$. Then even the uniform price is accurate, as N7.3(d) predicts. The personal reference matters when prosumers are alike.
- **The perturbation route works** (Remark after N7.3(d); tilts of $10^{-3}$ times the mean price; table A2 in the results file).
  - With 5 types it removes herding: the gap falls from 0.127 to 0.015 cu ($N=25\to400$), against 1.5 to 24.6 for the uniform price.
  - It stays within 1.1–2.0 times the personal reference in every cell, and at most 20 of 24 prosumers tie.
  - The control, tilts at the untilted price, does no better than random tie-breaking (0.61 to 7.8 cu with 5 types).
  - Every gap is within its bound. The bound is loose (1.0–5.9 cu), mostly because of the $T^2$ factor.
- **The model-free construction (N7.4)** matches the model-based one: the aggregate residual is at most $3\times10^{-5}$ kWh.
- **Rounds.** N7.1(a)–(e) hold in all 30 instances: IR, the identity to $10^{-12}$, monotone $W$, termination, and the certificate.
  - *Sync profit-safe rounds never move:* every gap equals the status quo.
  - *Async profit-safe rounds reach gaps as small as N7.2* on these random instances. They have no worst-case guarantee, as below.
  - *Sync rounds with $c=L$* are not profit-safe. They oscillate, the ISO loses up to 553 cu in a round, and $W$ rises.
- **Worst cases.** These are exact, in units of $L$ kWh².

  | $N$ | herd, uniform, common tie-break ($N^2/4$) | herd, coin flips ($N/4$) | herd, sync safe | pairs, async safe ($0.9N$) | herd, perturbation route, mean (max) of 100 | herd and pairs, N7.2 |
  |---|---|---|---|---|---|---|
  | 10 | 25 | 2.4 | 25 | 9 | 0.36 (1) | 0 |
  | 100 | 2500 | 27 | 2500 | 90 | 0.37 (1) | 0 |
  | 1000 | 250000 | 240 | 250000 | 900 | 0.52 (1) | 0 |

  On the herd the perturbation route uses tilts of $10^{-2}$ times the price (Remark after N7.3(d)). It stays below $L$ for every $N$. The control, tilts at the untilted price, matches coin flips: 2.4, 26 and 270.
