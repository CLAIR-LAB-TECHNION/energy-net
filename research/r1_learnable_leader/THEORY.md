# R1: personal-reference tariffs make the leader's value robust to near-optimal followers

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## Setting

- **Leader.** The ISO posts a tariff $a$ from a set $\mathcal A$ and pays $G(q)$ (cu per day), where:
  - $q = b + \sum_{i=1}^N X_i$ is the aggregate load (kWh per interval);
  - $b \in \mathbb R^T$ is the inflexible load (base load plus all net loads, kWh per interval);
  - $X_i \in \mathbb R^T$ is prosumer $i$'s flexible schedule (kWh per interval).

  The leader's payoff is $-G(q)$.
- **Followers.** Prosumer $i$ minimizes $F_i^a(x) = \mathrm{bill}_i^a(x) + h_i(x)$ (cu), where $x \in \mathbb R^T$ is a flexible schedule (kWh per interval) and $h_i$ is its device cost: proper, closed and convex.
- **Personal-reference tariff (PRT).** $\mathrm{bill}_i^a(x) = \lambda^\top x + \frac c2 \lVert x - R_i\rVert^2 + w_i$. Here:
  - $\lambda$ is the price (cu per kWh);
  - $c > 0$ is the curvature (cu per kWh$^2$);
  - $R_i$ is the reference schedule, a row vector (kWh per interval);
  - $w_i$ is the fixed charge (cu).

  The round tariffs (proposal eq:round) and the billed tariffs (eq:billed) are of this form, with the history frozen as part of $a$.
- **$\varepsilon$-optimal responses.** For $\varepsilon \ge 0$ (cu), the set is $\mathcal E_i^a(\varepsilon) = \{x : F_i^a(x) \le \min F_i^a + \varepsilon\}$.
- **Pessimistic value** (Bai et al. 2021):
  $$\Psi_\varepsilon(a) = \inf\{-G(q) : X_i \in \mathcal E_i^a(\varepsilon)\ \forall i\},$$
  $$\mathrm{gap}_\varepsilon = \sup_a \Psi_0(a) - \sup_a \Psi_\varepsilon(a) \ \ge 0.$$

## Lemma 1 (standard strong-convexity fact)

**Statement.** If $h_i$ is proper, closed and convex and $c > 0$, then $F_i^a$ has a unique minimizer $\hat X_i$, and every $x \in \mathcal E_i^a(\varepsilon)$ satisfies
$$\lVert x - \hat X_i\rVert \le \sqrt{2\varepsilon / c}.$$

**Proof.** $F_i^a$ is $c$-strongly convex, proper and closed, so it has a unique minimizer, and $F_i^a(x) - F_i^a(\hat X_i) \ge \frac c2 \lVert x - \hat X_i\rVert^2$ (proposal Proposition 8(b)). ∎

## Proposition 1 (the $\varepsilon$-gap vanishes)

**Assumptions** (all of them):
- (i) Every $a \in \mathcal A$ is a PRT with curvature $c \ge c_{\min} > 0$.
- (ii) Every $h_i$ is proper, closed and convex.
- (iii) $\varepsilon$-optimality is measured on the prosumer's own objective, in cu. Fixed charges do not matter.
- (iv) Each bill depends only on the prosumer's own schedule, so for a fixed $a$ the followers do not interact.
- (v) $G$ is $L$-Lipschitz on the set of reachable aggregates: $|G(q) - G(q')| \le L\lVert q - q'\rVert_2$. For example, $L = \sup\lVert g\rVert_2 \le \sqrt T\,\mathrm{VoLL}$ (with $g\in\partial G$ the marginal generation cost, cu/kWh) when every marginal cost lies in $[0, \mathrm{VoLL}]$, so that every subgradient entry lies in $[0, \mathrm{VoLL}]$.

**Statement.** For every $a \in \mathcal A$,
$$0 \le \Psi_0(a) - \Psi_\varepsilon(a) \le L N \sqrt{2\varepsilon / c_{\min}},$$
hence $\mathrm{gap}_\varepsilon \le L N \sqrt{2\varepsilon / c_{\min}} \to 0$ as $\varepsilon \to 0$. With prosumer-specific $\varepsilon_i$, replace $N\sqrt{2\varepsilon/c_{\min}}$ by $\sum_i \sqrt{2\varepsilon_i/c_{\min}}$.

**Proof.**
1. By (iv) and Lemma 1, the best response is unique, so $\Psi_0(a) = -G(\hat q)$.
2. The exact profile is $\varepsilon$-feasible, so $\Psi_\varepsilon(a) \le \Psi_0(a)$.
3. For any $\varepsilon$-feasible profile, $\lVert q - \hat q\rVert \le \sum_i \lVert X_i - \hat X_i\rVert \le N\sqrt{2\varepsilon/c_{\min}}$, and by (v), $-G(q) \ge -G(\hat q) - L N \sqrt{2\varepsilon/c_{\min}}$. Take the infimum.
4. For the gap, let $a_0$ be a $\delta$-maximizer of $\Psi_0$. Then $\sup\Psi_0 - \sup\Psi_\varepsilon \le \Psi_0(a_0) + \delta - \Psi_\varepsilon(a_0) \le L N\sqrt{2\varepsilon/c_{\min}} + \delta$ for every $\delta > 0$. ∎

**What it says and what it does not.**
- Bai et al. (2021, Theorem 3) prove that for finite games with bandit feedback, $\mathrm{gap}_\varepsilon + \varepsilon$ is the best error any algorithm can guarantee. Proposition 1 bounds that gap for PRT families.
- It is a statement about the gap, not a sample-complexity bound. Learning still needs regularity of $\Psi_0$ over $\mathcal A$, which is the thesis goal: a regret bound for (curvature, price) as a Lipschitz bandit.

## Contrast: uniform linear prices (not Bai's gap)

**Example.** Take $T = 2$, two identical batteries with $X_i = (z_i, 1 - z_i)$ and $z_i \in [0, 1]$, no device cost, equal inflexible load $s$ (kWh per interval), and $G(q) = \lVert q\rVert^2$.
- The first best is $z_1 + z_2 = 1$, with $G^\star = 2(s + 1)^2$.
- Any untied linear price sends both batteries to the same vertex, so $G = G^\star + 2$.
- A tied price makes every schedule a best response, and the pessimistic one is the herd.

Hence $\sup_\lambda \Psi_0(\lambda) = -G^\star - 2$, already at $\varepsilon = 0$. This is the constant suboptimality of the uniform-price family relative to the first best (proposal Proposition 1(b)). It is **not** a nonvanishing $\mathrm{gap}_\varepsilon$: here $\Psi_\varepsilon = \Psi_0$ for every price.

Under the PRT with $\lambda = g(q^\star)$ ($q^\star$ is the first-best aggregate load), $R_i = (\tfrac12, \tfrac12)$ and $c = 1$:
- the response is unique and equal to the first best;
- the worst $\varepsilon$-optimal profile is $z_1 = z_2 = \tfrac12 + \sqrt{\varepsilon/c}$, which costs exactly $8\varepsilon/c$ more.

`test_gap.py` checks both numbers.

## Relation to prior work (from the novelty sweep, December 2026)

- **Bai, Jin, Wang, Xiong (2021).** Defines $\Psi_\varepsilon$ and $\mathrm{gap}_\varepsilon$, and proves the lower bound.
- **Gan, Han, Wu, Xu, "Robust Stackelberg Equilibria" (EC 2023).** The leader's value under $\delta$-suboptimal followers is $O(\delta)$-close to the strong Stackelberg value when an "inducibility gap" exists, and can fail otherwise. This is the closest prior result. *Not cited in the proposal (its references are cut-only); flagged for the author.*
- **Strong convexity of the lower level.** It is a standard assumption that makes bilevel learning well posed (Ghadimi and Wang 2018; Li and Han 2023). Tikhonov or proximal regularization of followers is classical for equilibrium selection (Morgan and Patrone 2006).
- **Not found:** a designer who *creates* the strong convexity with a bill-neutral personal quadratic charge in a game whose followers are naturally tied (an LP), while keeping individual rationality. Present Lemma 1 as a lemma, and claim only this combination.

## Numerical checks (`gap.py`, `test_gap.py`)

- **Two kinds of computed points.**
  - *Exact best responses:* computed by bisection on the energy multiplier.
  - *Extreme $\varepsilon$-optimal points* in common directions: computed by exact second-order cone programs (Clarabel). Each point is then repaired so that it meets the $\varepsilon$-constraint and the daily energy exactly.
- **What the checks establish.** Maximizing the convex $G$ over the $\varepsilon$-sets is not a convex program. The computed losses are therefore lower estimates of the true worst case, and the checks are falsification tests, not proofs.
