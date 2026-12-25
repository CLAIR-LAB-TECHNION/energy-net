# E1. A certified upper bound for evaluating constrained grid controllers (C1)

**One-line summary.** To judge a grid controller that must respect a reliability constraint, compare it with an *upper bound* on what any non-anticipative controller could achieve *at the same reliability level*, rather than with a perfect-foresight oracle. The bound combines a Lagrange multiplier for the constraint with an information relaxation (the clairvoyant problem plus a penalty for using the future).

The result is
- a certified suboptimality gap per policy, estimated path by path with small variance;
- a certified reward-versus-reliability frontier.

**Finding in a storage model.** The bound is nearly tight: a Lagrangian dynamic program is certified within 0.04 per day (0.01%) of the best achievable at its reliability level. Certainty-equivalent MPC is pinned to 1.0–1.9 per day from optimal, and reserve rules to 3.4–6.6.

Code: [bound.py](bound.py), [test_certified_bound.py](test_certified_bound.py). Results: [results/bound_full.md](results/bound_full.md).

---

Notation follows the proposal. The common symbols and their code names are listed in [../README.md](../README.md#notation).

## 1. Why a new baseline

RL papers for grid control usually report a policy's reward next to rule-based control, MPC, or a perfect-foresight "oracle". Three problems:
1. **The oracle mixes two things.** It knows the future, so "gap to oracle" adds the unavoidable cost of not knowing the future to the policy's own suboptimality.
2. **The oracle ignores the constraint.** It either never sheds load (it sees the outages coming) or prices shedding at a fixed value of lost load (VoLL). A policy that is more reliable than another looks worse, with no way to compare at equal reliability.
3. **The comparison is noisy.** Comparing two means over random scenarios gives standard errors as large as the effects.

## 2. Setting and notation

A finite-horizon constrained Markov decision process (CMDP).

| Symbol | Meaning | Units |
|---|---|---|
| $t = 0,\dots,H-1$ | step | – |
| $\omega = (\omega_0,\dots,\omega_{H-1})$ | exogenous scenario: demand errors, outages, weather; sampled from a simulator | – |
| $\mathcal{F}_t$ | information at step $t$: the history $\omega_{0:t}$ | – |
| $a_t$, $s_t$ | action and controllable state (for example stored energy) | – |
| $r_t$ | reward (minus cost) at step $t$ | money |
| $\kappa_t=\kappa(s_t,a_t) \in \mathbb{R}^m$ | constraint costs at step $t$ (for example unserved energy). No sign is needed. | kWh |
| $d \in \mathbb{R}^m$ | limits on the expected totals | kWh |
| $\Pi_{\text{NA}}$ | non-anticipative policies: $a_t$ may depend on $\mathcal{F}_t$ and on independent randomization, not on the future | – |
| $J(\pi) = \mathbb{E}\big[\sum_t r_t\big]$, $\ C(\pi) = \mathbb{E}\big[\sum_t \kappa_t\big]$ | expected reward and expected constraint costs | money; kWh |
| $J^\star(d) = \sup\{J(\pi): \pi\in\Pi_{\text{NA}},\ C(\pi)\le d\}$ | the best achievable reward at reliability level $d$ | money |
| $\mu \in \mathbb{R}^m_{\ge0}$ | Lagrange multiplier: price of one unit of each constraint | money per kWh |
| $z(a,\omega)$ | information penalty. It is *dual feasible* if $\mathbb{E}[z(a^\pi,\omega)] \le 0$ for every $\pi\in\Pi_{\text{NA}}$. | money |
| $\bar J_d(\mu,z)$, $\bar J(d)$ | the upper bound at one pair $(\mu,z)$; its infimum over all pairs (defined below) | money |
| $\chi$ | total unserved energy over the horizon (CVaR constraint only) | kWh |
| $\bar\theta$ | cap on the absolute value of the penalty weights $\theta$ (§4) | money per kWh |

**The bound.**
$$\bar J_d(\mu, z) = \mu^\top d + \mathbb{E}_\omega\Big[\max_{a_0,\dots,a_{H-1}}\ \sum_t \big(r_t - \mu^\top \kappa_t\big) - z(a,\omega)\Big], \qquad \bar J(d) = \inf_{\mu \ge 0,\ z}\ \bar J_d(\mu, z).$$

- The inner maximum is the *clairvoyant* problem: one deterministic optimization per scenario, which sees all of $\omega$.
- For storage and market models it is a linear or quadratic program, for example the planner in [../../energy_net/market/planner.py](../../energy_net/market/planner.py).

## 3. Results

**Theorem C1.1 (weak duality).** For every dual-feasible $z$, every $\mu\ge0$ and every $\pi \in \Pi_{\text{NA}}$ with $C(\pi) \le d$: $\ J(\pi) \le \bar J_d(\mu, z)$. Hence $J^\star(d) \le \bar J(d)$.

*Proof.*
1. Feasibility and $\mu \ge 0$ give $J(\pi) \le J(\pi) + \mu^\top\big(d - C(\pi)\big) = \mu^\top d + \mathbb{E}\big[\sum_t (r_t - \mu^\top \kappa_t)\big]$.
2. Dual feasibility, $\mathbb{E}[z(a^\pi,\omega)] \le 0$, lets us subtract $z$: the right side is at most $\mu^\top d + \mathbb{E}\big[\sum_t (r_t - \mu^\top \kappa_t) - z(a^\pi,\omega)\big]$.
3. In each scenario, the policy's own actions $a^\pi(\omega)$ are one feasible choice for the clairvoyant, so their value is at most the clairvoyant maximum. For a randomized policy, apply this for each fixed draw of its randomization. Take expectations. $\blacksquare$

**Theorem C1.2 (strong duality; composition of known results).** Assume:
- a finite CMDP (finite states, actions and horizon; randomized policies allowed);
- feasibility: some $\pi$ has $C(\pi) \le d$.

Then $J^\star(d) = \bar J(d)$.

*Proof sketch.*
1. A finite CMDP is a linear program over occupation measures (Altman 1999, Ch. 3). Linear-programming duality needs only a feasible primal with a finite optimum; both hold here because rewards are bounded. It gives $J^\star(d) = \min_{\mu\ge0}\max_{\pi}\ \mu^\top d + \mathbb{E}\big[\sum_t (r_t - \mu^\top \kappa_t)\big]$, with the minimum attained. Slater's condition (some $\pi$ with $C(\pi) < d$) is not needed, because the program is linear.
2. For each fixed $\mu$, the inner maximum is an unconstrained MDP. Its information relaxation with the ideal penalty $z^\star = \sum_t \big(V^\mu_{t+1}(s_{t+1}) - \mathbb{E}[V^\mu_{t+1}(s_{t+1}) \mid \mathcal{F}_t, a_t]\big)$ is exact (Brown, Smith & Sun 2010, Thm 2.3). Here $V^\mu$ is the optimal value function of the Lagrangian MDP. $\blacksquare$

**Proposition C1.3 (the frontier).** $\bar J(d)$ is concave and non-decreasing in $d$. It bounds the whole reward-versus-reliability frontier $d \mapsto J^\star(d)$ from above. Every multiplier $\mu^\star$ that attains the infimum at $d$ (with some $z$) is a supergradient there:
$$\bar J(d') \;\le\; \bar J(d) + \mu^{\star\top}(d' - d) \qquad \text{for every } d'.$$
So where $\bar J$ is differentiable, its slope is that multiplier: the marginal value of relaxing reliability by one kWh.

*Proof.* Write $\bar J_d(\mu, z) = \mu^\top d + \phi(\mu, z)$, where $\phi$ does not depend on $d$. So $\bar J(\cdot)$ is an infimum of functions that are affine in $d$ with non-negative slopes $\mu$: concave and non-decreasing. If $(\mu^\star, z^\star)$ attains the infimum at $d$, then for every $d'$, $\bar J(d') \le \mu^{\star\top}d' + \phi(\mu^\star, z^\star) = \bar J(d) + \mu^{\star\top}(d' - d)$. $\blacksquare$

**Proposition C1.4 (certified gap of one policy, estimated path by path).** Fix $\pi \in \Pi_{\text{NA}}$, $\mu \ge 0$ and a dual-feasible $z$ with $\mathbb{E}[z(a^\pi, \omega)] = 0$ (true for the penalties of §4). Define, path by path,
$$\Delta^\pi_\mu(\omega) = \max_a\Big[\sum_t (r_t - \mu^\top \kappa_t) - z(a,\omega)\Big] - \Big[\sum_t \big(r^\pi_t - \mu^\top \kappa^\pi_t\big) - z(a^\pi, \omega)\Big].$$
Then:
- $\Delta^\pi_\mu(\omega) \ge 0$ on every path;
- $J^\star\big(C(\pi)\big) - J(\pi) \le \mathbb{E}\big[\Delta^\pi_\mu\big]$.

*Proof.*
1. Non-negativity is step 3 of Theorem C1.1, path by path.
2. Apply Theorem C1.1 at $d = C(\pi)$. Then $\mu^\top d = \mathbb{E}[\mu^\top \sum_t \kappa^\pi_t]$, and $J(\pi) = \mathbb{E}[\sum_t r^\pi_t]$. Subtract, and use $\mathbb{E}[z(a^\pi,\omega)] = 0$. $\blacksquare$

**Why the path-by-path form matters.** The clairvoyant and the policy face the same scenario, so most of the scenario-to-scenario variation cancels. In the experiment the paired standard errors are 0.005–0.26, against 1.5–1.7 for $J(\pi)$ itself (§6). Note: $\min_\mu \mathbb{E}[\Delta^\pi_\mu]$ certifies the gap at the policy's *own* reliability level, which is the comparison problem 2 of §1 asks for.

**Statistical validity.**
- Estimate $\bar J(d)$ and $\mathbb{E}[\Delta]$ on *test* scenarios that are independent of anything fitted (penalty weights).
- Report an upper confidence limit (UCL): mean plus $z_{1-\alpha/n}$ times the standard error, with a Bonferroni correction over the $n$ multipliers and bounds whose minimum is reported. Here $z_{1-\alpha/n}$ is the standard normal quantile.
- **Approximation.** Each UCL rests on the central limit theorem, so the minimum of the UCLs is a one-sided $1-\alpha$ bound only *asymptotically* (many test paths). An exact finite-sample version would replace the normal quantile by a concentration inequality for bounded rewards (Hoeffding or empirical Bernstein); we have not done this.

**Risk constraints.** Both forms below are expectation constraints after a small change, so Theorem C1.1 applies.
- **Chance constraint**, $\Pr(\text{any load shed during the horizon}) \le \alpha$. Add the flag "load was shed at some step so far" to the state; the constraint is $\mathbb{E}[\text{flag}_H] \le \alpha$.
- **CVaR constraint** on total unserved energy $\chi$ (kWh), $\text{CVaR}_\beta(\chi) \le d$, where $\text{CVaR}_\beta(\chi) = \min_\eta\ \eta + \frac{1}{1-\beta}\mathbb{E}[(\chi - \eta)^+]$ (Rockafellar & Uryasev 2000).
  - For a feasible $\pi$, pick its minimizing $\eta_\pi$. Repeating the proof of C1.1 gives
    $$J(\pi) \le \max_{\eta\in\mathbb{R}}\Big\{\mu(d - \eta) + \mathbb{E}_\omega\Big[\max_a \sum_t r_t - \tfrac{\mu}{1-\beta}(\chi - \eta)^+ - z\Big]\Big\}.$$
  - The maximum over $\eta$ must sit *outside* the expectation, because $\eta_\pi$ is one number per policy, not per scenario. It is a one-dimensional search.

## 4. Penalties that keep the clairvoyant problem a linear program

**Lemma C1.5 (martingale-difference penalties).** Let $\xi_u$ be a surprise revealed at step $u$, with $\mathbb{E}[\xi_u \mid \mathcal{F}_{u-1}] = 0$. Examples:
- an outage-start surprise, $o_u - \Pr(o_u = 1 \mid o_{u-1})$;
- an innovation of an AR(1) demand error, $\varepsilon_u - \rho\varepsilon_{u-1}$.

Let $s_t$ be any bounded quantity the policy fixes by step $t$ (stored energy after step $t$), and let each $\xi_u$ be integrable. Then for every lag $j \ge 1$ and every fixed weight $\theta_{t,j}$, the penalty $z = \sum_t \sum_j \theta_{t,j}\, \xi_{t+j}\, s_t$ satisfies $\mathbb{E}[z(a^\pi,\omega)] = 0$ for every $\pi \in \Pi_{\text{NA}}$, randomized or not. The clairvoyant problem stays a linear program.

*Proof.*
1. **Deterministic policies.** $s_t$ is $\mathcal{F}_t$-measurable, and $\mathbb{E}[\xi_{t+j} \mid \mathcal{F}_t] = \mathbb{E}\big[\mathbb{E}[\xi_{t+j}\mid\mathcal{F}_{t+j-1}] \mid \mathcal{F}_t\big] = 0$. Hence $\mathbb{E}[\xi_{t+j} s_t] = \mathbb{E}\big[s_t\, \mathbb{E}[\xi_{t+j} \mid \mathcal{F}_{t}]\big] = 0$. Boundedness of $s_t$ makes every product integrable.
2. **Randomized policies.** Let $\upsilon$ be the policy's randomization, drawn independently of $\omega$. Then $s_t$ is a function of $(\omega_{0:t}, \upsilon)$. Independence gives $\mathbb{E}[\xi_{t+j} \mid \mathcal{F}_t, \upsilon] = \mathbb{E}[\xi_{t+j} \mid \mathcal{F}_t] = 0$, and step 1 applies with $\mathcal{F}_t$ enlarged by $\upsilon$.
3. The penalty is linear in $s$. $\blacksquare$

The ideal penalty of C1.2 is not of this form, because the true value function is concave in $s$, not linear. Lags $j > 1$ give the linear family some of the multi-step foresight the clairvoyant exploits (charging hours before an outage).

**Proposition C1.6 (the best linear penalty is one linear program).** Fix features $F_{t,k}$ of the form in Lemma C1.5, multiplying $s_t$, and training scenarios $\omega^1,\dots,\omega^M$. Then
$$\min_{\lvert\theta\rvert \le \bar\theta}\ \frac1M\sum_{m}\ \max_{a^m}\Big[R(a^m,\omega^m) - \sum_{t,k}\theta_{t,k} F_{t,k}(\omega^m)\, s^m_t\Big]$$
equals the joint clairvoyant linear program
$$\max_{a^1,\dots,a^M}\ \frac1M\sum_m R(a^m,\omega^m) - \bar\theta\sum_{t,k}\Big\lvert \frac1M\sum_m F_{t,k}(\omega^m)\, s^m_t\Big\rvert .$$
Here:
- $R$ is the clairvoyant Lagrangian reward;
- $\bar\theta$ (money per kWh) caps the weights (code: `cap`);
- the optimal $\theta$ equals minus the dual variables of the rows $\frac1M\sum_m F_{t,k} s^m_t = e^+_{t,k} - e^-_{t,k}$.

Read this way, the best penalty forces the clairvoyant's holdings to be (nearly) *uncorrelated in sample with future surprises*: a relaxed non-anticipativity constraint.

*Proof.*
1. **Minimax.** The objective is linear in $\theta$ and concave in the actions (a linear program's value). Both sets are compact and convex: the box $\lvert\theta\rvert \le \bar\theta$, and the actions, because stored energy and power are bounded. Sion's minimax theorem therefore gives $\min_\theta\max_a = \max_a\min_\theta$. The weight cap $\bar\theta$ is what provides compactness on the $\theta$ side.
2. **Inner minimum.** For fixed actions, minimizing over the box gives $-\bar\theta\lvert\cdot\rvert$ for each feature.
3. **Weights.** Linear-programming duality identifies $\theta$ with the duals. $\blacksquare$

Weights fitted on training paths are then *fixed* and evaluated on independent test paths, where Lemma C1.5 makes them valid. The in-sample value is optimistic and is not a bound. In the code, `fit_penalty` builds this program and `inner_values` evaluates a fixed penalty. The code's `kappa` (from `kappa_of`) is the per-step penalty coefficient $\sum_k\theta_{t,k}F_{t,k}$ of $s_t$, not the constraint cost $\kappa_t$ of this note. The test `test_certified_bound.py` checks that the in-sample value equals the re-solved penalized value (strong duality).

## 5. The storage experiment

**Model** ([bound.py](bound.py), `Params`). One step is half an hour, $H = 48$.

| Symbol | Meaning | Value |
|---|---|---|
| $\ell_t = \bar\ell_t + \varepsilon_t$ | demand (load): an evening-peaked profile $\bar\ell_t$ (52–86 kWh per step) plus an AR(1) error (code: `demand`, `mean_demand`) | kWh per step |
| $\rho$, $\sigma$ | AR(1) coefficient and innovation standard deviation | 0.9; 2.5 kWh |
| $o_t \in \{0,1\}$ | expensive unit forced out ($o_t = 1$), a Markov chain | failure 0.03, repair 0.10 per step |
| cheap unit | capacity and cost | 70 kWh per step at 0.10 per kWh |
| expensive unit | capacity and cost, when available | 25 kWh per step at 0.60 per kWh |
| battery | energy, power, charge and discharge efficiency $\eta$, wear | 40 kWh; 10 kWh per step; 0.95; 0.005 per kWh |
| $\underline s$ | reserve of the rule policy: stored energy it keeps (its knob) | kWh |
| $r_t$ | minus (generation cost + wear) after merit-order dispatch, plus 0.10 per kWh stored at the end | money |
| $\kappa_t$ | constraint cost: unserved energy (load shed, $\text{shed}_t$) | kWh |

The evening peak exceeds the cheap unit's capacity, so an outage then forces shedding unless the battery has kept energy. Arbitrage (discharge whenever the expensive unit runs) competes with reserve (keep energy in case it fails).

**Policies** (all non-anticipative, simulated on the true continuous model). Every policy keeps the stored energy within $[0, 40]$ kWh by construction. The simulator asserts this at every step: it removes only linear-program round-off (below $10^{-6}$ kWh) and stops with an error on any larger violation. So no policy is silently repaired.
- **rule**: discharge in a shortage. Otherwise discharge above a reserve $\underline s$ (stored energy to keep, kWh) whenever the expensive unit is marginal, and charge when cheap capacity is spare. Knob: $\underline s$.
- **plan**: the day-ahead certainty-equivalent linear program (expected demand, expected availability), executed open loop. Knob: the shed weight.
- **mpc**: the same program re-solved every step from the current state. Knob: the shed weight.
- **dp**: backward induction for $\max\mathbb{E}\big[\sum_t r_t - \mu\,\text{shed}_t\big]$ on a discretized model. Stored energy uses a 0.5 kWh grid, the outage state is exact, and the demand error uses a 21-point Tauchen grid. The policy acts on the true continuous model, interpolating the value table in $\varepsilon$, so its value is *achievable*. Knob: $\mu$.

**Bounds.**
- **Oracle**: $z = 0$, multipliers $\mu \in \{0.1, 0.3, 0.6, 1, 1.5, 2, 3, 5, 8\}$ (money per kWh).
- **Penalized**: lags 1–12 (up to 6 hours), the three surprise types (outage start, repair, demand innovation), weights shared within 6-hour blocks, fitted on 200 training paths by Proposition C1.6.
- 400 independent test paths.

## 6. Results

Full tables: [results/bound_full.md](results/bound_full.md) (400 test paths, 184 s).

**Validity.**
- $J(\pi) \le \bar J(\text{EUE})$ for all 13 policies.
- Every path-wise gap $\Delta^\pi_\mu(\omega)$ is $\ge -5\times10^{-13}$, i.e. zero up to solver precision. This is the content of Proposition C1.4.

**Certified gap per policy** at its own EUE. Mean (UCL) of $\min_\mu \mathbb{E}[\Delta^\pi_\mu]$, oracle bound; money per day.

| policy | $J$ $\pm$ s.e. | EUE (kWh per day) | certified gap | paired s.e. of the gap |
|---|---|---|---|---|
| dp, $\mu = 0.6$ | $-314.58 \pm 1.64$ | 15.14 | 0.04 (0.06) | 0.005 |
| dp, $\mu = 1$ | $-315.64 \pm 1.65$ | 13.48 | 0.10 (0.16) | 0.02 |
| dp, $\mu = 3$ | $-316.31 \pm 1.66$ | 13.09 | 0.54 (0.71) | 0.06 |
| dp, $\mu = 8$ | $-317.36 \pm 1.66$ | 12.89 | 1.47 (1.74) | 0.10 |
| rule, reserve 0 | $-314.89 \pm 1.64$ | 15.12 | 0.34 (0.36) | 0.005 |
| rule, reserve 10 kWh | $-318.33 \pm 1.69$ | 14.43 | 3.37 (3.67) | 0.11 |
| rule, reserve 20 kWh | $-321.96 \pm 1.74$ | 13.77 | 6.60 (7.19) | 0.21 |
| mpc (any shed weight 0.6–10) | $-315.4$ to $-315.6$ | 15.9–16.2 | 1.5 (1.9) | 0.13 |
| plan (open loop) | $-319.1 \pm 1.7$ | 18.1 | 6.3 (7.0) | 0.26 |

**What the certificate says.**
1. **The bound is nearly tight here.** At multipliers near the best one ($\mu \in [0.6, 1]$), an achievable policy (dp) is within 0.04–0.10 of $\bar J(d)$. So $J^\star$ is known to that precision at these reliability levels, and the price of foresight there is below 0.1 per day.
   - At stricter reliability ($\mu = 3, 8$; EUE about 13) the width grows to 0.5–1.5.
   - From these data we cannot tell whether that is foresight value (a looser bound) or suboptimality of the discretized DP.
2. **Suboptimality is pinned from both sides.**
   - The reserve-free rule and dp ($\mu = 0.6$) have essentially the same EUE (15.12 vs 15.14). dp earns 0.31 more, and the rule's certified gap is 0.34. So the rule is 0.31–0.36 from optimal.
   - dp ($\mu = 0.6$) dominates MPC: more reward ($-314.58$ vs $-315.6$) and less EUE (15.14 vs 15.9). So MPC is between 1.0 and 1.9 from optimal at its EUE.
   - MPC's shed weight hardly matters: the certainty-equivalent program sees expected availability, not outage risk.
3. **Reserve rules buy reliability expensively.** Holding 20 kWh in reserve gives EUE 13.77 at a certified excess cost of 6.6 per day. dp ($\mu = 1$) reaches a *lower* EUE (13.48) with 6.3 more reward.
4. **The paired form is what makes these statements possible.**
   - Rewards have standard errors of 1.5–1.7, so comparing means could not separate MPC from dp (a difference of 1.05).
   - The paired gaps have standard errors of 0.005–0.26.
   - The unpaired UCL of $\bar J(d)$ itself sits about 4.8 above its estimate ([results/bound_full.md](results/bound_full.md), §2), so it is useful only as an absolute bound.

**The information penalty did not help (negative result).**
- With lags 1–12 and weights shared over 6-hour blocks, the fitted penalty made the test bound 0.03–0.54 *looser* than the oracle at every multiplier. Its in-sample gains were at most 0.3.
- Exploratory runs, not part of the script:
  - one-step surprise penalties improved even the in-sample value by at most 0.25;
  - with lags 1–12 and 2-hour blocks, in-sample gains of 8–10 became test losses of about 9 (overfitting).
- Point 1 explains this: near the best multiplier the oracle is already within 0.1 of an achievable policy, so no penalty can gain more than that.
- Penalties should matter where foresight is valuable: strict reliability here, and multi-day or market-scale problems (open problem 1).

## 7. Literature and novelty

| Work | What it has | What it lacks for C1 |
|---|---|---|
| Rogers 2002; Haugh & Kogan 2004; Brown, Smith & Sun 2010; Brown & Smith 2022 (review) | Information-relaxation duality for unconstrained stochastic control | Expectation, chance or CVaR constraints |
| Altman 1999 | Lagrangian duality for constrained MDPs | Bounds computable by simulation |
| Ye, Zhu & Zhou 2014 (Cor. 2); Brown & Smith review, §7; Balseiro & Brown 2019 (App. D) | Lagrangian + information relaxation, but only for *path-wise* (almost-sure) constraints | Expected, chance and CVaR constraints; the frontier |
| Lai, Margot & Secomandi 2010 | Information-relaxation bounds to benchmark storage heuristics (natural gas) | Constraints; grid reliability |
| Grid RL benchmarks (oracle / MPC baselines) | Perfect-foresight or MPC comparisons | A certified gap at equal reliability |

**Verdict.**
- **New** (not found in the search):
  - the expectation-, chance- and CVaR-constrained versions (Theorem C1.1 with the CVaR form);
  - the certified reliability frontier (C1.3);
  - the path-by-path certified gap at the policy's own reliability level (C1.4);
  - the proposal to make these the evaluation standard for constrained grid RL.
- **Known** (composition):
  - Theorem C1.2;
  - Proposition C1.6's minimax reading, which is in the spirit of "relaxed non-anticipativity" in the information-relaxation literature.

**Second audit (2026-12-16).** This was a web search with 3-vote checks of each claim, run on Sonnet. Most sources were read in full; exceptions are noted. Verdict: **partially new, medium confidence.** These papers must be cited:

| Work | What it already has | What it lacks for C1 |
|---|---|---|
| Lohndorf & Wozabal, *Oper. Res.* 71(1), 2023, [doi 10.1287/opre.2021.2247](https://doi.org/10.1287/opre.2021.2247) | Information-relaxation upper bounds with *optimized* penalties, used to benchmark a grid-storage bidding policy (battery gap 0.0%, pumped hydro 7.2%) | A risk-neutral owner. No reliability constraint, no multiplier on one, no frontier, no RL. Their multipliers (Prop. 4) encode non-anticipativity, not reliability. |
| Watson, Wets & Woodruff, *INFORMS J. Comput.* 22, 2010; Ahmed, Luedtke, Song & Xie, *Math. Program.* 162, 2017 | A multiplier on a chance constraint plus relaxed non-anticipativity gives a valid bound. Ahmed et al. Prop. 2 links the chance-constraint dual to CVaR. | Static: one first-stage decision, finitely many scenarios. No adapted policies, value-function penalties, frontier or policy gap. |
| Brown & Haugh, *Oper. Res.* 65(5), 2017 | The path-by-path gap (policy cost minus penalized clairvoyant value) is almost surely nonnegative. They also give information relaxation plus a Lagrangian for weakly coupled DPs. | Multipliers only on hard per-period coupling constraints. No gap at the policy's own reliability level. |
| El Shar & Jiang, LBQL, ICML 2020 | Information-relaxation bounds inside Q-learning | Unconstrained MDPs only |
| Chow, Ghavamzadeh, Janson & Pavone, *JMLR* 18(167), 2018 | The same Lagrangian layer for CVaR- and chance-constrained RL | Local optimality only; no computable bound on the optimal constrained value |

- **Correction to the verdict above.** Lohndorf–Wozabal already use information relaxation to benchmark grid storage, so that part is known. The path-by-path gap *mechanism* is Brown–Haugh's.
- **Referee risk.** A single state-independent multiplier on a constraint is the dual of enforcing that constraint in discounted expectation. A referee could therefore call the *expectation* case of C1.1 a corollary of Ye–Zhu–Zhou and Brown–Haugh.
- **Still not found:**
  - the bound for every non-anticipative policy under *chance or CVaR* constraints in sequential problems;
  - the certified frontier (C1.3);
  - the gap at the policy's own reliability level (C1.4);
  - their use to benchmark RL storage controllers.
- **Suggested framing:** a dynamic, policy-level generalization of Watson–Wets–Woodruff and Ahmed et al., made computable with Brown–Smith–Sun and Brown–Haugh penalties.

## 8. Open problems

1. **Penalties from planner duals** for market-scale problems, where a dynamic-programming baseline is impossible and the oracle may be loose.
2. **A bound on $\bar J(d) - J^\star(d)$** in terms of forecast-error variance (conjecture).
3. **Run the CVaR and chance-constrained versions** and certify MPAC policies at several risk levels against $\bar J(d)$.
4. **Apply to the ISO's multi-day pricing MDP.** The clairvoyant there is the planner with known capacities.

## Reproduce

```
python -m research.e1_certified_bound.bound --quick   # under a minute
python -m research.e1_certified_bound.bound           # about 3 minutes
python -m pytest research/e1_certified_bound -q
sbatch research/e1_certified_bound/slurm/bound.sbatch  # 5 seeds x 5 model variants
```

`--seed S` draws new training and test paths (seed 0 reproduces the tables above). `--variant` selects one of the model changes in `VARIANTS` of [bound.py](bound.py): a smaller or larger battery, more frequent outages, or noisier demand.

## References

- Altman (1999). *Constrained Markov Decision Processes*. Chapman & Hall/CRC.
- Balseiro & Brown (2019). Approximations to stochastic dynamic programs via information relaxation duality. *Operations Research*.
- Brown, Smith & Sun (2010). Information relaxations and duality in stochastic dynamic programs. *Operations Research*.
- Brown & Smith (2022). Information relaxations and duality in stochastic dynamic programs: a review and tutorial. *Foundations and Trends in Optimization*.
- Haugh & Kogan (2004). Pricing American options: a duality approach. *Operations Research*.
- Lai, Margot & Secomandi (2010). An approximate dynamic programming approach to benchmark practice-based heuristics for natural gas storage valuation. *Operations Research*.
- Rockafellar & Uryasev (2000). Optimization of conditional value-at-risk. *Journal of Risk*.
- Rogers (2002). Monte Carlo valuation of American options. *Mathematical Finance*.
- Tauchen (1986). Finite state Markov-chain approximations to univariate and vector autoregressions. *Economics Letters*.
- Ye, Zhu & Zhou (2014). Weakly coupled dynamic program: information and Lagrangian relaxations. arXiv.
