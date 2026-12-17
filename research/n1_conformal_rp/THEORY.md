# N1. Conformal revealed-preference sets for approximately optimal prosumers

**Question.** The revealed-preference (RP) sets of the proposal (Theorem 6; `e3_rp_certificate`, C3.1) contain the response to a new tariff *if* every logged day was an exact optimum of one convex cost. Real prosumers break this: learned or MPC controllers, forecast errors, and day-to-day changes in devices. Two failure modes follow:
- the exact set may be empty, or may miss the truth;
- the sound version needs a known bound on the suboptimality.

Black-box conformal prediction gives coverage without a model, but only for new days that look like the logged ones.

**Idea.** Use the *Afriat slack*, the least additive slack that makes the data rationalizable by a convex cost, as a conformal nonconformity score. This keeps the structure (a convex set computed by one cone program) and replaces the unknown suboptimality bound by a calibrated quantile.

## Setting and symbols

One prosumer, general devices (`../n0_prosumer_model`). A day has $T$ intervals; cu = currency unit.

| Symbol | Meaning | Units |
|---|---|---|
| $d$ | a day | – |
| $n_d\in\mathbb R^T$ | the day's scheduled net position (no flexibility used; assumed observed, as in C3) | kWh per interval |
| $q_d$, $b_d=q_d-n_d$ | observed net position; its flexible part | kWh per interval |
| $\lambda_d$, $c_d$, $r_d$ | posted price, curvature, reference: $\text{bill}_d(q)=\lambda_d^\top q+\frac{c_d}2\lVert q-r_d\rVert^2$ | cu/kWh, cu/kWh², kWh |
| $\pi_d=\lambda_d+c_d(q_d-r_d)$ | effective marginal price at the observed usage | cu/kWh |
| $h$ | the prosumer's cost of the flexible part, $f_d(q)=h(q-n_d)$; convex (`n0` Lemma 0) | cu |
| $P$ | a finite set of pairs $(b,\pi)$ | – |
| $s(P)$ | **Afriat slack**: the least $\varepsilon\ge0$ with $\varphi_l\ge\varphi_k-\pi_k^\top(b_l-b_k)-\varepsilon$ for all pairs $k\ne l$ in $P$, for some numbers $\varphi$ | cu |
| $(\lambda',c',r')$, $c'>0$; $\pi'(b)=a+c'b$ with $a=\lambda'+c'(n'-r')$ | the new tariff and its marginal price as a function of $b$ | – |
| $D_1$, $D_2$ | structure days and calibration days (a split of the logged days) | – |
| $\alpha\in(0,1)$ | miscoverage level | – |

**Construction (split conformal).**
- Calibration scores: $R_j=s(D_1\cup\{(b_j,\pi_j)\})$ for $j\in D_2$.
- Threshold: $\hat r$ is the $\lceil(1-\alpha)(\lvert D_2\rvert+1)\rceil$-th smallest $R_j$ ($+\infty$ if that index exceeds $\lvert D_2\rvert$).
- Set:
$$\mathcal C_\alpha=\big\{b:\ s\big(D_1\cup\{(b,\pi'(b))\}\big)\le\hat r\big\}.$$

## Theorem N1.1 (coverage, convexity, joint certificate)

- **(a) Coverage.** If the calibration days and the new day are exchangeable (as random triples of conditions, tariff and response), then
$$\Pr\big(b_{\text{new}}\in\mathcal C_\alpha\big)\ge1-\alpha.$$
  The probability is over the calibration and new days, conditional on $D_1$. *Uses exchangeability only*: no optimality, no convexity, no model of the controller.
- **(b) Convex and one cone program.** $\mathcal C_\alpha$ is convex. Its range in any interval, and hence a worst-case peak, is a second-order cone program. Membership of a given $b$ is a linear program. *Uses $c'>0$.*
- **(c) Joint certificate for many prosumers.**
  - Fix scales $\sigma_i>0$ computed from $D_1$ only.
  - Let the day-$j$ score be $\max_iR_{ij}/\sigma_i$, with $\hat r$ its conformal quantile, and set $\mathcal C_{i,\alpha}$ with threshold $\sigma_i\hat r$.
  - Then $\Pr(\text{every } b_{i,\text{new}}\in\mathcal C_{i,\alpha})\ge1-\alpha$.
  - Consequently, with $B$ the base load,
$$\Pr\Big(Q_t\le B_t+\sum_i n'_{i,t}+\sum_i\max_{b\in\mathcal C_{i,\alpha}}b_t\ \text{for all } t\Big)\ge1-\alpha.$$
  This is a **chance-constrained reliability certificate**: the same statement holds for any monotone function of the per-interval peaks, such as the unserved energy of a fixed dispatch.

*Proof.*
- (a) The score of the new day, $R_{\text{new}}=s(D_1\cup\{(b_{\text{new}},\pi'(b_{\text{new}}))\})$, is computed by the same rule as the calibration scores, so the $\lvert D_2\rvert+1$ scores are exchangeable given $D_1$. The standard split-conformal argument (Vovk et al. 2005; Lei et al. 2018) gives $\Pr(R_{\text{new}}\le\hat r)\ge1-\alpha$. And $R_{\text{new}}\le\hat r$ is exactly $b_{\text{new}}\in\mathcal C_\alpha$.
- (b) $s(D_1\cup\{(b,\pi'(b))\})\le\hat r$ iff some $(\varphi,\varphi_{\text{new}})$ satisfy:
  - the logged-pair rows, which involve $\varphi$ only;
  - the rows "$k$ supports new": $\varphi_{\text{new}}\ge\varphi_k-\pi_k^\top(b-b_k)-\hat r$, linear in $(b,\varphi)$;
  - the rows "new supports $l$": $\varphi_l\ge\varphi_{\text{new}}-(a+c'b)^\top(b_l-b)-\hat r$. Their right side has quadratic part $c'\lVert b\rVert^2$, so each row is a convex constraint.

  So the feasible set in $(b,\varphi,\varphi_{\text{new}})$ is convex, and $\mathcal C_\alpha$ is its projection. With one epigraph variable $w\ge\lVert b\rVert^2$, each range is a single SOCP; with $b$ fixed, everything is linear.
- (c) Apply (a) to the scalar score $\max_iR_{ij}/\sigma_i$, which is exchangeable because $\sigma_i$ depends on $D_1$ only. The event $\max_iR_{i,\text{new}}/\sigma_i\le\hat r$ is the joint event. On it, each $Q_t$ is at most the stated sum. $\blacksquare$

## Lemma N1.2 (what an approximately optimal day does to the Afriat rows)

**Setting.** On day $k$ the prosumer's response $b_k$ is $\epsilon_k$-optimal for $\text{bill}_k+h$, a $c_k$-strongly convex function of $b$. Write $\pi_k=\pi_k(b_k)$ for its effective marginal price.

**Claim.** For every $y$,
$$h(y)\ \ge\ h(b_k)-\pi_k^\top(y-b_k)-\epsilon_k-\sqrt{2\epsilon_kc_k}\,\lVert y-b_k\rVert.$$

*Proof.*
1. Let $b^\star$ be the exact optimum. Strong convexity gives $\lVert b_k-b^\star\rVert\le\sqrt{2\epsilon_k/c_k}$, and optimality gives $-\pi_k(b^\star)\in\partial h(b^\star)$.
2. Combine $h(y)\ge h(b^\star)-\pi_k(b^\star)^\top(y-b^\star)$ with $h(b^\star)\ge h(b_k)+\text{bill}_k(b_k)-\text{bill}_k(b^\star)-\epsilon_k$.
3. Expand the bill difference exactly: $\pi_k(b^\star)^\top(b_k-b^\star)+\frac{c_k}2\lVert b_k-b^\star\rVert^2$.
4. Substitute $\pi_k(b^\star)=\pi_k-c_k(b_k-b^\star)$.
5. Drop $\frac{c_k}2\lVert\cdot\rVert^2\ge0$ and apply Cauchy–Schwarz.

With a linear bill ($c_k=0$) the claim is exactly "$-\pi_k$ is an $\epsilon_k$-subgradient". $\blacksquare$

**Corollary N1.3 (a sound set without calibration).** Suppose every day, including the new one, is $\epsilon$-optimal, all curvatures are at most $\bar c$, and all flexible parts lie in a ball of radius $\rho$ (meter limits). Then the exact Afriat set with uniform slack $\epsilon+2\rho\sqrt{2\epsilon\bar c}$ contains the true new response, for *any* new tariff. *Proof:* Lemma N1.2 with $\varphi_d=h(b_d)$ for every row. This is the deterministic alternative: valid under shift, but it needs $\epsilon$ and $\rho$ and is conservative.

**What this means for tariff shifts (honest reading).**
- The slack a *new* day needs grows like $\sqrt{\epsilon\,c'}$ times the distance between its response and the logged ones.
- So a calibrated $\hat r$ transfers to new tariffs whose curvature and response stay in the logged range. For much larger $c'$, or responses far from the logged ones, coverage can fall below $1-\alpha$.
- The conjecture "structure buys coverage under any shift" (plan, N1.1(d)) is therefore **false as stated**. The experiment measures how far coverage transfers, in comparison with black-box conformal prediction.
- The exact structural case, where all days are exactly optimal for one $h$, has $\hat r=0$ and is the sharp set of C3.1, valid under any shift.

## Novelty status (full-text checks, 2026-12-15)

- **Lin, Delage, Chan, "Conformal inverse optimization"** (NeurIPS 2024, arXiv 2402.01489; Operations Research 2025). The score is the largest cosine between a point estimate and any cost *parameter* that makes the observed decision exactly optimal. The result is a conformal *parameter* set feeding a robust forward problem.
  - There is no Afriat slack across days and no set of responses to a new tariff.
  - Each decision must be exactly optimal for some parameter.
  - **Closest; must cite.**
- **Fannjiang et al. (PNAS 2022)**: conformal under feedback covariate shift, no structural score. **Liu, de Paula, Tamer (arXiv 2501.10117)**: conformal sets for interval-valued outcomes. **Mohajerin Esfahani et al. (Math. Prog. 2018)**: distributionally robust inverse optimization, point predictions with risk guarantees. **Varian (1982)**: deterministic RP bounds without coverage. **CREDO (arXiv 2505.13243)**: conformal risk of decisions. None builds a conformal set from a revealed-preference score.
- **Not found:** an Afriat/GARP/cyclic-monotonicity slack used as a conformal score, a convex conformal set of counterfactual responses, or a joint chance-constrained peak certificate from it. Phrase the claim as "to our knowledge".

**Second audit (2026-12-16).** Search and votes ran on a cheaper model (Sonnet), with claims checked by 2–3 adversarial votes. Some papers were read only in part, as noted.

| Part of N1 | Verdict | Closest work and the difference |
|---|---|---|
| Convex RP set of responses at a new price | **Known in the exact case** | Blundell, Browning & Crawford (Econometrica 2008; Blundell, JEEA 2005, Prop. 3): the support set on a new *linear* budget is convex and sharp ("E-bounds"), and its closure is an LP polytope. Inference is by bootstrap, so asymptotic. Our set is a second-order cone program because the new tariff is *quadratic* ($c'>0$). This is a real difference from their polytope, not a cosmetic one. |
| RP counterfactual sets with statistical guarantees | **Known for populations, asymptotically** | Aguiar & Kashaev, *Rev. Econ. Stud.* 88(4), 2021 (arXiv 1810.05287): Average/Quantile Varian support sets from inverting a moment test, valid asymptotically for i.i.d. individuals. They state that no RP test decides finite-sample consistency. Ours: per household, finite-sample, split-conformal. **Must cite.** |
| Slack-score conformal set (the core, N1.1(a)–(b)) | **New, as far as found** (medium confidence) | Nothing found beyond Lin–Delage–Chan. This is a negative finding; re-check the gap to conformal inverse optimization by hand before submission. |
| Joint certificate across households (N1.1(c)) | **Partially new** | Pipada Sunil Kumar et al., *Applied Energy* 427 (2026) 129059 (arXiv 2601.14663): multivariate split conformal with a max-over-outputs score, giving a joint P90 chance constraint for aggregated prosumer flexibility (Energinet mFRR). Their score is a forecast residual on aggregate capacity. Ours is a structural RP score per household, combined into a grid certificate. The max-score technique itself is known in this very domain. **Must cite.** |
| Coverage under tariff feedback shift (conjecture N1.1(d)) | **Partially new, and constrained** | Prinster et al., ICML 2024: weighted conformal prediction is valid under any feedback loop if the selection policy (here the ISO's tariff rule) is known. Mahrous & Di Pietro, arXiv 2611.05277 (preprint, abstract read): no finite-sample procedure gives equilibrium coverage and non-trivial sets when the distribution map is $L$-sensitive in total variation with $L\ge1$. For $L<1$, the excess miscoverage is about $1/((1-L)\sqrt n)$. So the conjecture must rest on structure (a fixed rational response rule), not on a generic shift argument. |
| Rationality audit of RL controllers | **Partially new** | The method is known: Andrews, arXiv 2608.05015 (CCEI as a label-free audit and regularizer for LLMs); Pattanayak & Krishnamurthy, arXiv 2102.04594 (revealed-preference tests of deep CNNs); arXiv 2505.21371 (CCEI/GARP of LLM agents). None audits RL controllers, energy or tariffs, and none computes a money-pump index. |

**Full-text check (2026-12-16).** Each paper below was read to the end.
- **Lin, Delage & Chan** ([arXiv 2402.01489](https://arxiv.org/abs/2402.01489)).
  - The score is the largest cosine between the point estimate $\bar\theta$ and any cost parameter that makes the observed decision optimal (their eq. 41). The calibrated set is a spherical cap in *parameter* space.
  - Coverage (Thm 2) means: the cap contains *some* parameter rationalizing the next decision.
  - The cap feeds one robust forward decision. It produces no set of responses, uses no Afriat inequalities, and handles new contexts only through the feasible set.
  - **Partial (conceptual) on N1.1; the gap is confirmed.**
- **Mahrous & Di Pietro** ([arXiv 2611.05277](https://arxiv.org/abs/2611.05277)).
  - Thm 3.1: an impossibility for $L\ge1$, worst case over *all* $L$-sensitive maps in total variation.
  - Thm 3.2: a lower bound of $\tilde\Omega\big(1/((1-L)\sqrt n)\big)$ for $L<1$.
  - Thm 2.8: transfer, giving coverage $\ge1-\alpha-L\varepsilon$.
  - No result covers a fixed, structured response rule. So N1.1(d) is not contradicted, but it cannot rest on generic shift arguments.
- **Krishnamurthy** ([arXiv 2507.04396](https://arxiv.org/abs/2507.04396)).
  - It has no conformal or finite-sample coverage result.
  - Its goodness-of-fit indices (Houtman–Maks, Varian/Afriat, minimal cost; Sec. 1.10) are defined for linear budgets only. It has no money-pump index and no audit of RL controllers.
  - It cites only (not used here) NIAS/NIAC tests of deep classifiers. The **rationality-audit verdict stands.**
- **Newly flagged, unread:** Hoiles & Krishnamurthy, *IEEE TSG* 2015 (see `../e3_rp_certificate/THEORY.md`).


## Numerical check

See `run.py`, `conformal.py`, `data.py` and `results/`. Controllers:
- **exact**: the optimum, with devices fixed across days;
- **day-varying**: the optimum, with device sizes changing daily;
- **MPC**: plans on noisy forecasts of base load and PV;
- **rule-based**: a heuristic battery controller.

Regimes: new tariffs from the logging distribution (exchangeable), and shifted ones (larger curvature; a moved price peak). Methods:
- conformal RP;
- the exact set (slack 0), which may be empty;
- the naive set with slack $s(D_1)$;
- black-box ridge regression plus split-conformal boxes.

`test_conformal.py` asserts:
- coverage $\ge1-\alpha$ (with a binomial tolerance) in the exchangeable regime;
- convexity (midpoints of members stay in the set);
- $\hat r=0$ and containment for the exact controller.

**Seed 0** (`results/run_seed0.md`). The setup:
- 8 households, $\lvert D_1\rvert=\lvert D_2\rvert=40$ days, 40 test days per regime, 10 random splits, $\alpha=0.1$ (target coverage 0.90).
- Regimes: "log" draws new tariffs from the logging distribution; "curv" uses curvature 0.3–0.6 cu/kWh² instead of 0.02–0.1; "peak" moves the price peak to midday.
- Coverage is the share of (household, test day) pairs whose true response lies in the set.

| controller | regime | conformal RP | exact RP (slack 0) | ridge box | joint, all 8 households (conformal RP) | width RP / ridge (kWh) |
|---|---|---|---|---|---|---|
| exact | log / curv / peak | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.91 / 0.38 / 0.22 | 1.00 / 1.00 / 1.00 | 6.2 / 2.4; 1.9 / 2.4; 14.6 / 2.4 |
| day-varying | log / curv / peak | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 0.90 / 0.39 / 0.23 | 1.00 / 1.00 / 1.00 | 6.3 / 2.5; 1.9 / 2.5; 14.6 / 2.5 |
| MPC | log / curv / peak | 0.995 / 0.83 / 1.00 | 0.89 / 0.80 / 0.89 | 0.92 / 0.51 / 0.15 | 0.96 / 0.25 / 1.00 | 8.1 / 2.3; 2.0 / 2.3; 10.7 / 2.3 |
| rule | log / curv / peak | 0.98 / 0.375 / 0.999 | 0.375 / 0.375 / 0.375 | 0.91 / 0.58 / 0.47 | 0.95 / 0.00 / 0.995 | 10.7 / 3.6; 3.4 / 3.6; 17.9 / 3.6 |

Reading:
- **In distribution ("log"):** conformal RP restores coverage where the exact set fails: 0.98 against 0.375 for the rule-based controller. It is conservative, at 0.98–1.00 rather than 0.90, because many households have $\hat r=0$. Its sets are 2.6–3.6 times wider than the ridge box.
- **Moved peak:** conformal RP keeps coverage at 0.999–1.00. The black-box box collapses to 0.15–0.47. This is the shift that structure handles. The price is wide sets, 11–18 kWh.
- **Larger curvature:** as the honest reading above predicts, coverage is not preserved. MPC drops to 0.83, and the rule-based controller to 0.375, *below* the ridge box (0.58). The joint certificate fails here (0.25 and 0.00).
- **The exact and day-varying controllers have $\hat r=0$.** Day-varying device sizes still pass the exact Afriat test: with $T=48$ dimensions and 41 days, the test has little power. This is a limit on what the score can detect, not a coverage failure.
- **Aggregate peak certificate.** It holds on all 4 width days in every cell, but it is loose. For example, under "log" it certifies 31–49 kWh against 4 kWh realized. Tightening it, for example with per-interval rather than sup-norm scales, is open.
