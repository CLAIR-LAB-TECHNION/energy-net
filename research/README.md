# Research experiments (branch `research/iso-differentiated-pricing`)

Each folder is one direction or experiment. It can be deleted without touching the others; the reusable substrate lives in `energy_net/market/`. The plan is in `../../research_plan_iso_pricing_and_reliability.md`, and the proposal draft is `../../research_proposal_personal_reference_tariffs.md`.

| Folder | Direction | Status | Key result |
|---|---|---|---|
| `energy_net/market/` | **D1** substrate: N heterogeneous prosumers, merit-order fleet with forced outages, load shedding, stochastic (CVaR) planner, exact best responses (LP for linear tariffs, QP for quadratic), tariff designs, metrics | done, tested (`tests/unittests/test_market_substrate.py`) | Passive LOLE ≈ 0.3 h/day; the planner reaches EUE 0 |
| `d2_price_of_uniformity/` | **D2** uniform vs. differentiated posted tariffs | **promising** | Uniform equilibrium price: value capture 0.79 → −0.61 as adoption 5% → 30%; with 0.02 price noise, −12.5. Personal reference: 0.997–0.999 with EUE 0. Group references: 0.94 ($K=1$) → 0.99 ($K=16$). Theory P1–P5 match the stylized simulation exactly |
| `d3_prosumer_models/` | **D3** ISO learns prosumer models from usage vectors | **promising** | Batteries identified from usage vectors (catalog exact; off-catalog size MAE 0.08–0.12 kWh). Learned personal references reach 0.98–0.99 vs. 0.92–0.96 for the best aggregate-information design, across 5 misspecified variants × 3 adoption shares. The robustness bound (D3.3) holds for 100% of battery owners in every cell with injected errors (exact QP solver). The optimal curvature moves as the theory predicts. Aggregate error from reference errors falls roughly like $1/\sqrt{N}$ |
| `e1_certified_bound/` | **C1** certified upper bound for evaluating constrained controllers (Lagrangian + information relaxation) | done, tested; SLURM for 5 seeds × 5 model variants | Storage model: the bound holds for all 13 policies (path-wise). A Lagrangian DP policy is certified within 0.04/day of the best achievable at its own EUE. MPC is pinned to 1.0–1.9 from optimal, reserve rules to 3.4–6.6. Paired gaps have s.e. 0.005–0.26 vs 1.6 for rewards. Fitted linear information penalties do not tighten the bound out of sample (the oracle is already within 0.1 near the best multiplier) |
| `e2_pareto_tariffs/` | **C2** Pareto-improving personal-reference rounds; **#9** learned curvature | done, tested; SLURM for bids on 5 seeds | Theorem C2.1 holds to solver precision (no prosumer worse off, ISO profit non-decreasing, rounds = proximal steps). From TOU herding (gap 1310) 99% of the gain in 1–6 rounds; exact optimum in 2 rounds at $c = 0.03$. Black-box prices from bids (FISTA on the dual, stopped on the Fenchel–Young gap, Prop. C2.4) give the same outcomes as the model's equilibrium prices, with 222–317 bid queries per 25 rounds. Small $c$ amplifies price errors; a clipped adaptive $c$ is near the best fixed $c$ |
| `e3_rp_certificate/` | **C3** revealed-preference identified sets; **#4** safe deployment | done, tested; SLURM for 5 seeds | Sets always contain the truth but are loose for large tariff changes and tight for local ones (width grows linearly with the step, Prop. C3.3). Sound sets under bounded net-load errors (Prop. C3.5) keep 100% containment, at a large price (EUE bound ×6.7 at 0.02 kWh error). The lowest-bound deployment rule never moves (pessimism trap); the largest certified step lowers cost on 4 of 5 days |
| `e4_certified_rounds/` | **CPR**: E2 rounds on billed days with lagged prices, each round certified by E3's sets before posting | done, tested; SLURM for 5 seeds × 2 status quos × 3 margins | Theorem CPR.1: no prosumer worse off, exact ISO-profit identity, EUE never above the limit, a convergence bound coupling welfare and ISO profit. On 3 markets CPR never exceeded its limit and closed 97–99.8% of the gap (99% in 11–13 rounds in 5 of 6 runs); uncertified $c = 0.1$ exceeded the limit in 29–30 of 30 rounds and cost the ISO $1.3$–$2.0\times10^5$. A single log certifies no improvement (Prop. CPR.4) |
| `n0_prosumer_model/` | General PartEC-type prosumer (base, shiftable and curtailable load, battery, PV, dispatchable generator, net billing) as one Clarabel QP; social optimum with optional prox terms and community groups | done, tested | Reproduces `LPBestResponse` (battery-only) to 1e-5 and the planner's cost; posted prices reproduce the prox social optimum (dispatch and net billing) |
| `n1_conformal_rp/` | **N1** conformal revealed-preference sets for approximately optimal prosumers (Afriat-slack score, split conformal) | done, tested; SLURM for 5 seeds | 8 prosumers, target 0.90: in distribution, conformal RP restores coverage where the exact set fails (rule-based controller 0.98 vs 0.375). Under a moved price peak it keeps 0.999-1.00 while a black-box ridge box falls to 0.15-0.47. Under a 5x curvature increase coverage is lost (MPC 0.83, rule 0.375, below ridge 0.58), as THEORY.md predicts. Sets are 2.6-3.6x wider than ridge; the aggregate peak certificate holds but is about 8x loose |
| `n2_community_rounds/` | **N2** community Pareto rounds: net-billing community (PartEC setting) and ISO -> aggregator -> members | done, tested; SLURM for 5 seeds | Members never worse off than standalone; aggregator profit identity exact (3e-15). Smooth costs reach PartEC's central value to 1e-6 in 21 rounds; polyhedral costs are not finite within 40 rounds. The aggregator keeps about 70% of the value. Three levels: aggregator profit monotone at $c_A=\lvert C\rvert c_I$ and loses up to 17 cu below it |
| `n3_accelerated_rounds/` | **N3** accelerated Pareto rounds (FISTA, AP, budget-safe, backtracking, restart references) with exact per-round IR | done, tested; SLURM for 5 seeds x 2 status quos | 30 prosumers, TOU status quo: rounds to a 1% gap fall from 11 to 6 ($c=1$) and 30 to 12 ($c=3$); at $c=10$ plain stalls at 7.8% while FISTA and restart reach 1% in 24. The ISO pays (final profit 129 vs 29 cu at $c=10$). Flat status quo: the same speed-up, but at $c=10$ FISTA takes the ISO's cumulative profit to $-33.5$ cu below the status quo; the budget-safe rule keeps it $\ge0$ and still reaches a 2.1% gap (plain: 16.7%). Prosumers gain every round (both status quos); identity error $<10^{-13}$ |
| `n7_onoff_devices/` | **N7** on/off appliances (non-convex prosumers): what survives without convexity, and an $O(T)$ result | done, tested; SLURM for 10 seeds | Personal references at the Shapley-Folkman point reach a total gap of at most $\tfrac{L_G}{4}TD^2$, independent of $N$ (observed 0.0085 cu at $N=400$, matching the predicted $\tfrac{L_G}{2}\sum V$; at most 19 of 24 prosumers mix). Uniform prices herd when prosumers are alike (gap grows like $N$; exact $N^2/4$ on the herd instance); with generic costs a uniform price already gives $O(T^2)$ (smooth analogue of Vujanic et al. 2016), and random personal price tilts with a re-solved price remove herding (within 2x of the personal reference; herd gap below $L_G$ at every $N$). Profit-safe sync rounds never move; async rounds do well on random instances but stop at $0.9N$ on the pair instance. IR, the profit identity and monotone $W$ hold without convexity |
| `rl_prosumers/` | E-RL1: herding with *learned* prosumers (shared PPO) | SLURM-ready, not run | `sbatch research/rl_prosumers/slurm/train.sbatch` |
| `rl_iso/` | E-RL2: learning ISO choosing curvature under vector constraints (MPAC-ready RM-CMDP) | SLURM-ready, not run | `sbatch research/rl_iso/slurm/train.sbatch` |
| `h0_idle_anchor/` | **H0** hardness check: anchored tariff priced from today's forecast, without (B1) | done, tested | At curvature 0.03 it captures 0.92 to 0.98 of the possible gain in every setting. On identical days CPR captures 0.41 and the anchored tariff 0.91 |
| `h1_sliding_window/` | **H1, H2** final prices on a sliding window, and a clairvoyant bound that pays for foresight | done, tested | Sliding window 0.90 of the clairvoyant gain, once-a-day prices 0.84, once-a-day prices plus a non-binding forecast 0.90 |
| `h3_unknown_baseline/` | **H3** the ISO never sees the baseline | done, tested | Baseline errors move money and hardly any efficiency. Certain protection is impossible for free |
| `h5_strategic/` | **H5** all five guarantees together, when prosumers plan the whole program or learn, alone or in coalitions | experiment and theory done, tested. RL runs and the large market (10,000 prosumers, [design](h5_strategic/LARGE_MARKET.md)) are SLURM-ready, not run | In markets of 20 and 60 prosumers, a baseline frozen before the program plus a small discount meets all five in 12 of 12 settings. A baseline updated from readings fails once prosumers plan ahead ([CONCLUSIONS.md](h5_strategic/CONCLUSIONS.md)) |

**Hardness checks H0 to H5** are summarized on one page in [GUARANTEES.md](GUARANTEES.md).

D4 (incentive-compatible menus) was dropped as not ambitious enough.

## Reproduce (local, CPU)

```bash
python -m pytest tests/unittests/test_market_substrate.py tests/unittests/test_market_gym.py research -q
python -m research.d2_price_of_uniformity.stylized            # P2-P5 on the stylized instance (~1 min)
python -m research.d2_price_of_uniformity.compare_designs     # E2 full grid (~1.5 h; --quick ~3 min)
python -m research.d3_prosumer_models.run_learning --variant all   # D3-E1, 5 variants (~1.5 h each; --quick)
python -m research.d3_prosumer_models.tradeoff                # D3-E2 curvature trade-off (~1 min)
python -m research.d3_prosumer_models.tradeoff --scaling      # D3-E2b fleet-size sweep (~1 min)
python -m research.e1_certified_bound.bound                   # C1 certified bound (~3 min)
python -m research.e2_pareto_tariffs.rounds                   # C2 / #9 Pareto rounds (~5 min)
python -m research.e2_pareto_tariffs.rounds --price bids      # C2 with black-box prices from bids (~5 min)
python -m research.e3_rp_certificate.certificate              # C3 / #4 certificates (~11 min)
python -m research.e4_certified_rounds.cpr --workers 4        # CPR, seed 0, all rules (~7 min; --quick ~1.5 min)
python -m research.n1_conformal_rp.run                        # N1 conformal RP sets, seed 0 (~22 min; --quick ~1 min)
python -m research.n2_community_rounds.communities --rounds 40   # N2 community rounds (~2 min)
python -m research.n3_accelerated_rounds.rounds --n 30 --rounds 40 --curvatures 0.1,1,3,10 --status tou   # N3 (~11 min per status quo; --quick)
python -m research.n7_onoff_devices.onoff                     # N7 on/off appliances, seeds 0-2 (~15 s)
python -m research.h0_idle_anchor.run --workers 6             # H0 (~15 min; --quick)
python -m research.h0_idle_anchor.cpr_row --workers 6         # CPR on the same days (~2 min)
python -m research.h0_idle_anchor.common_row --workers 6      # one curved bill for everyone (~2 min)
python -m research.h3_unknown_baseline.run --workers 6        # H3 (~15 min; --quick)
python -m research.h1_sliding_window.run --workers 6          # H1 (~15 min; --quick)
python -m research.h1_sliding_window.bound --workers 6        # H2 (~20 min; --quick)
python -m research.h1_sliding_window.no_news --workers 6      # gap without news (~2 min)
python -m research.h1_sliding_window.learning --workers 6     # H4 (~2 min)
python -m research.h5_strategic.run --workers 6               # H5, resumes from results/runs.jsonl (hours for the full grid)
python -m research.h5_strategic.run --table                   # H5, rebuild the verdict table only
python -m research.h5_strategic.newcomers --workers 6         # H5, exploratory: prosumers without history
```

Results are written to `<folder>/results/*.md|json`.

**Deeper validation on SLURM** (submit from the repo root after `mkdir -p logs`):

```bash
sbatch research/e1_certified_bound/slurm/bound.sbatch          # 5 seeds x 5 storage-model variants
sbatch research/e2_pareto_tariffs/slurm/bids.sbatch            # 5 markets x 2 status quos, prices from bids
sbatch research/e3_rp_certificate/slurm/certificate.sbatch     # 5 markets, net-load errors up to 0.1 kWh
sbatch research/e4_certified_rounds/slurm/cpr.sbatch           # 5 markets x 2 status quos x 3 margins
python -m research.e4_certified_rounds.summarize_slurm         # one table + any failed check
sbatch research/n1_conformal_rp/slurm/conformal.sbatch        # 5 seeds, all controllers and regimes
sbatch research/n2_community_rounds/slurm/communities.sbatch  # 5 markets, 40 rounds
sbatch research/n3_accelerated_rounds/slurm/rounds.sbatch     # 5 markets x 2 status quos
sbatch research/n7_onoff_devices/slurm/onoff.sbatch           # 10 seeds, N up to 800
sbatch research/h5_strategic/slurm/run.sbatch                 # H5 grid
sbatch research/h5_strategic/slurm/rl_prosumer.sbatch         # H5, PPO prosumers over many days
# H5 large market: see h5_strategic/LARGE_MARKET.md for the five parts of slurm/large_market.sbatch
```

**Solver.** `LPBestResponse` solves quadratic tariffs exactly by default (a QP, with the `clarabel` package; `pip install clarabel`). `compare_designs.py`, `stylized.py` and `run_learning.py` pin `quadratic="pwl"`, the earlier 16-segment linear approximation, so they reproduce the reported tables. `tradeoff.py` uses the exact solver; its earlier approximate results are kept as `tradeoff_*_pwl.*`.

## Value capture

Every design is scored by its system cost (bills are transfers):

$$\text{cost} = \text{generation cost} + \text{VoLL} \cdot \text{unserved energy} + \text{battery wear},$$

$$\text{value capture} = \frac{\text{cost}_{\text{passive}} - \text{cost}}{\text{cost}_{\text{passive}} - \text{cost}_{\text{optimal}}}.$$

- 1 = the planner's first-best;
- 0 = batteries unused;
- < 0 = the batteries made the system *worse* than no batteries (herding into blackouts).

## Notation

All `THEORY.md` notes use the symbols of the proposal. **Capital letters are matrices, lowercase letters are vectors.** $G_i$ is row $i$ of a matrix $G$ (a vector), and $g_t$ is entry $t$ of a vector $g$ (a number). Exempt are functions ($f_i, h_i, G, W, J$), counts ($N, T, S, M$), Lipschitz constants $L$ and the ISO's profit $\Pi$. Sets are calligraphic.

| Symbol | Meaning | Units | Name in the code |
|---|---|---|---|
| $Q$, $Q_i$ | usage of all prosumers, of prosumer $i$ (positive = import) | kWh per interval | `q`, `net` |
| $D_i$ | net load: consumption minus solar, before any flexible device acts | kWh per interval | `net`, `scheduled` |
| $X_i = Q_i - D_i$ | flexible schedule (battery and other flexible devices) | kWh per interval | `b`, `battery` |
| $b$ | base load of everyone else | kWh per interval | `base`, `base_load` |
| $q = b + \sum_i Q_i$ | aggregate load | kWh per interval | `agg`, `Q`, `demand` |
| $K_{s,t}$ | available capacity in scenario $s$, interval $t$ | kWh per interval | `capacity`, `cap_total` |
| $\lambda$ | posted price | cu/kWh | `price`, `lam` |
| $c$ | curvature of the personal quadratic charge | cu/kWh² | `c`, `curvature` |
| $\hat Q_i$ | personal reference | kWh per interval | `reference`, `ref` |
| $w_i$ | fixed charge | cu | `fixed`, `K_i` in docstrings |
| $y$, $x$ | generic usage, generic flexible schedule (dummy variables) | kWh per interval | `q`, `b` |
| $\Lambda_k$ | marginal price on logged day $k$ (rows are days) | cu/kWh | `pi`, `hist_pi` |
| $\bar q$ | certified upper aggregate load | kWh per interval | `U` in docstrings |
| $E_i$ | reference error | kWh per interval | `e_i` in docstrings |
| $\mathcal D_G$ | Bregman divergence of $G$ | cu | `bregman` |

**H5 uses the lighter notation planned for the proposal**, with separate vectors for each prosumer and no matrices.

| H5 | Other notes | Meaning |
|---|---|---|
| $q_i = n_i + b_i$ | $Q_i = D_i + X_i$ | usage = net load + battery schedule |
| $\hat n_i$, $e_i=\hat n_i-n_i$ | $\hat Q_i$, $E_i$ | baseline and its error. The reference is the forecast net load, with an idle battery |
| $\ell$ | $q$ | total load |
| $p^0$, $v$, $p^0+a\,v$ | $\lambda$ | old price, price difference, new price ($\lambda = p^0+v$ at full power $a=1$) |
| $m$ | $w_i$ | flat discount, a negative fixed charge |

Careful: $q$, $n$ and $b$ mean different things in the two columns. In H5, $w$ is the weight of own readings.

Docstrings still use the older letters $q_i, n_i, b_i, B, K_i, U$ for $Q_i, D_i, X_i, b, w_i, \bar q$. A note that needs a letter differently says so in its own symbol table.

## Theory

- `d2_price_of_uniformity/THEORY.md`:
  - P1 support;
  - P2 herding / knife-edge;
  - P3 price of uniformity $\propto N^2/K$;
  - P4 reliability;
  - P5 personal reference;
  - positioning against Hirth (endogenous prices) and Ma–Callaway–Hiskens (tracking penalties).
- `d3_prosumer_models/THEORY.md`:
  - D3.1–D3.2 identification from usage vectors;
  - D3.3 robustness bound and D3.4 its numerical check;
  - D3.5 normal-cone filtering (why the best curvature $c$ is interior);
  - D3.6 common-mode vs. idiosyncratic errors;
  - open problems.
- `e1_certified_bound/THEORY.md`: C1.1 weak duality for constrained MDPs; C1.2 strong duality (LP duality, no Slater condition needed); C1.3 certified frontier, with every optimal multiplier a supergradient; C1.4 path-wise certified gap; C1.5–C1.6 linear penalties and their one-LP fit; CVaR and chance constraints.
- `e2_pareto_tariffs/THEORY.md`: C2.1 (a) individual rationality, (b) ISO profit for any usage, (c) proximal steps with Güler's rate, each with its minimal assumptions; welfare split; C2.4 prices from bids with a Fenchel–Young stopping certificate; C2.5 convergence under summable price errors; extensions (hard reliability with Slater, rebates, previous-aggregate prices, real days); #9.1 safeguarded learned curvature.
- `e3_rp_certificate/THEORY.md`: C3.1 identified sets (convex, sharp, aggregable, one second-order cone program); C3.2 monotonicity balls; C3.3 local width; C3.4 certificates (the peak is sharp; EUE and cost are relaxations); C3.5 sound sets under bounded net-load errors; #4.1 safe deployment.
- `e4_certified_rounds/THEORY.md`: CPR.1 (a) individual rationality, (b) exact profit identity with a Bregman divergence, (r) reliability, (s) no stalling with a closed-form curvature, (c) proximal-subgradient convergence; CPR.2 welfare per round; CPR.3 certified ISO loss; CPR.4 a single log certifies no improvement.
- `n1_conformal_rp/THEORY.md`: N1.1 (a) split-conformal coverage, (b) a convex SOCP set, (c) a joint certificate for all prosumers (chance-constrained peak); N1.2 the $\varepsilon$-optimality slack lemma; N1.3 a sound set with known slack; why coverage under any tariff shift fails as first conjectured; novelty against Lin-Delage-Chan conformal inverse optimization.
- `n2_community_rounds/THEORY.md`: N2.1 net-billing community (member IR against standalone, non-negative aggregator start, aggregator profit identity); N2.2 three levels (aggregator and ISO identities, the $\lvert C\rvert c_I$ threshold, the ISO curvature as a pure transfer); open N2.3-N2.5.
- `n3_accelerated_rounds/THEORY.md`: N3.1 IR for any reference and the exact profit identity; N3.2 FISTA rounds (IR, $2c\,\mathrm{dist}^2/(k+1)^2$ rate, cumulative profit bound); N3.3 budget-safe, backtracking and restart variants; open lower bound N3.4.
- `n0_prosumer_model/THEORY.md`: Lemma 0 (a) the net-position cost of a general prosumer is convex, (b) polyhedral with attained minimum for piecewise-linear costs, (c) a net-billing bill is convex and subadditive iff buy price >= sell price; flagged limits (on/off appliances, battery complementarity).
- `n7_onoff_devices/THEORY.md`: N7.1 rounds without convexity (IR, profit identity, monotone social cost, finite termination, regret certificate); N7.2 the $O(T)$ Shapley-Folkman theorem with personal references (unique best response, IR, ISO identity); N7.3 lower bounds for uniform prices and profit-safe sticky rounds, and (d) uniform prices suffice up to $T^2$ for generic costs; N7.4 the coordination step from best responses only; open problems; novelty checked 2026-12-15 (counting classic, tariff layer partially new).
