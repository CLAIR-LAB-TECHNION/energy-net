# E-RL2: a learning ISO with vector constraints (MPAC-ready)

**Question.** D3-E2 (`research/d3_prosumer_models/tradeoff.py`) showed that the best curvature $c$ of the personal-reference tariff depends on the ISO's error regime:
- **Price errors** (common to all prosumers) call for a large $c$.
- **Reference errors** (idiosyncratic) call for a small $c$.
- **A wrong side is catastrophic:** at price error $\sigma_{\text{price}} = 0.03$, $c = 0.003$ gives value capture −12.

The regime is not observed. Can a learning ISO infer it from yesterday's realized deviations, adapt $c$, and keep the reliability, revenue and fairness constraints?

**Environment** (`energy_net/gym_envs/market_iso_env.py`). One step is one day; an episode is 7 days of one latent regime (`contexts.py`).

| RM-CMDP element (MPAC draft, Eq. 1) | Here |
|---|---|
| action | $(\log c,\ \text{price markup})$ |
| observation | ex-ante day features + yesterday's feedback (mean $\lVert q_i - \hat q_i \rVert$, aggregate deviation, previous action, EUE, peak) |
| reward vector $r \in \mathbb{R}^1$ | −ISO cost $G(Q)$ / 100: expected generation cost + VoLL × EUE, which the ISO observes. Battery wear is a prosumer cost the ISO does not observe, so it is not in the reward. |
| cost vector $g \in \mathbb{R}^3$, budgets $\beta$ | (EUE kWh/day ≤ 0.5, revenue deficit ≤ 0, share worse off than under the uniform price ≤ 0.6) |
| deployment shift (MPAC App. D) | regimes outside the training range, a different `outage_scale`, a different adoption `share` |

**Baselines.** `train.py` runs three, all on the same held-out episodes:
- PPO + `VectorLagrangian`, with one multiplier per constraint and projected dual ascent per rollout;
- fixed curvatures;
- a regime oracle: the best fixed $c$ per regime, chosen ex post.

**MPAC.** There is no MPAC implementation in this repo or online. The algorithm is specified in `background_material/MPAC_AAAI_2027 (5).pdf` (Algorithm 1, Appendix C). The adapter and its required interface are in `research/r2_rp_shield/mpac_adapter.py`. Set `MPAC_IMPL=<module>:<Class>` to plug in the lab's code. MPAC with vectorized constraints plugs in directly:
- train on `info["reward_vector"]` (one risk-aware critic per component, for example CVaR on generation cost);
- treat each entry of `info["cost_vector"]` as its own constraint against `info["budgets"]`, using the CRPO-style switch per violated constraint instead of one scalar constraint $J_{\text{safe}} \le B$.

No reward scalarization is needed on the env side; `VectorLagrangian` exists only for the PPO baseline.

**Run on gipdeep** (from the `energy-net` repo root):

```bash
mkdir -p logs
sbatch research/rl_iso/slurm/train.sbatch                # seeds {0,1,2} x {fairness on, off}; 60k steps each
```

- Each step solves 20 prosumer LPs, which takes about 0.1–0.3 s per env step.
- With 8 env processes, 60k steps take about 1–2 h per job.
- Jobs resume from checkpoints after preemption.
- Results go to `results/<tag>/evaluation.json`.

**Local smoke test** (under 1 minute): `python -m research.rl_iso.train --steps 64 --n-envs 1 --quick`

**Delete:** remove this folder and `energy_net/gym_envs/market_iso_env.py`, together with its tests in `tests/unittests/test_market_gym.py`.
