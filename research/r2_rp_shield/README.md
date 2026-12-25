# R2: safe RL with a revealed-preference shield

**Question.** Can a learning ISO choose the curvature $c_k$ of billed-day certified Pareto rounds (proposal Section 5.4, Theorem 6) and beat certified Pareto rounds' (CPR's) fixed rule without ever breaking reliability, during training too?

**Shield.** Each day the ISO certifies every grid curvature $c$ for today's candidate tariff. A curvature is certified when $\mathrm{EUE}(\bar q^k(c)) \le \bar\epsilon$, where:
- $\bar q^k(c)$ is the certified upper load (kWh per interval). It is built from the revealed-preference sets of all logged days (`research/e3_rp_certificate`) and from the ISO's forecasts of today's net loads and base load.
- $\bar\epsilon$ is the reliability limit (kWh per day).

The posted curvature is the smallest certified one at or above the learner's proposal. If nothing is certified, the ISO falls back to the status-quo price under the same fixed-charge rule.

The proof of Theorem 6(c) only uses that the posted tariff is certified. So for **every policy parameter, on every day, including during training**:
- no prosumer is worse off than under the same day's status quo (6(a));
- $\mathrm{EUE}(q^k) \le \max(\bar\epsilon, \mathrm{EUE}^k_{sq}) + \sum_t e_t^+$, where $e$ is the forecast error (kWh per interval) (6(c)).

The assumptions are B1–B6, and the prosumers are exact, myopic best responders. Learning prosumers are not covered by 6(c). Monotonicity holds only for a fixed candidate tariff: an extra log can only shrink the identified sets. The certified set $C_k$ itself can grow or shrink from day to day, because the candidate tariff (reference, price, forecasts) changes.

**Files.**

| file | content |
|---|---|
| `billed_rounds.py` | eq:billed with a moving reference $D_i^k + X_i^{k-1}$ and the status-quo fallback, on identical or drifting days. Every day's record carries the quantities of Theorem 6(a)–(d). It replaces `research/e4_certified_rounds/cpr.py`, which still implements the identical-days version. |
| `shielded_env.py` | A Gym env with one step per billed day and the action $\log c$. It has the shield switch and the vector-CMDP interface (`reward_vector`, `cost_vector`, `budgets`). |
| `mpac_adapter.py` | The MPAC interface. **There is no MPAC implementation in this repo or online.** The algorithm is in `background_material/MPAC_AAAI_2027 (5).pdf` (Algorithm 1, Appendix C). Plug in the lab's code with `export MPAC_IMPL=<module>:<Class>`. The required class interface is in the module docstring. |
| `train.py` | Trains one method (`ppo_lagrangian`, `ppo_shield`, `mpac`, `mpac_shield`) and logs violations *during training*. It then evaluates against CPR, fixed and shielded-fixed curvatures, and a hindsight best fixed curvature, on held-out markets and shifts (base, outage ×1.5, adoption share 0.45, 5% forecast error). |
| `summarize.py` | Aggregates the cluster runs into `results/summary.md`. |
| `test_*.py` | Theorem 6 on identical and drifting days, the shield, monotonicity of identified sets, and the MPAC interface. |

**Run on gipdeep** (from the `energy-net` repo root):

```bash
mkdir -p logs
# optional, once the lab's MPAC is available:
#   export MPAC_IMPL=mpac.agent:MPAC  PYTHONPATH=/path/to/mpac:$PYTHONPATH
sbatch research/r2_rp_shield/slurm/train.sbatch   # 4 methods x 5 seeds x {identical, drifting} days, 500k steps
sbatch research/r2_rp_shield/slurm/eval.sbatch    # re-evaluation only (after plugging in MPAC)
python -m research.r2_rp_shield.summarize          # results/summary.md
```

- One env step (20 prosumers, 48 intervals, 12 outage scenarios, 14-day episodes) takes about 0.1 s.
- With 8 env processes, 500k steps take about 2–4 h per task.
- PPO tasks resume from checkpoints.
- MPAC tasks without `MPAC_IMPL` write `SKIPPED.txt` and exit.

**What to look for.**
- The `violations` column of the training table must be 0 for every `*_shield` run. This is the anytime-safety claim.
- The unshielded learners show the violations that a Lagrangian learner incurs while it learns.
- On held-out shifts, compare each learner's ISO cost with CPR and the hindsight curvature. The fallback counts show what the shield costs.

**Local tests and smoke test** (about 1 minute):

```bash
python -m pytest research/r2_rp_shield -q
python -m research.r2_rp_shield.train --method ppo_shield --quick --n-envs 1
```

**Delete:** remove this folder. Nothing else imports it.
