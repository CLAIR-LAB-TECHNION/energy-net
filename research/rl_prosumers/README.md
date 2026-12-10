# E-RL1: learned prosumers under uniform vs personal-reference tariffs

**Question.** D2 and D3 assume exact LP best responses. Two things could happen with learned battery policies:
- Bounded rationality could break the herding that makes uniform prices fail. Policy noise acts like random tie-breaking.
- A shared policy could instead herd even harder, because identical features lead to identical actions.

The experiment also checks whether the personal-reference tariff still coordinates a learned fleet.

**Setup.**
- One PPO policy, shared by all prosumers, is trained on single-prosumer episodes. Each episode draws a (day, tariff design) pair from `train.py: day_designs`: TOU, uniform marginal cost, uniform quadratic, and personal reference with $c \in \lbrace 0.003, 0.03, 0.1, 0.3 \rbrace$.
- The policy is deployed on every prosumer of held-out markets at once, via `energy_net/gym_envs/market_prosumer_env.py: PolicyResponse`.
- Each design is scored by value capture, EUE and peak, next to the LP best response.

**Run on gipdeep** (from the `energy-net` repo root):

```bash
mkdir -p logs
sbatch research/rl_prosumers/slurm/train.sbatch          # 6 jobs: seeds {0,1,2} x forecast noise {0, 0.15}
STEPS=500000 sbatch research/rl_prosumers/slurm/train.sbatch   # shorter budget
```

- Jobs requeue after preemption and resume from `results/<tag>/checkpoints/`.
- Results go to `results/<tag>/evaluation.json`, and the summary table is printed at the end of each log.
- Override the conda setup with `CONDA_SH=/path/to/conda.sh CONDA_ENV=myenv sbatch ...`.

**Local smoke test** (about 1 minute): `python -m research.rl_prosumers.train --steps 3000 --n-envs 1 --quick --n-prosumers 12`

**What to look for.**
- Herding with learned agents: under `uniform_mc`, is the learned peak or EUE as bad as the LP one?
- Personal-reference value capture with learned agents.
- How the gap between learned and LP prosumers depends on the curvature $c$.

**Delete:** remove this folder and `energy_net/gym_envs/market_prosumer_env.py`, together with its test in `tests/unittests/test_market_gym.py`.
