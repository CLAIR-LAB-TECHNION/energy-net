"""
E-RL2: a learning ISO that tunes the personal-reference tariff under
vector constraints (unserved energy, revenue deficit, share worse off).

Learner: PPO on the VectorLagrangian scalarization, one multiplier per
constraint, updated by projected dual ascent after every rollout. This is
the constrained-RL *baseline*; the environment exposes the RM-CMDP vectors
(info["reward_vector"], info["cost_vector"], info["budgets"]) that MPAC
with vectorized constraints (AAAI-2027 draft, Eq. 1) consumes directly; see
README.md for the mapping.

Baselines on the same held-out episodes (same regimes and errors):
  * fixed_c{c}   one curvature for every day (markup 0)
  * regime_oracle  the best fixed c per regime, chosen ex post (upper bound
                 for any policy that cannot see the regime)

Local smoke test:  python -m research.rl_iso.train --steps 200 --n-envs 1 --quick
Cluster:           sbatch research/rl_iso/slurm/train.sbatch
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.gym_envs.market_iso_env import (
    COST_NAMES,
    MarketISOEnv,
    VectorLagrangian,
    dual_ascent,
)
from energy_net.market import LPBestResponse
from research.rl_iso.contexts import N_FEATURES, EpisodePool

OUT = pathlib.Path(__file__).resolve().parent / "results"
FIXED_CURVATURES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
BUDGETS = (0.5, 0.0, 0.6)       # per-day: EUE kWh, revenue deficit (scaled), share worse off
COST_NORMALIZER = (1.0, 0.1, 1.0)


def make_env(pool, budgets, fairness, seed):
    def thunk():
        env = MarketISOEnv(pool.sample, LPBestResponse(), n_features=N_FEATURES,
                           budgets=budgets, fairness=fairness, seed=seed)
        return VectorLagrangian(env)
    return thunk


def action_for(env: MarketISOEnv, curvature: float, markup: float = 0.0) -> np.ndarray:
    """Inverse of MarketISOEnv.decode."""
    a0 = 2.0 * (np.log10(curvature) - env.log_c[0]) / (env.log_c[1] - env.log_c[0]) - 1.0
    a1 = 2.0 * (markup - env.markup_range[0]) / (env.markup_range[1] - env.markup_range[0]) - 1.0
    return np.array([a0, a1], dtype=np.float32)


def run_episode(env, policy, rng_seed, regime):
    """Roll one held-out episode with a fixed regime; policy(obs) -> action."""
    env._rng = np.random.default_rng(rng_seed)
    env.days = env.episode_fn.__self__.sample(env._rng, regime=regime)
    env.k, env.feedback = 0, np.zeros(6)
    obs, done, rows = env._obs(), False, []
    while not done:
        obs, _, done, _, info = env.step(policy(obs))
        rows.append({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in info.items()})
    return rows


def evaluate(pool, policies, regimes, episodes_per_regime, fairness):
    env = MarketISOEnv(pool.sample, LPBestResponse(), n_features=N_FEATURES,
                       budgets=BUDGETS, fairness=fairness)
    results = {}
    for name, make_policy in policies.items():
        per_regime = []
        for r, regime in enumerate(regimes):
            rows = []
            for e in range(episodes_per_regime):
                rows += run_episode(env, make_policy(env), 10_000 + 100 * r + e, regime)
            per_regime.append({
                "regime": list(regime),
                "value_capture": float(np.mean([x["value_capture"] for x in rows])),
                "cost_vector": np.mean([x["cost_vector"] for x in rows], axis=0).tolist(),
                "mean_log10_c": float(np.mean(np.log10([x["curvature"] for x in rows]))),
            })
        results[name] = per_regime
    fixed = [k for k in results if k.startswith("fixed_c")]
    results["regime_oracle"] = [max((results[k][r] for k in fixed), key=lambda x: x["value_capture"])
                                for r in range(len(regimes))]
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dual-lr", type=float, default=0.5)
    parser.add_argument("--no-fairness", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    class DualAscent(BaseCallback):
        def __init__(self, lr):
            super().__init__()
            self.lr, self.lam, self.buffer = lr, np.zeros(len(COST_NAMES)), []

        def _on_training_start(self):
            self.training_env.env_method("set_multipliers", self.lam)

        def _on_step(self):
            self.buffer += [i["episode_costs"] for i in self.locals["infos"] if "episode_costs" in i]
            return True

        def _on_rollout_end(self):
            if self.buffer:
                mean = np.mean(self.buffer, axis=0)
                self.lam = dual_ascent(self.lam, mean, BUDGETS, self.lr, COST_NORMALIZER)
                for j, name in enumerate(COST_NAMES):
                    self.logger.record(f"constraints/{name}", float(mean[j]))
                    self.logger.record(f"multipliers/{name}", float(self.lam[j]))
                self.buffer = []
            self.training_env.env_method("set_multipliers", self.lam)

    seeds = (300,) if args.quick else (300, 301, 302, 303)
    test_seeds = (400,) if args.quick else (400, 401)
    days = 3 if args.quick else 14
    episode_days = 2 if args.quick else 7
    fairness = not args.no_fairness
    tag = args.tag or f"ppo_lagrangian_s{args.seed}{'_nofair' if args.no_fairness else ''}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    pool = EpisodePool(seeds, days=days, n_scenarios=4 if args.quick else 12, episode_days=episode_days)
    test_pool = EpisodePool(test_seeds, days=days, n_scenarios=4 if args.quick else 12,
                            episode_days=episode_days)
    print(f"episode pools built in {time.time() - t0:.0f}s", flush=True)
    fns = [make_env(pool, BUDGETS, fairness, args.seed * 100 + r) for r in range(args.n_envs)]
    vec = VecMonitor(SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns))
    files = list((out / "checkpoints").glob("model_*_steps.zip")) if (out / "checkpoints").exists() else []
    if files:
        model = PPO.load(max(files, key=lambda f: int(f.stem.split("_")[1])), env=vec)
    else:
        n_steps = 32  # per env; 32 * n_envs is a multiple of the batch size
        model = PPO("MlpPolicy", vec, n_steps=n_steps, batch_size=min(64, n_steps * args.n_envs),
                    gamma=0.99, learning_rate=3e-4, ent_coef=0.01,
                    policy_kwargs=dict(net_arch=[64, 64]), seed=args.seed, verbose=1)
    callbacks = CallbackList([DualAscent(args.dual_lr),
                              CheckpointCallback(max(5_000 // args.n_envs, 1), str(out / "checkpoints"),
                                                 name_prefix="model")])
    model.learn(total_timesteps=max(args.steps - model.num_timesteps, 0), callback=callbacks,
                reset_num_timesteps=not files)
    model.save(out / "model")
    vec.close()

    regimes = [(0.0, 0.0), (0.0, 0.03), (0.2, 0.0), (0.2, 0.03)]
    if args.quick:
        regimes = regimes[:2]
    policies = {"ppo_lagrangian": lambda env: (lambda obs: model.predict(obs, deterministic=True)[0])}
    for c in FIXED_CURVATURES:
        policies[f"fixed_c{c}"] = lambda env, c=c: (lambda obs: action_for(env, c))
    results = evaluate(test_pool, policies, regimes, 1 if args.quick else 3, fairness)
    (out / "evaluation.json").write_text(json.dumps({"args": vars(args), "budgets": BUDGETS,
                                                     "cost_names": COST_NAMES, "results": results},
                                                    indent=1))
    for name, per_regime in results.items():
        cells = "  ".join(f"{r['regime']}: vc={r['value_capture']:.3f} logc={r['mean_log10_c']:.2f}"
                          for r in per_regime)
        print(f"{name:>16}  {cells}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
