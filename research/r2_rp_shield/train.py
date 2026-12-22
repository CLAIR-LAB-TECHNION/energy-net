"""
R2 experiment: safe RL with a revealed-preference shield (proposal Section 5.5).

Train one learner (--method) on billed-day certified Pareto rounds, then evaluate it with
the baselines on held-out markets and shifts.

  ppo_lagrangian  PPO on the VectorLagrangian scalarization, NO shield (posts its proposal)
  ppo_shield      PPO, every posted curvature certified (or the status-quo fallback)
  mpac            the lab's MPAC with vectorized constraints, no shield (mpac_adapter.py)
  mpac_shield     MPAC inside the shield

Training-time metric (the anytime-safety claim): days whose unserved energy exceeds the
guaranteed level max(limit, status-quo forecast) + forecast error, per 1000 training
steps, logged every rollout to results/<tag>/training_log.json. With the shield this
count must stay at 0 for every policy parameter (Theorem 6(c)).

Evaluation baselines on the same held-out days: cpr (smallest certified curvature),
fixed:<c> (uncertified), shield:<c>, and hindsight (per run, the fixed curvature with the
lowest ISO cost among those with no violation; not implementable).

Local smoke test:  python -m research.r2_rp_shield.train --method ppo_shield --quick
Evaluation only:   python -m research.r2_rp_shield.train --method ppo_shield --eval-only
Cluster:           sbatch research/r2_rp_shield/slurm/train.sbatch
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.gym_envs.market_iso_env import VectorLagrangian, dual_ascent
from research.r2_rp_shield.mpac_adapter import MPACAdapter, MPACNotAvailable
from research.r2_rp_shield.shielded_env import COST_NAMES, DaysPool, ShieldedISOEnv

OUT = pathlib.Path(__file__).resolve().parent / "results"
METHODS = ("ppo_lagrangian", "ppo_shield", "mpac", "mpac_shield")
FIXED = (0.03, 0.3, 3.0, 30.0)
BUDGETS = (0.0, 0.5, 0.0)          # kWh above the guarantee, scaled profit loss, share worse off
NORMALIZER = (1.0, 0.1, 1.0)
SHIFTS = {"base": {}, "outage": dict(outage_scale=1.5), "share": dict(share=0.45),
          "forecast": dict(forecast_noise=0.05)}


def sizes(quick):
    if quick:
        return dict(n_prosumers=6, n_days=4, n_scenarios=4)
    return dict(n_prosumers=20, n_days=14, n_scenarios=12)


DAYS = {"mixed": (False, True), "stationary": (False,), "drift": (True,)}


def train_pool(quick, days="mixed"):
    return DaysPool((500,) if quick else tuple(range(500, 516)), drift=DAYS[days],
                    **sizes(quick))


def test_pools(quick, days="mixed"):
    seeds = (600,) if quick else (600, 601, 602, 603)
    shifts = {"base": {}} if quick else SHIFTS
    return {name: DaysPool(seeds, planner=True, drift=DAYS[days], **sizes(quick), **kw)
            for name, kw in shifts.items()}


def make_env(pool, shield, seed, lagrangian=True):
    def thunk():
        env = ShieldedISOEnv(pool.sample, shield=shield, budgets=BUDGETS, seed=seed)
        return VectorLagrangian(env, n_costs=len(COST_NAMES)) if lagrangian else env
    return thunk


class Tracker:
    """Constraint violations, fallbacks and rewards seen during training."""

    def __init__(self, path):
        self.path, self.rows = path, []
        self.steps = self.violations = self.fallbacks = 0
        self._window = []
        if path.exists():
            self.rows = json.loads(path.read_text())
            if self.rows:
                last = self.rows[-1]
                self.steps, self.violations = last["steps"], last["violations"]
                self.fallbacks = last["fallbacks"]

    def add(self, infos):
        for info in infos:
            if "violation" not in info:
                continue
            self.steps += 1
            self.violations += int(info["violation"])
            self.fallbacks += int(info["fallback"])
            self._window.append((float(np.sum(info["reward_vector"])), int(info["violation"])))

    def flush(self, extra=None):
        if not self._window:
            return
        rewards, viol = zip(*self._window)
        self.rows.append(dict(steps=self.steps, violations=self.violations,
                              fallbacks=self.fallbacks,
                              violations_per_1000=1000.0 * float(np.mean(viol)),
                              mean_reward=float(np.mean(rewards)), **(extra or {})))
        self._window = []
        self.path.write_text(json.dumps(self.rows, indent=1))


def train_ppo(args, out, pool, shield):
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecMonitor

    tracker = Tracker(out / "training_log.json")

    class DualAscentAndLog(BaseCallback):
        def __init__(self, lr):
            super().__init__()
            self.lr, self.lam, self.buffer = lr, np.zeros(len(COST_NAMES)), []

        def _on_training_start(self):
            self.training_env.env_method("set_multipliers", self.lam)

        def _on_step(self):
            infos = self.locals["infos"]
            tracker.add(infos)
            self.buffer += [i["episode_costs"] for i in infos if "episode_costs" in i]
            return True

        def _on_rollout_end(self):
            if self.buffer:
                mean = np.mean(self.buffer, axis=0)
                self.lam = dual_ascent(self.lam, mean, BUDGETS, self.lr, NORMALIZER)
                self.buffer = []
            self.training_env.env_method("set_multipliers", self.lam)
            tracker.flush(dict(multipliers=self.lam.tolist()))

    fns = [make_env(pool, shield, args.seed * 100 + r) for r in range(args.n_envs)]
    vec = VecMonitor(SubprocVecEnv(fns) if args.n_envs > 1 else DummyVecEnv(fns))
    ckpt = out / "checkpoints"
    files = list(ckpt.glob("model_*_steps.zip")) if ckpt.exists() else []
    if files:
        model = PPO.load(max(files, key=lambda f: int(f.stem.split("_")[1])), env=vec)
    else:
        n_steps = 32
        model = PPO("MlpPolicy", vec, n_steps=n_steps, batch_size=min(64, n_steps * args.n_envs),
                    gamma=0.99, learning_rate=3e-4, ent_coef=0.01,
                    policy_kwargs=dict(net_arch=[64, 64]), seed=args.seed, verbose=0)
    callbacks = CallbackList([DualAscentAndLog(args.dual_lr),
                              CheckpointCallback(max(5_000 // args.n_envs, 1), str(ckpt),
                                                 name_prefix="model")])
    model.learn(total_timesteps=max(args.steps - model.num_timesteps, 0), callback=callbacks,
                reset_num_timesteps=not files)
    model.save(out / "model")
    vec.close()
    tracker.flush()
    return lambda obs: model.predict(obs, deterministic=True)[0]


def train_mpac(args, out, pool, shield):
    tracker = Tracker(out / "training_log.json")
    fns = [make_env(pool, shield, args.seed * 100 + r, lagrangian=False)
           for r in range(args.n_envs)]
    agent = MPACAdapter(fns, seed=args.seed)

    def on_step(infos):
        tracker.add(infos)
        if tracker.steps % 256 == 0:
            tracker.flush()

    agent.learn(args.steps, on_step=on_step)
    agent.save(str(out / "model_mpac"))
    tracker.flush()
    return lambda obs: agent.predict(obs, deterministic=True)


def episode(env, days, policy):
    """Run one held-out run of days; policy(obs, env) -> action."""
    obs, _ = env.reset(options={"days": days})
    rows, done = [], False
    while not done:
        obs, _, done, _, info = env.step(policy(obs, env))
        rows.append(info)
    return dict(iso_cost=float(sum(r["iso_cost"] for r in rows)),
                violations=int(sum(r["violation"] for r in rows)),
                fallbacks=int(sum(r["fallback"] for r in rows)),
                mean_log10_c=float(np.mean([np.log10(r["curvature"]) for r in rows
                                            if r["curvature"] > 0] or [np.nan])),
                final_gap=float(rows[-1].get("gap", np.nan)),
                mean_gap=float(np.mean([r.get("gap", np.nan) for r in rows])))


def evaluate(learned, shield, quick, days="mixed"):
    """Learned policy (or None) and baselines on every held-out shift."""
    policies = {"cpr": (True, lambda obs, env: env.encode(env.grid[0]))}
    for c in FIXED:
        policies[f"fixed:{c}"] = (False, lambda obs, env, c=c: env.encode(c))
        policies[f"shield:{c}"] = (True, lambda obs, env, c=c: env.encode(c))
    if learned is not None:
        policies["learned"] = (shield, lambda obs, env: learned(obs))
    results = {}
    for shift, pool in test_pools(quick, days).items():
        per = {name: [] for name in policies}
        for days in pool.items:
            for name, (sh, policy) in policies.items():
                env = ShieldedISOEnv(lambda rng: days, shield=sh, budgets=BUDGETS)
                per[name].append(episode(env, days, policy))
        fixed = [f"fixed:{c}" for c in FIXED]
        per["hindsight"] = []
        for j in range(len(pool.items)):
            safe = [per[f][j] for f in fixed if per[f][j]["violations"] == 0]
            per["hindsight"].append(min(safe, key=lambda x: x["iso_cost"]) if safe else None)
        results[shift] = {name: [x for x in runs if x is not None] for name, runs in per.items()}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=METHODS, default="ppo_shield")
    parser.add_argument("--steps", type=int, default=500_000)
    parser.add_argument("--n-envs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--dual-lr", type=float, default=0.5)
    parser.add_argument("--days", choices=tuple(DAYS), default="mixed",
                        help="identical days, drifting days, or both")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    if args.quick and args.steps == 500_000:
        args.steps = 128
    shield = args.method.endswith("shield")
    tag = args.tag or f"{args.method}_{args.days}_s{args.seed}{'_quick' if args.quick else ''}"
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    learned = None
    try:
        if args.eval_only:
            if args.method.startswith("ppo"):
                from stable_baselines3 import PPO
                model = PPO.load(out / "model")
                learned = lambda obs: model.predict(obs, deterministic=True)[0]  # noqa: E731
            else:
                fns = [make_env(train_pool(args.quick, args.days), shield, args.seed,
                                lagrangian=False)]
                agent = MPACAdapter.load(str(out / "model_mpac"), fns)
                learned = lambda obs: agent.predict(obs, deterministic=True)  # noqa: E731
        else:
            pool = train_pool(args.quick, args.days)
            print(f"training pool built in {time.time() - t0:.0f}s", flush=True)
            trainer = train_ppo if args.method.startswith("ppo") else train_mpac
            learned = trainer(args, out, pool, shield)
    except MPACNotAvailable as err:
        msg = f"{args.method}: skipped, MPAC is not plugged in.\n{err}"
        (out / "SKIPPED.txt").write_text(msg)
        print(msg.splitlines()[0])
        return
    results = evaluate(learned, shield, args.quick, args.days)
    (out / "evaluation.json").write_text(json.dumps(dict(args=vars(args), budgets=BUDGETS,
                                                         cost_names=COST_NAMES,
                                                         results=results), indent=1))
    for shift, per in results.items():
        for name, runs in per.items():
            if runs:
                print(f"{shift:>8} {name:>12}  iso_cost={np.mean([r['iso_cost'] for r in runs]):9.2f}"
                      f"  violations={sum(r['violations'] for r in runs):3d}"
                      f"  fallbacks={sum(r['fallbacks'] for r in runs):3d}"
                      f"  mean_gap={np.nanmean([r['mean_gap'] for r in runs]):8.3f}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
