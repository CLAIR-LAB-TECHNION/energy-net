"""
A prosumer that learns its battery policy from its own bills (PPO) under a measured baseline.

    python -m research.h5_strategic.rl_prosumer --steps 4000 --n-envs 1 --quick    # smoke test
    sbatch research/h5_strategic/slurm/rl_prosumer.sbatch                           # gipdeep

The policy sees the hour, its stored energy, today's posted prices, its own expected usage
against today's baseline, average prices of the past two weeks and the days until it is measured
again. Nobody tells it that readings move the baseline: it can only learn that from its bills.
The exact planner of core.py is the yardstick, for the same prosumers and the same prices.
"""

import argparse
import json
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from research.h5_strategic.core import (P0, T, Design, Response, World, past_mean, respond, score,
                                        start)

OUT = Path(__file__).parent / "results" / "rl"


class Market:
    """One world with prices posted for prosumers that do not look ahead (they stay fixed)."""

    def __init__(self, seed, design, days, n):
        self.world, self.design = World(seed, n=n, days=days), design
        self.sched, _, self.v = start(self.world, design)
        self.past = past_mean(self.v)


class LearningProsumer(gym.Env):
    """Hourly control of one battery for a whole program. Action in [-1, 1]: share of the
    charge (+) or discharge (-) limit. Reward: minus the extra cost over the old tariff (cu)."""

    metadata = {"render_modes": []}

    def __init__(self, markets, seed=0, who=None):
        self.markets, self.who = markets, who
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, (9 + 3 * T,), np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        k, i = self.who or (self.rng.integers(len(self.markets)), None)
        self.m = self.markets[k]
        self.i = int(self.rng.integers(self.m.world.n)) if i is None else i
        w = self.m.world
        self.level, self.t = w.s0[self.i], 0
        self.reading = w.net[self.i] - w.frozen[self.i]       # completed by battery use
        self.b = np.zeros((w.days, T))
        self.wear = np.zeros(w.days)
        days = np.flatnonzero(self.m.sched.measured[self.i])
        self.next = np.array([min(days[days >= d], default=d + T) - d for d in range(w.days)])
        self._new_day()
        return self._obs(), {}

    def _new_day(self):
        w, d = self.m.world, self.t // T
        own = self.m.sched.own(self.i, self.reading + self.b, self.m.design)[d]
        self.on = not self.m.sched.measured[self.i, d]
        self.gap = w.net[self.i, d] - w.frozen[self.i, d] - self.m.design.w * own   # n - nhat

    def _obs(self):
        w, i = self.m.world, self.i
        d, h = divmod(min(self.t, w.days * T - 1), T)
        ahead = lambda row: np.concatenate([row[h:], np.zeros(h)])
        phase, cap = 2 * np.pi * h / T, max(w.bat.cap[i], 1e-6)      # 0 = no battery
        head = [np.sin(phase), np.cos(phase), self.level / cap, (self.level - w.s0[i]) / cap,
                cap / 15, w.bat.rate_c[i] / 5, float(self.on), self.next[d] / 30,
                (w.days - d) / w.days]
        return np.clip(np.concatenate([head, ahead(self.m.v[d]) * self.on, ahead(self.gap) * self.on,
                                       np.roll(self.m.past[d], -h)]), -10, 10).astype(np.float32)

    def step(self, action):
        w, i, bat = self.m.world, self.i, self.m.world.bat
        d, h = divmod(self.t, T)
        a = float(np.clip(np.asarray(action).ravel()[0], -1, 1))
        x = min(a * bat.rate_c[i], (bat.cap[i] - self.level) / bat.eta_c[i]) if a > 0 else \
            max(a * bat.rate_d[i], -self.level * bat.eta_d[i])
        self.level = float(np.clip(self.level + max(x, 0) * bat.eta_c[i] - max(-x, 0) / bat.eta_d[i],
                                   0, bat.cap[i]))
        wear = abs(x) * bat.wear[i]
        self.b[d, h] = x
        self.wear[d] += wear
        cost = P0 * x + wear
        if self.on:
            z = self.gap[h] + x
            cost += self.m.design.power * (self.m.v[d, h] * z + 0.5 * self.m.design.c * z * z)
        self.t += 1
        done = self.t == w.days * T
        if done:                                            # missing energy is bought back
            cost += max(w.s0[i] - self.level, 0) * (P0 + bat.wear[i]) / bat.eta_c[i]
        elif self.t % T == 0:
            self._new_day()
        return self._obs(), -cost, done, False, {}


def evaluate(policy, seeds, design, days, n):
    """Extra cost and baseline shift of learned prosumers, next to the exact planners."""
    rows = []
    for seed in seeds:
        m = Market(seed, design, days, n)
        w, zero = m.world, np.zeros((days, T))
        teams = {k: [respond(w, design, m.sched, i, m.v, zero, k, None, m.past) for i in range(n)]
                 for k in ("day", "rule", "whole")}
        teams["learned"] = []
        for i in range(n):
            env = LearningProsumer([m], who=(0, i))
            obs, done = env.reset()[0], False
            while not done:
                obs, _, done, _, _ = env.step(policy(obs))
            teams["learned"].append(Response(env.b, env.wear, m.sched.own(i, env.reading + env.b,
                                                                         design)))
        for k, rs in teams.items():
            s = score(w, design, m.sched, m.v, rs, np.stack([r.own for r in rs]))
            rows.append(dict(seed=seed, prosumers=k, extra=float(s["extra"].mean()),
                             moved=s["moved"], profit=s["profit"], gain=s["gain"]))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=20_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    design = Design(every=a.every, window=3)
    days, n, train, test = (12, 4, [900], [950]) if a.quick else (a.days, 20, range(900, 908),
                                                                  range(950, 953))
    out = OUT / f"ppo_every{a.every}_s{a.seed}{'_quick' if a.quick else ''}"
    out.mkdir(parents=True, exist_ok=True)
    markets = [Market(s, design, days, n) for s in train]
    fns = [lambda r=r: LearningProsumer(markets, seed=1000 * a.seed + r) for r in range(a.n_envs)]
    vec = SubprocVecEnv(fns) if a.n_envs > 1 else DummyVecEnv(fns)
    saves = sorted((out / "checkpoints").glob("model_*_steps.zip"),
                   key=lambda f: int(f.stem.split("_")[1]))
    # the effect of a reading lasts window x every days, so the horizon must be long
    if saves:                                               # continue after preemption
        vec = VecNormalize.load(str(saves[-1]).replace("model_", "model_vecnormalize_", 1)
                                .replace(".zip", ".pkl"), vec)
        model = PPO.load(saves[-1], env=vec)
    else:
        vec = VecNormalize(vec, norm_obs=False, gamma=0.9995)
        model = PPO("MlpPolicy", vec, n_steps=T * days, batch_size=T * days, gamma=0.9995,
                    gae_lambda=0.98, learning_rate=3e-4, seed=a.seed,
                    policy_kwargs=dict(net_arch=[256, 256]), verbose=0)
    keep = CheckpointCallback(max(200_000 // a.n_envs, 1), str(out / "checkpoints"), "model",
                              save_vecnormalize=True)
    model.learn(max(a.steps - model.num_timesteps, 0), callback=keep,
                reset_num_timesteps=not saves)
    model.save(out / "model")
    rows = evaluate(lambda o: model.predict(o, deterministic=True)[0], test, design, days, n)
    (out / "evaluation.json").write_text(json.dumps(dict(args=vars(a), rows=rows), indent=1))
    for k in ("day", "rule", "whole", "learned"):
        s = [r for r in rows if r["prosumers"] == k]
        print(f"{k:8s} extra {np.mean([r['extra'] for r in s]):+.3f} cu/day  baseline moved "
              f"{np.mean([r['moved'] for r in s]):.2f} kWh/day  ISO profit "
              f"{np.mean([r['profit'] for r in s]):+.3f}")


if __name__ == "__main__":
    main()
