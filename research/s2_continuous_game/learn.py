"""
Experiment 3, RL for the ISO (README.md): one policy for many populations, trained against best responses.

    python -m research.s2_continuous_game.learn --seed 0 --episodes 4000                 # cluster
    python -m research.s2_continuous_game.learn --seed 0 --episodes 8 --n 4 --envs 2 --quick    # smoke test

Several episodes run side by side (--envs), because one home with a car takes seconds to compute and all other
processors would wait for it.

One episode follows Gerstgrasser and Parkes (2023): the ISO fixes its whole tariff, all prosumers compute their
best response to it, and only then the reward is paid. So an episode is one decision with continuous actions.
    sees     what an ISO can know: consumption, estimated panels, share of new prosumers, extra consumption
             (cars show only as this). It does not see batteries.
    chooses  26 numbers: smooth changes of the price function over time, weather and shortage, the curvature of
             the penalty, the flat discount, and by how much it pays less than it charges
    reward   ISO profit above the base tariff, all prosumers together, per prosumer and day
The power plants grow with each population (game.grow). Reliability is not learned here. For every tariff, the
weight of unserved energy in the generation plan rises until at most 0.002% of all energy is not served in a long
simulation (iso.weight). The cost of this plan is part of the profit. In stage 2 this weight is part of the reward.
Compared on new populations with the fixed tariff it starts from, and with a new design for each population.
"""

import argparse
import json
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import gymnasium as gym
import numba
import numpy as np

from research.s2_continuous_game import iso
from research.s2_continuous_game.game import (C0, GAP_MAX, GAP_MIN, U, UNSERVED, X, crowd, demand, draw,
                                              expected_supply, make, measured_supply, memory, net_mean)
from research.s2_continuous_game.prosumers import T

OUT = Path(__file__).parent / "results" / "ppo"
HOUR = 2 * np.pi * ((7 + np.arange(T) / 2) % 24) / 24
WAVES = np.stack([f(k * HOUR) for k in (1, 2, 3, 4) for f in (np.sin, np.cos)])
SCALE = np.concatenate([[0.3], np.full(16, 0.10), np.full(6, 0.06), [0.5], [0.6], [1.0]])
SIZE = SCALE.size                       # 26: scale, 8 waves x (1, weather), shortage x (1, sin, cos) twice, c, m, gap


def tariff(base, a):
    """The tariff ``base`` changed by the action a [26], each number usually between -1 and 1."""
    a = np.asarray(a, float) * SCALE
    x, up = X - 0.77, np.maximum(U, 0.0)
    mean = base.lam.mean()
    lam = mean + (base.lam - mean) * (1 + a[0])
    lam = lam + np.einsum("k,kt->t", a[1:9], WAVES)[:, None, None]
    lam = lam + 3 * np.einsum("k,kt,w->tw", a[9:17], WAVES, x)[:, :, None]
    daily = np.stack([np.ones(T), WAVES[0], WAVES[1]])
    lam = lam + np.einsum("k,kt,z->tz", a[17:20], daily, U)[:, None, :]
    lam = lam + np.einsum("k,kt,z->tz", a[20:23], daily, up ** 2 / 4)[:, None, :]
    part = (float((base.lam - base.mu).mean()) - GAP_MIN) / (GAP_MAX - GAP_MIN)
    odds = np.log((part + 0.05) / (1.05 - part)) + a[25]
    gap = GAP_MIN + (GAP_MAX - GAP_MIN) / (1 + np.exp(-odds))
    return replace(base, lam=lam, mu=lam - gap, c=max(base.c * np.exp(a[23]), 0.05), m=base.m + a[24])


class Leader(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed, mkt, base, n, days=365, years=5, rounds=8, threads=None):
        if threads:
            numba.set_num_threads(threads)
        self.mkt, self.base, self.n, self.days, self.rounds = mkt, base, n, days, rounds
        self.rng, self.long = np.random.default_rng([seed, 500]), mkt.path(700_000, years * 365)
        self.observation_space = gym.spaces.Box(-10, 10, (4,), np.float32)
        self.action_space = gym.spaces.Box(-3, 3, (SIZE,), np.float32)

    def population(self):
        p = draw(self.rng, self.n, self.rng.uniform(0, 1))
        cars = self.rng.random(self.n) < self.rng.uniform(0, 0.4)
        return replace(p, ev=np.where(cars, 10.0, 0.0), cap=p.cap * self.rng.uniform(0.5, 2.0))

    def facts(self, p):
        own = np.abs(p.shape - p.load / p.load.sum(1, keepdims=True)).max(1) < 1e-9
        return np.array([p.load.sum() / self.n / 12 - 1, p.kw.sum() / self.n / 3.3 - 1, 1 - own.mean(),
                         p.ev.sum() / self.n / 10], np.float32)

    def judge(self, p, pol, seed, test=None):
        """(ISO profit above the base tariff, savings, share of energy not served, weight of unserved energy).
        test: path on which unserved energy is reported, default the ISO's own long path."""
        path, mem = self.mkt.path(seed, self.days), memory(p)
        ref = iso.base(self.mkt, p, path)
        mkt = ref["mkt"]
        a = crowd(path, p, pol, mem, rounds=self.rounds)
        join = ref["cost"] - a["cost"] + pol.m > 1e-9
        mean = net_mean(p)[:, :, None] + ref["use"][~join].sum(0) + a["use"][join].sum(0)
        side, both = join.astype(int), []
        for where in ([self.long] if test is None else [self.long, test]):
            _, total = iso.played(where, p, pol, mem, ref, join)
            alone = crowd(where, p, iso.BASE, ref["mem"], rounds=1, damp=0.0, bucket=0 * side, nb=1)["trade"][0]
            both.append((replace(where, fleet=mkt.fleet), total, alone))
        w = iso.weight(mkt, mean, iso.MARGIN * UNSERVED * demand(mkt, p), self.long, both[0][1])
        where, total, alone = both[-1]
        s = measured_supply(where, total, expected_supply(mkt, mean, w)["plan"])
        now = measured_supply(where, alone, ref["supply"]["plan"])
        bill = np.where(join, a["bill"] - pol.m, ref["bill"])
        profit = (bill.sum() - s["cost"] - ref["bill"].sum() + now["cost"]) / self.n
        saving = float(np.maximum(ref["cost"] - a["cost"] + pol.m, 0).mean())
        return profit, saving, s["eue"] / demand(mkt, p), w

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p = self.population()
        return self.facts(self.p), {}

    def step(self, action):
        profit = self.judge(self.p, tariff(self.base, action), int(self.rng.integers(1 << 30)))[0]
        return self.facts(self.p), float(profit), True, False, dict(profit=profit)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--tests", type=int, default=20)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    mkt, p = make(a.seed, a.n)
    paths = mkt.path(100 + a.seed, 60), mkt.path(200 + a.seed, 365), mkt.path(300 + a.seed, (2 if a.quick else 50) * 365)
    base = iso.design(mkt, *paths, iso.typical(p, a.seed), C0, rounds=8 if a.quick else 30)
    days, years = (30, 1) if a.quick else (365, 5)
    part = max(numba.config.NUMBA_NUM_THREADS // a.envs, 1)
    env = VecMonitor(SubprocVecEnv([partial(Leader, 100 * a.seed + k, mkt, base, a.n, days, years, 8, part)
                                    for k in range(a.envs)]), str(OUT / f"seed{a.seed}"))
    batch = 8 if a.quick else 128
    model = PPO("MlpPolicy", env, n_steps=batch // a.envs, batch_size=batch // 4, n_epochs=8,
                gamma=1.0, gae_lambda=1.0, learning_rate=5e-4, ent_coef=0.0, target_kl=0.05, seed=a.seed, device="cpu",
                policy_kwargs=dict(log_std_init=-1.2, net_arch=[64, 64]))
    model.learn(a.episodes, callback=CheckpointCallback(4 * batch // a.envs, str(OUT), f"seed{a.seed}"))
    env.close()
    test, rows = Leader(a.seed + 10_000, mkt, base, a.n, days=days, years=1 if a.quick else 10, rounds=12), []
    far = mkt.path(800_000 + a.seed, (1 if a.quick else 50) * 365)
    for k in range(2 if a.quick else a.tests):
        q, seed = test.population(), 900_000 + k
        action, _ = model.predict(test.facts(q), deterministic=True)
        new = iso.design(mkt, *paths, iso.typical(q, k), C0, rounds=8 if a.quick else 30)
        rows.append({name: test.judge(q, x, seed, far) for name, x in
                     (("fixed", base), ("learned", tariff(base, action)), ("designed", new))})
        print(k, {x: np.round(y, 6).tolist() for x, y in rows[-1].items()}, f"{time.time() - start:.0f} s", flush=True)
    mean = {k: np.round(np.mean([r[k] for r in rows], 0), 6).tolist() for k in rows[0]}
    print("ISO earns more, prosumers save, unserved share, weight of unserved energy:", mean)
    if not a.quick:
        (OUT / f"seed{a.seed}.json").write_text(json.dumps(dict(episodes=a.episodes, mean=mean, rows=rows), default=float))


if __name__ == "__main__":
    main()
