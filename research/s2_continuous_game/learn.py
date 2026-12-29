"""
Experiment 3, RL for the ISO (README.md): one policy for many populations, trained against best responses.

    python -m research.s2_continuous_game.learn --seed 0 --episodes 4000                 # cluster
    python -m research.s2_continuous_game.learn --seed 0 --test 1000 --tests 5           # cluster, final test
    python -m research.s2_continuous_game.learn --table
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

Trained with groups of 60 prosumers, because every episode needs new best responses. The final test uses the same
trained policy, unchanged, on new groups of 1,000 prosumers in a market of that size (--test 1000).
A finished training is not repeated: to train again, delete results/ppo/seed<k>_*. Finished test groups are kept.
--quick writes to results/ppo_quick, so that it never mixes with real results.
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
from research.s2_continuous_game.game import (C0, GAP_MAX, GAP_MIN, U, UNSERVED, X, Policy, crowd, demand, draw,
                                              expected_supply, make, measured_supply, memory, net_mean)
from research.s2_continuous_game.prosumers import T

RESULTS = Path(__file__).parent / "results"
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


def market(seed, n, quick):
    """(market, prosumers, the three paths on which the ISO designs its tariff)."""
    mkt, p = make(seed, n)
    return mkt, p, (mkt.path(100 + seed, 60), mkt.path(200 + seed, 365), mkt.path(300 + seed, (2 if quick else 50) * 365))


def train(a, out):
    """Train PPO and save the fixed tariff it starts from and, last, the trained policy."""
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
    mkt, p, paths = market(a.seed, a.n, a.quick)
    base = iso.design(mkt, *paths, iso.typical(p, a.seed), C0, rounds=8 if a.quick else 30)
    days, years = (30, 1) if a.quick else (365, 5)
    part = max(numba.config.NUMBA_NUM_THREADS // a.envs, 1)
    env = VecMonitor(SubprocVecEnv([partial(Leader, 100 * a.seed + k, mkt, base, a.n, days, years, 8, part)
                                    for k in range(a.envs)]), str(out / f"seed{a.seed}"))
    batch = 8 if a.quick else 128
    model = PPO("MlpPolicy", env, n_steps=batch // a.envs, batch_size=batch // 4, n_epochs=8,
                gamma=1.0, gae_lambda=1.0, learning_rate=5e-4, ent_coef=0.0, target_kl=0.05, seed=a.seed, device="cpu",
                policy_kwargs=dict(log_std_init=-1.2, net_arch=[64, 64]))
    model.learn(a.episodes, callback=CheckpointCallback(4 * batch // a.envs, str(out), f"seed{a.seed}"))
    env.close()
    np.savez_compressed(out / f"seed{a.seed}_base.npz", lam=base.lam, mu=base.mu, c=base.c, m=base.m, guard=base.guard)
    model.save(out / f"seed{a.seed}_final.zip")


def compare(a, out, n, groups):
    """The fixed, the learned and a newly designed tariff on new groups of n prosumers."""
    from stable_baselines3 import PPO
    start = time.time()
    model = PPO.load(out / f"seed{a.seed}_final.zip", device="cpu")
    z = np.load(out / f"seed{a.seed}_base.npz")
    base = Policy(z["lam"], z["mu"], float(z["c"]), float(z["m"]), guard=float(z["guard"]))
    file = out / f"groups_{n}_{a.seed}.jsonl"
    done = {json.loads(x)["group"] for x in file.read_text().splitlines()} if file.exists() else set()
    mkt, _, paths = market(a.seed, n, a.quick)
    test = Leader(a.seed, mkt, base, n, days=30 if a.quick else 365, years=1 if a.quick else 10, rounds=12)
    far = mkt.path(800_000 + a.seed, (1 if a.quick else 50) * 365)
    for k in sorted(set(range(groups)) - done):
        test.rng = np.random.default_rng([a.seed, n, k, 600])           # group k is the same in every run
        q = test.population()
        action, _ = model.predict(test.facts(q), deterministic=True)
        new = iso.design(mkt, *paths, iso.typical(q, k), C0, rounds=8 if a.quick else 30)
        row = {name: test.judge(q, x, 900_000 + k, far) for name, x in
               (("fixed", base), ("learned", tariff(base, action)), ("designed", new))}
        with open(file, "a") as f:
            f.write(json.dumps(dict(n=n, seed=a.seed, group=k, **row), default=float) + "\n")
        print(n, k, {x: np.round(y, 6).tolist() for x, y in row.items()}, f"{time.time() - start:.0f} s", flush=True)


def table(rows):
    lines = ["# RL for the ISO, tested on new groups", "", "Written by `learn.py --table`. Money per prosumer and day, "
             "compared with the base tariff. The policy was trained with groups of 60 prosumers.", ""]
    for n in sorted({r["n"] for r in rows}):
        here = [r for r in rows if r["n"] == n]
        seeds = sorted({r["seed"] for r in here})
        lines += [f"## Groups of {n} prosumers: trained policies {len(seeds)}, groups {len(here)}", "",
                  "| Tariff | ISO earns more | Prosumers save | Unserved energy (limit 0.0020%) | Worst group |",
                  "|---|---|---|---|---|"]
        for name, label in (("fixed", "fixed tariff"), ("learned", "learned by PPO"), ("designed", "new design for each group")):
            v = np.array([r[name] for r in here])
            lines.append(f"| {label} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {100 * v[:, 2].mean():.4f}% | "
                         f"{100 * v[:, 2].max():.4f}% |")
        more = [np.mean([r["learned"][0] - r["fixed"][0] for r in here if r["seed"] == s]) for s in seeds]
        lines += ["", f"The ISO earns {np.mean(more):+.3f} more with the learned than with the fixed tariff. "
                  f"Worst policy {min(more):+.3f}, best policy {max(more):+.3f}.", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=60, help="prosumers per episode of the training")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--episodes", type=int, default=4000)
    ap.add_argument("--test", type=int, help="no training: test the trained policy on groups of this size")
    ap.add_argument("--tests", type=int, default=20, help="number of test groups")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    out = RESULTS / ("ppo_quick" if a.quick else "ppo")
    out.mkdir(parents=True, exist_ok=True)
    if a.table:
        rows = [json.loads(x) for f in sorted(out.glob("groups_*.jsonl")) for x in f.read_text().splitlines()]
        (out.parent / f"{'learn_quick' if a.quick else 'learn'}.md").write_text(table(rows), encoding="utf-8")
        print(table(rows))
        return
    if a.test is None and not (out / f"seed{a.seed}_final.zip").exists():
        train(a, out)
    compare(a, out, a.test or a.n, a.tests)


if __name__ == "__main__":
    main()
