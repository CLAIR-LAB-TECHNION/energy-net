"""
Experiment 3, RL for the ISO (README.md): one policy for many populations, trained against best responses.

    python -m research.s2_continuous_game.learn --seed 0 --episodes 12000                # cluster
    python -m research.s2_continuous_game.learn --seed 0 --test 1000 --tests 5           # cluster, final test
    python -m research.s2_continuous_game.learn --table
    python -m research.s2_continuous_game.learn --seed 0 --episodes 16 --n 4 --envs 2 --quick    # smoke test

Several episodes run side by side (--envs), because one home with a constrained appliance takes seconds to compute
and all other processors would wait for it.

An episode is one decision: the action fixes the whole tariff, all prosumers compute their best response to it, and
then the reward is paid. So a response never depends on prices that the ISO has not chosen yet, and the questions of
Gerstgrasser and Parkes (2023) are not needed here. They are needed in stage 2.
    sees     what meters show on the base tariff: consumption, estimated panels, share of new prosumers, growth of the
             consumption. It does not see batteries, appliances or the true size of panels.
    chooses  25 numbers: smooth changes of the price function over time, weather and shortage, the curvature of
             the penalty, and by how much it pays less than it charges
    reward   ISO profit per prosumer and day, minus its profit with the fixed tariff for the same population, weather
             and shortages. The second part does not depend on the action. It only removes noise.
The flat amount is not learned. For every tariff the ISO takes the most profitable one (iso.fee). It can find it by
trying, because it sees who takes part. How many take part is reported, and is not a condition.
The power plants grow with each population (game.grow). Reliability is not learned here. For every tariff, the
weight of unserved energy in the generation plan rises until at most 0.002% of all energy is not served in a long
simulation (iso.weight). The cost of this plan is part of the profit. In stage 2 this weight is part of the reward.
Compared on new populations with the fixed tariff it starts from, and with a new design for each population.

What changed after the first run, which ended below the fixed tariff (results/learn.md, results/ppo):
    noise      the random changes of the action shrink from 0.10 to 0.03 by a fixed schedule (before: 0.30, and PPO
               hardly reduced it)
    length     12,000 episodes instead of 4,096. Episodes are cheaper, because each process draws 16 populations once,
               keeps their answers to the base tariff, and starts every search for best responses from the answers to
               the fixed tariff, with 3 rounds instead of 8
    fee        follows from the tariff (before: one of the 26 numbers)
    sees       panels as estimated from meters (before: their true size)

Trained with groups of 60 prosumers. The final test uses the same trained policy, unchanged, on new groups of 1,000
prosumers in a market of that size (--test 1000).
A training that was stopped continues from its last checkpoint. A finished one is not repeated: to train again, delete
results/ppo_2/seed<k>_*. Finished test groups are kept. --quick writes to results/ppo_2_quick.
"""

import argparse
import json
import pickle
import re
import time
from dataclasses import replace
from functools import partial
from pathlib import Path

import gymnasium as gym
import numba
import numpy as np

from research.s2_continuous_game import iso
from research.s2_continuous_game.game import (BASE, C0, GAP_MAX, GAP_MIN, U, UNSERVED, X, Policy, crowd, demand, draw,
                                              expected_supply, make, measured_supply, memory, net_mean)
from research.s2_continuous_game.prosumers import T

RESULTS = Path(__file__).parent / "results"
HOUR = 2 * np.pi * ((7 + np.arange(T) / 2) % 24) / 24
WAVES = np.stack([f(k * HOUR) for k in (1, 2, 3, 4) for f in (np.sin, np.cos)])
SCALE = np.concatenate([[0.3], np.full(16, 0.10), np.full(6, 0.06), [0.5], [1.0]])
SIZE = SCALE.size                       # 25: scale, 8 waves x (1, weather), shortage x (1, sin, cos) twice, c, gap
NOISE = (0.10, 0.03)                    # size of the random changes of the action, at the start and at the end


def tariff(base, a):
    """The tariff ``base`` changed by the action a [25], each number usually between -1 and 1."""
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
    odds = np.log((part + 0.05) / (1.05 - part)) + a[24]
    gap = GAP_MIN + (GAP_MAX - GAP_MIN) / (1 + np.exp(-odds))
    return replace(base, lam=lam, mu=lam - gap, c=max(base.c * np.exp(a[23]), 0.05))


class Leader(gym.Env):
    """pool: number of populations that are drawn once and kept (training). file: where they are saved. done:
    episodes before this start, so that a continued training draws new ones."""

    metadata = {"render_modes": []}

    def __init__(self, seed, mkt, base, n, days=365, years=5, rounds=12, threads=None, pool=0, file=None, done=0):
        if threads:
            numba.set_num_threads(threads)
        self.mkt, self.base, self.n, self.days, self.rounds = mkt, base, n, days, rounds
        self.rng, self.long = np.random.default_rng([seed, 500]), mkt.path(700_000, years * 365)
        self.observation_space = gym.spaces.Box(-10, 10, (4,), np.float32)
        self.action_space = gym.spaces.Box(-3, 3, (SIZE,), np.float32)
        if file is not None and Path(file).exists():
            self.pool = pickle.loads(Path(file).read_bytes())
        else:
            self.pool = [self.prepare(self.population(), int(self.rng.integers(1 << 30))) for _ in range(pool)]
            if file is not None:
                Path(file).write_bytes(pickle.dumps(self.pool))
        self.rng = np.random.default_rng([seed, 501, done])

    def population(self):
        p = draw(self.rng, self.n, self.rng.uniform(0, 1))
        cars = self.rng.random(self.n) < self.rng.uniform(0, 0.4)
        return replace(p, ev=np.where(cars, 10.0, 0.0), cap=p.cap * self.rng.uniform(0.5, 2.0))

    def facts(self, p, ref):
        """What the ISO sees, from the fit of the meter readings on the base tariff (ref: iso.base)."""
        own = np.abs(p.shape - p.load / p.load.sum(1, keepdims=True)).max(1) < 1e-9
        more, panels = ref["seen"].T                        # what battery, appliance and noise add to the fit
        return np.array([(p.load.sum() + more.sum()) / self.n / 12 - 1, (p.kw + panels).sum() / self.n / 3.3 - 1,
                         1 - own.mean(), more.sum() / self.n / 10], np.float32)

    def prepare(self, p, seed):
        """Everything about a population that does not depend on the action."""
        path, mem = self.mkt.path(seed, self.days), memory(p)
        ref = iso.base(self.mkt, p, path)
        crowd(path, p, self.base, mem, rounds=12)           # the search for other tariffs starts from these answers
        own = crowd(self.long, p, BASE, ref["mem"], rounds=1, damp=0.0, bucket=np.arange(p.n), nb=p.n)["trade"]
        now = measured_supply(replace(self.long, fleet=ref["mkt"].fleet), own.sum(0), ref["supply"]["plan"])["cost"]
        home = dict(p=p, path=path, ref=ref, mem=mem, own=own.astype(np.float32), now=now, facts=self.facts(p, ref))
        return dict(home, fixed=self.quick(home, self.base)[0])

    def quick(self, home, pol, rounds=3):
        """(ISO profit above the base tariff, share of prosumers that take part) for a prepared population."""
        p, ref, mem = home["p"], home["ref"], home["mem"].copy()
        a = crowd(home["path"], p, pol, mem, rounds=rounds)
        pol, join, _ = iso.fee(ref["mkt"], p, pol, ref, a)
        new = crowd(self.long, p, pol, mem, rounds=1, damp=0.0, bucket=join.astype(int), nb=2)["trade"][1]
        total = new + home["own"][~join].sum(0, dtype=float)
        return self.score(p, pol, ref, a, join, total, self.long, total, home["now"])[0], float(join.mean())

    def score(self, p, pol, ref, a, join, total, where, seen, now):
        """(profit above the base tariff, savings, share of energy not served, weight of unserved energy). The ISO
        chooses the weight on its own long path (total), and is judged on ``where`` (seen). now: cost of supply
        there when everybody is on the base tariff."""
        mkt = ref["mkt"]
        mean = net_mean(p)[:, :, None] + ref["use"][~join].sum(0) + a["use"][join].sum(0)
        w = iso.weight(mkt, mean, iso.MARGIN * UNSERVED * demand(mkt, p), self.long, total)
        s = measured_supply(replace(where, fleet=mkt.fleet), seen, expected_supply(mkt, mean, w)["plan"])
        bill = np.where(join, a["bill"] - pol.m, ref["bill"])
        profit = (bill.sum() - s["cost"] - ref["bill"].sum() + now) / self.n
        return profit, float(np.maximum(ref["cost"] - a["cost"] + pol.m, 0).mean()), s["eue"] / demand(mkt, p), w

    def judge(self, p, pol, seed, test):
        """The numbers of ``score``, and the shares of all prosumers and of battery owners that take part. Full
        search for best responses. test: path on which supply is judged."""
        path, mem = self.mkt.path(seed, self.days), memory(p)
        ref = iso.base(self.mkt, p, path)
        a = crowd(path, p, pol, mem, rounds=self.rounds)
        pol, join, _ = iso.fee(ref["mkt"], p, pol, ref, a)
        total, seen = (iso.played(x, p, pol, mem, ref, join)[1] for x in (self.long, test))
        alone = crowd(test, p, BASE, ref["mem"], rounds=1, damp=0.0)["trade"][0]
        now = measured_supply(replace(test, fleet=ref["mkt"].fleet), alone, ref["supply"]["plan"])["cost"]
        own = join[p.cap > 0]
        return *self.score(p, pol, ref, a, join, total, test, seen, now), float(join.mean()), float(own.mean())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.home = self.pool[self.rng.integers(len(self.pool))]
        return self.home["facts"], {}

    def step(self, action):
        profit, joined = self.quick(self.home, tariff(self.base, action))
        return self.home["facts"], float(profit - self.home["fixed"]), True, False, dict(profit=profit, joined=joined)


def market(seed, n, quick):
    """(market, prosumers, the three paths on which the ISO designs its tariff)."""
    mkt, p = make(seed, n)
    return mkt, p, (mkt.path(100 + seed, 60), mkt.path(200 + seed, 365), mkt.path(300 + seed, (2 if quick else 50) * 365))


def train(a, out):
    """Train PPO, or continue from the last checkpoint. Saves the fixed tariff it starts from and, last, the policy."""
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor

    class Quieter(BaseCallback):
        """Sets the noise of the actions by a fixed schedule. It is not learned."""

        def _on_rollout_start(self):
            part = min(self.num_timesteps / a.episodes, 1.0)
            with torch.no_grad():
                self.model.policy.log_std.fill_(np.log(NOISE[0]) + part * np.log(NOISE[1] / NOISE[0]))

        def _on_step(self):
            return True

    mkt, p, paths = market(a.seed, a.n, a.quick)
    kept = out / f"seed{a.seed}_base.npz"
    if kept.exists():
        base = load_base(kept)
    else:
        base = iso.design(mkt, *paths, iso.typical(p, a.seed), C0, rounds=8 if a.quick else 30)
        np.savez_compressed(kept, lam=base.lam, mu=base.mu, c=base.c, m=base.m, guard=base.guard)
    days, years, pool = (30, 1, 2) if a.quick else (365, 5, 16)
    part = max(numba.config.NUMBA_NUM_THREADS // a.envs, 1)
    old = sorted((int(re.search(r"_(\d+)_steps", f.name)[1]), f) for f in out.glob(f"seed{a.seed}_*_steps.zip"))
    done = old[-1][0] if old else 0
    env = SubprocVecEnv([partial(Leader, 100 * a.seed + k, mkt, base, a.n, days, years, 12, part, pool,
                                 out / f"seed{a.seed}_pool{k}.pkl", done) for k in range(a.envs)])
    env = VecMonitor(env, str(out / f"seed{a.seed}_from{done}"), info_keywords=("profit", "joined"))
    batch = 8 if a.quick else 128
    if old:
        model = PPO.load(old[-1][1], env=env, device="cpu")
    else:
        model = PPO("MlpPolicy", env, n_steps=batch // a.envs, batch_size=batch // 4, n_epochs=8,
                    gamma=1.0, gae_lambda=1.0, learning_rate=5e-4, ent_coef=0.0, target_kl=0.05, seed=a.seed,
                    device="cpu", policy_kwargs=dict(log_std_init=float(np.log(NOISE[0])), net_arch=[64, 64]))
    print("starts at episode", done, flush=True)
    if done < a.episodes:
        save = CheckpointCallback(4 * batch // a.envs, str(out), f"seed{a.seed}")
        model.learn(a.episodes - done, callback=[Quieter(), save], reset_num_timesteps=not old)
    env.close()
    model.save(out / f"seed{a.seed}_final.zip")


def load_base(file):
    z = np.load(file)
    return Policy(z["lam"], z["mu"], float(z["c"]), float(z["m"]), guard=float(z["guard"]))


def compare(a, out, n, groups):
    """The fixed, the learned and a newly designed tariff on new groups of n prosumers."""
    from stable_baselines3 import PPO
    start = time.time()
    model = PPO.load(out / f"seed{a.seed}_final.zip", device="cpu")
    base = load_base(out / f"seed{a.seed}_base.npz")
    file = out / f"groups_{n}_{a.seed}.jsonl"
    done = {json.loads(x)["group"] for x in file.read_text().splitlines()} if file.exists() else set()
    mkt, _, paths = market(a.seed, n, a.quick)
    test = Leader(a.seed, mkt, base, n, days=30 if a.quick else 365, years=1 if a.quick else 10, rounds=12)
    far = mkt.path(800_000 + a.seed, (1 if a.quick else 50) * 365)
    for k in sorted(set(range(groups)) - done):
        test.rng = np.random.default_rng([a.seed, n, k, 600])           # group k is the same in every run
        q = test.population()
        ref = iso.base(mkt, q, mkt.path(900_000 + k, test.days))
        action, _ = model.predict(test.facts(q, ref), deterministic=True)
        new = iso.design(mkt, *paths, iso.typical(q, k), C0, rounds=8 if a.quick else 30)
        row = {name: test.judge(q, x, 900_000 + k, far) for name, x in
               (("fixed", base), ("learned", tariff(base, action)), ("designed", new))}
        with open(file, "a") as f:
            f.write(json.dumps(dict(n=n, seed=a.seed, group=k, **row), default=float) + "\n")
        print(n, k, {x: np.round(y, 6).tolist() for x, y in row.items()}, f"{time.time() - start:.0f} s", flush=True)


def table(rows):
    lines = ["# RL for the ISO, tested on new groups", "", "Written by `learn.py --table`. Money per prosumer and day, "
             "compared with the base tariff. The policy was trained with groups of 60 prosumers. Every tariff has its most "
             "profitable fee.", ""]
    for n in sorted({r["n"] for r in rows}):
        here = [r for r in rows if r["n"] == n]
        seeds = sorted({r["seed"] for r in here})
        lines += [f"## Groups of {n} prosumers: trained policies {len(seeds)}, groups {len(here)}", "",
                  "| Tariff | ISO earns more | Prosumers save | Take part | Battery owners that take part | Unserved energy "
                  "(limit 0.0020%) | Worst group |", "|---|---|---|---|---|---|---|"]
        for name, label in (("fixed", "fixed tariff"), ("learned", "learned by PPO"), ("designed", "new design for each group")):
            v = np.array([r[name] for r in here])
            lines.append(f"| {label} | {v[:, 0].mean():.3f} | {v[:, 1].mean():.3f} | {100 * v[:, 4].mean():.0f}% | "
                         f"{100 * v[:, 5].mean():.0f}% | {100 * v[:, 2].mean():.4f}% | "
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
    ap.add_argument("--episodes", type=int, default=12000)
    ap.add_argument("--test", type=int, help="no training: test the trained policy on groups of this size")
    ap.add_argument("--tests", type=int, default=20, help="number of test groups")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    out = RESULTS / ("ppo_2_quick" if a.quick else "ppo_2")
    out.mkdir(parents=True, exist_ok=True)
    if a.table:
        rows = [json.loads(x) for f in sorted(out.glob("groups_*.jsonl")) for x in f.read_text().splitlines()]
        (out.parent / f"{'learn_2_quick' if a.quick else 'learn_2'}.md").write_text(table(rows), encoding="utf-8")
        print(table(rows))
        return
    if a.test is None and not (out / f"seed{a.seed}_final.zip").exists():
        train(a, out)
    compare(a, out, a.test or a.n, a.tests)


if __name__ == "__main__":
    main()
