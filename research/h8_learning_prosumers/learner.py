"""
Experiment B (README.md): prosumers that learn from their own bills, one PPO policy each.

    python -m research.h8_learning_prosumers.learner --rule "announced days" --who 0 --steps 200000
    python -m research.h8_learning_prosumers.learner --table

A learner repeats its own program many times. Once per day it sees its battery, the prices, its
expected usage against its baseline, and what its meter has shown in this block. It then chooses its
battery schedule for the day. Nobody tells it that readings move the baseline. Its reward is what it
saves on this day against an idle battery. One step is one day, so PPO's discount factor is the
patience gamma of THEORY.md. (Hourly decisions were tried first: after 3 million steps they earned
at most a third of the planner's saving, because a reading pays only after up to 700 steps.)
"""

import argparse
import json
import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from gymnasium import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv

from research.h5_strategic.core import P0, T
from research.h7_checked_days.model import Checks, realized
from research.h8_learning_prosumers.patience import OUT, RULES, judge, market
from research.h8_learning_prosumers.planner import patient


class Meter:
    """The baselines of N copies of one prosumer, block by block. Same numbers as realized()."""

    def __init__(self, world, rule, ck, i, n):
        self.w, self.rule, self.ck, self.i = world, rule, ck, i
        self.G = ck.level_map(world, rule, i, ck.checked[i].astype(float))
        self.gap = np.zeros((n, ck.blocks, T))
        self.days = [np.array([ck.announced[i, k]]) if rule.source == "announced" else
                     k * ck.L + np.flatnonzero(ck.checked[i, k * ck.L:(k + 1) * ck.L])
                     for k in range(ck.blocks)]

    def levels(self, m, total):
        return total @ self.G[m].T                          # [n, 2]

    def block(self, who, m, u):
        """[who, L, T] baselines of block m. u [who, days, T]: surprises of all earlier days."""
        w, i, L = self.w, self.i, self.ck.L
        d, past = np.arange(m * L, (m + 1) * L), u[:, :m * L]
        total = np.zeros((len(who), w.days))
        total[:, :m * L] = past.sum(2)
        th = self.levels(m, total)
        if m and self.rule.source != "none":                # what block m-1 shows beyond the levels
            use = self.days[m - 1]
            self.gap[who, m - 1] = past[:, use].mean(1) - th[:, :1] * w.alpha[i] \
                - th[:, 1:] * w.beta[i] * w.sun[use].mean()
        out = w.frozen[i, d] + th[:, 0, None, None] * w.alpha[i] \
            + th[:, 1, None, None] * w.beta[i] * w.sun[d][:, None]
        if self.rule.source != "none":
            out = out + np.einsum("k,nkt->nt", self.ck.W[m, :m], self.gap[who, :m])[:, None]
        return out


class Prosumer(VecEnv):
    """n copies of one prosumer, each at its own time of the program."""

    def __init__(self, world, rule, ck, i, v, n=32, spread=True, seed=0):
        obs = spaces.Box(-10, 10, (8 + 4 * T,), np.float32)
        super().__init__(n, obs, spaces.Box(-1, 1, (1,), np.float32))
        self.w, self.rule, self.ck, self.i, self.v = world, rule, ck, i, v
        self.D, self.meter, self.all = world.days, Meter(world, rule, ck, i, n), np.arange(n)
        self.on = ck.on[i]
        self.price = np.concatenate([v * self.on[:, None], np.zeros((1, T))]).ravel()
        block = np.minimum(np.arange(self.D) // ck.L + 1, ck.blocks - 1)
        self.coming = (v * self.on[:, None]).reshape(ck.blocks, ck.L, T).mean(1)[block]
        self.n = world.net[i]
        idle = self.n - realized(world, rule, ck, i, 0 * v, v)[0]
        self.idle = (v * idle + 0.5 * rule.c * idle ** 2) * self.on[:, None]
        ann = np.flatnonzero(~self.on)
        self.wait = np.array([min(ann[ann >= d], default=self.D) - d for d in range(self.D)]) / ck.L
        self.start = (self.all % ck.blocks) * ck.L if spread else 0 * self.all
        self.fresh = True
        self.seed(seed)

    def reset(self):
        n = self.num_envs
        self.t = self.start * T if self.fresh else 0 * self.all
        self.fresh = False
        self.b, self.wear = np.zeros((n, self.D, T)), np.zeros((n, self.D))
        self.level = np.full(n, self.w.s0[self.i])
        self.base = np.zeros((n, self.D + 1, T))
        for e in self.all:                                  # an idle battery before the start
            for m in range(self.t[e] // (T * self.ck.L) + 1):
                self._baseline(np.array([e]), m)
        return self._obs()

    def _baseline(self, who, m):
        u = self.n - self.w.frozen[self.i] + self.b[who]
        self.base[who, m * self.ck.L:(m + 1) * self.ck.L] = self.meter.block(who, m, u)

    def _obs(self):
        w, i, L = self.w, self.i, self.ck.L
        d, h = np.divmod(np.minimum(self.t, self.D * T - 1), T)
        roll = (h[:, None] + np.arange(T)) % T
        ahead = self.price[np.minimum(self.t[:, None] + np.arange(T), self.D * T)]
        gap = (self.n[d] - self.base[self.all, d]) * self.on[d][:, None]
        first = d // L * L
        shown = np.stack([(self.b[e, first[e]:d[e] + 1]).sum(0) for e in self.all]) / L
        cap = max(w.bat.cap[i], 1e-6)
        head = np.stack([np.sin(2 * np.pi * h / T), np.cos(2 * np.pi * h / T), self.level / cap,
                         (self.level - w.s0[i]) / cap, (d - first) / L, d / self.D, self.on[d] * 1.0,
                         np.minimum(self.wait[d], 2)], 1)
        take = lambda x: np.take_along_axis(x, roll, 1)
        return np.clip(np.concatenate([head, 5 * ahead, take(gap), 5 * take(self.coming[d]), take(shown)], 1),
                       -10, 10).astype(np.float32)

    def step_async(self, actions):
        self.a = np.clip(np.asarray(actions, float).reshape(-1), -1, 1)

    def step_wait(self):
        w, i, bat = self.w, self.i, self.w.bat
        d, h = np.divmod(self.t, T)
        up = np.minimum(np.maximum(self.a, 0) * bat.rate_c[i], (bat.cap[i] - self.level) / bat.eta_c[i])
        down = np.minimum(np.maximum(-self.a, 0) * bat.rate_d[i], self.level * bat.eta_d[i])
        x = up - down
        self.level = np.clip(self.level + up * bat.eta_c[i] - down / bat.eta_d[i], 0, bat.cap[i])
        self.b[self.all, d, h] = x
        self.wear[self.all, d] += np.abs(x) * bat.wear[i]
        z = self.n[d, h] + x - self.base[self.all, d, h]
        cost = P0 * x + np.abs(x) * bat.wear[i] - self.idle[d, h] \
            + self.on[d] * (self.v[d, h] * z + 0.5 * self.rule.c * z * z)
        self.t = self.t + 1
        end = self.t == self.D * T                          # missing energy is bought back
        cost += end * np.maximum(w.s0[i] - self.level, 0) * (P0 + bat.wear[i]) / bat.eta_c[i]
        new = (self.t % (T * self.ck.L) == 0) & ~end
        for m in np.unique(self.t[new] // (T * self.ck.L)):
            self._baseline(np.flatnonzero(new & (self.t == m * T * self.ck.L)), m)
        infos = [{} for _ in self.all]
        if end.any():
            last = self._obs()
            for e in np.flatnonzero(end):
                infos[e] = {"terminal_observation": last[e], "TimeLimit.truncated": False,
                            "b": self.b[e].copy(), "wear": self.wear[e].copy()}
                self.t[e], self.level[e] = 0, w.s0[i]
                self.b[e], self.wear[e] = 0, 0
            self._baseline(np.flatnonzero(end), 0)
        return self._obs(), -cost.astype(np.float32), end, infos

    def close(self):
        pass

    def seed(self, seed=None):
        self.rng = np.random.default_rng(seed)
        return [seed] * self.num_envs

    def get_attr(self, name, indices=None):
        return [getattr(self, name, None)] * self.num_envs

    def set_attr(self, name, value, indices=None):
        raise NotImplementedError

    def env_method(self, name, *args, indices=None, **kwargs):
        raise NotImplementedError

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * self.num_envs


class Daily(Prosumer):
    """One decision per day: the battery use of all 24 hours, as shares of the power limits."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.action_space = spaces.Box(-1, 1, (T,), np.float32)

    def step_async(self, actions):
        self.day = np.asarray(actions, float).reshape(self.num_envs, T)

    def step_wait(self):
        total = np.zeros(self.num_envs)
        for h in range(T):
            super().step_async(self.day[:, h])
            obs, reward, done, info = super().step_wait()
            total += reward
        return obs, total.astype(np.float32), done, info


def run(env, policy):
    """(b, wear) of one whole program under policy(obs) -> actions. env has one copy."""
    env.fresh, obs = False, env.reset()
    while True:
        env.step_async(policy(obs))
        obs, _, done, info = env.step_wait()
        if done[0]:
            return info[0]["b"], info[0]["wear"]


def train(setting, share, seed, name, who, gamma, steps, rl_seed=0, n=32):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    import torch
    torch.set_num_threads(1)
    world, L, v = market(setting, share, seed)
    rule = RULES[name]
    ck, i = Checks(world, rule, L), int(np.flatnonzero(world.bat.cap > 0)[who])
    folder = OUT / "ppo" / f"{setting}_{share}_{seed}_{name.replace(' ', '-')}_{who}_{gamma}_{rl_seed}"
    folder.mkdir(parents=True, exist_ok=True)
    env = Daily(world, rule, ck, i, v, n, seed=rl_seed)
    saved = folder / "model.zip"
    if saved.exists():                                      # continue after a stop
        vec = VecNormalize.load(str(folder / "norm.pkl"), env)
        model = PPO.load(saved, env=vec)
    else:
        vec = VecNormalize(env, norm_obs=False, gamma=gamma)
        model = PPO("MlpPolicy", vec, n_steps=world.days, batch_size=640, gamma=gamma, gae_lambda=0.98,
                    learning_rate=3e-4, seed=rl_seed, verbose=0,
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=-1.0))
    one = Daily(world, rule, ck, i, v, 1, spread=False)
    log = folder / "curve.jsonl"
    while model.num_timesteps < steps:
        model.learn(min(max(steps // 20, world.days * n), steps - model.num_timesteps), reset_num_timesteps=False)
        b, wear = run(one, lambda o: model.predict(o, deterministic=True)[0])
        with open(log, "a") as f:
            f.write(json.dumps(dict(steps=model.num_timesteps, **judge(world, rule, ck, i, v, b, wear, gamma))) + "\n")
        model.save(saved)
        vec.save(str(folder / "norm.pkl"))
    b, wear = run(one, lambda o: model.predict(o, deterministic=True)[0])
    out = dict(key=[setting, share, seed, name, who, gamma, rl_seed], steps=model.num_timesteps, i=i,
               learned=judge(world, rule, ck, i, v, b, wear, gamma))
    for k, g in (("planner", gamma), ("patient planner", 1.0)):     # free to carry energy between days
        out[k] = judge(world, rule, ck, i, v, *patient(world, rule, ck, i, v, g), gamma)
    (folder / "result.json").write_text(json.dumps(out))
    return out


def table():
    rows = [json.loads(f.read_text()) for f in sorted((OUT / "ppo").glob("*/result.json"))]
    lines = ["# Experiment B: learners", "", "Written by `learner.py --table`. Money in cu per day, averages over prosumers.", "",
             "| Setting | Share | Rule | Patience per day | Prosumers | Steps | Moved baseline pays: learner / planner of the same patience |"
             " Saving against an idle battery: learner / planner | Battery use (kWh): learner / planner |", "|---|---|---|---|---|---|---|---|---|"]
    for g in sorted({(*r["key"][:2], r["key"][3], r["key"][5], r["steps"]) for r in rows}, key=str):
        x = [r for r in rows if (*r["key"][:2], r["key"][3], r["key"][5], r["steps"]) == g]
        m = lambda who, k: np.mean([r[who][k] for r in x])
        lines.append(f"| {g[0]} | {g[1]} | {g[2]} | {g[3]} | {len(x)} | {g[4]:,} | {m('learned', 'pays'):+.2f} / {m('planner', 'pays'):+.2f} |"
                     f" {-m('learned', 'regret'):+.2f} / {-m('planner', 'regret'):+.2f} | {m('learned', 'used'):.1f} / {m('planner', 'used'):.1f} |")
    (OUT / "summary_learners.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="new")
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0, help="market")
    ap.add_argument("--rule", default="announced days", choices=list(RULES))
    ap.add_argument("--who", type=int, default=0, help="which of the prosumers with a battery")
    ap.add_argument("--gamma", type=float, default=0.99, help="patience: PPO's discount factor per day")
    ap.add_argument("--steps", type=int, default=1_000_000, help="days")
    ap.add_argument("--rl-seed", type=int, default=0)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        table()
    else:
        print(json.dumps(train(a.setting, a.share, a.seed, a.rule, a.who, a.gamma, a.steps, a.rl_seed), indent=1))


if __name__ == "__main__":
    main()
