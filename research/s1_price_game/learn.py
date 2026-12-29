"""
RL for the ISO (README.md): one policy, trained on many populations against exact best responses.

    python -m research.s1_price_game.learn --seed 0 --steps 200000 --envs 24       # cluster
    python -m research.s1_price_game.learn --seed 0 --steps 600 --envs 5 --quick   # smoke test

One episode follows Gerstgrasser and Parkes (2023): the ISO fixes its whole policy, all prosumers compute
their best response to it, and only then the reward is paid. So an episode is one decision.
    sees     public facts about the population: consumption, registered panels, share of new prosumers
    chooses  13 changes of the prices of a tariff designed for a typical population (iso.price_changes),
             and the flat discount
    reward   ISO profit above today's (NIS per prosumer and day), minus a penalty for unserved energy
             above today's
The learned policy is compared with that fixed tariff and with a new design for every population.
"""

import argparse
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np

from research.s1_price_game import iso
from research.s1_price_game.game import draw, make
from research.s1_price_game.run import C

OUT = Path(__file__).parent / "results" / "ppo"
DAYS, SIZE, FEE = 600, 0.15, 1.0        # days per episode, scale of the price changes, of the discount
PENALTY = 200.0                         # NIS per kWh of additional unserved energy (20 times its cost)


class Leader(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, seed, pol, rank=0, n=20):
        self.mkt, self.first = make(seed, n)
        self.pol, self.n = pol, n
        self.rng = np.random.default_rng([seed, 500 + rank])
        self.observation_space = gym.spaces.Box(-10, 10, (3,), np.float32)
        self.action_space = gym.spaces.Box(-1, 1, (14,), np.float32)

    def facts(self, p):
        q = self.first
        return np.array([p.load.sum() / q.load.sum() - 1, p.kw.sum() / max(q.kw.sum(), 1) - 1,
                         p.ev.sum() / p.load.sum()], np.float32)

    def population(self):
        p = draw(self.rng, self.n)
        cars = self.rng.random(self.n) < self.rng.uniform(0, 0.5)
        return p.__class__(p.load, p.shape, p.kw, p.cap, np.where(cars, 10, 0), p.payer)

    def tariff(self, x):
        return iso.price_changes(self.pol, SIZE * x[:13], self.pol.menu[0][1] + FEE * x[13])

    def judge(self, p, pol, mkt):
        ref = iso.today(mkt, p)
        r = iso.evaluate(mkt, p, pol, ref)
        more = max(r["supply"]["eue"] - ref["supply"]["eue"], 0.0) / self.n
        return (r["profit"] - ref["profit"]) / self.n, more, float(r["saving"].mean())

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.p = self.population()
        return self.facts(self.p), {}

    def step(self, action):
        mkt = self.mkt.path(int(self.rng.integers(1 << 30)), DAYS)
        profit, more, _ = self.judge(self.p, self.tariff(np.asarray(action)), mkt)
        return self.facts(self.p), float(profit - PENALTY * more), True, False, {"profit": profit}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=200_000)
    ap.add_argument("--envs", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tests", type=int, default=20)
    a = ap.parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import SubprocVecEnv
    OUT.mkdir(parents=True, exist_ok=True)
    start = time.time()
    mkt, p = make(a.seed)
    short, long = mkt.path(100 + a.seed, 120), mkt.path(300 + a.seed, 1500)
    pol = iso.design(short, long, iso.typical(p, a.seed), (C,))
    env = SubprocVecEnv([(lambda k=k: Leader(a.seed, pol, k)) for k in range(a.envs)])
    steps = max(120 // a.envs, 2) if a.quick else 512 // a.envs
    model = PPO("MlpPolicy", env, n_steps=steps, batch_size=max(steps * a.envs // 4, 2), n_epochs=10,
                gamma=1.0, gae_lambda=1.0, learning_rate=3e-4, ent_coef=0.0, seed=a.seed, device="cpu",
                policy_kwargs=dict(log_std_init=-1.5, net_arch=[64, 64]))
    model.learn(a.steps)
    env.close()
    one = Leader(a.seed, pol, rank=10_000)
    rows, test = [], one.mkt.path(400 + a.seed, 1500)
    for k in range(3 if a.quick else a.tests):
        q = one.population()
        action, _ = model.predict(one.facts(q), deterministic=True)
        new = iso.design(short, long, iso.typical(q, k), (C,))
        rows.append({name: one.judge(q, x, test) for name, x in
                     (("fixed", pol), ("learned", one.tariff(np.clip(action, -1, 1))), ("designed", new))})
    mean = {k: np.round(np.mean([r[k] for r in rows], 0), 4).tolist() for k in rows[0]}
    print("profit, more unserved energy, prosumers save:", mean, "seconds", round(time.time() - start))
    if not a.quick:
        model.save(OUT / f"seed{a.seed}")
        (OUT / f"seed{a.seed}.json").write_text(json.dumps(dict(steps=a.steps, mean=mean, rows=rows)))


if __name__ == "__main__":
    main()
