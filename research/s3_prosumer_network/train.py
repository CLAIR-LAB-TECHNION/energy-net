"""
Which algorithm learns to play a prosumer best? (README.md)

    python -m research.s3_prosumer_network.train --algo td3 --gamma 0.999 --seed 0 --minutes 120       # cluster
    python -m research.s3_prosumer_network.train --table
    python -m research.s3_prosumer_network.train --algo ppo --minutes 2 --small                        # trial on the PC

All algorithms come from Stable-Baselines3 and sb3-contrib. They get the same markets, the same network size, the same
computing time on the same number of CPUs, and no help from computed plans. Every 10 minutes (--every) the policy is
tested without noise on the validation set, and at the end the best of these policies on the test set.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from research.s2_continuous_game.game import make
from research.s2_continuous_game.prosumers import T
from research.s3_prosumer_network import computed
from research.s3_prosumer_network.market import N, Market

RESULTS = Path(__file__).parent / "results"
ALGOS = ("ppo", "td3", "sac", "crossq")
GAMMAS = (0.99, 0.999, 0.9999)
NOISE = {"ppo": (0.20, 0.05), "td3": (0.20, 0.05)}          # random part of the decisions, at the start and at the end


def build(algo, env, gamma, seed):
    """The four algorithms with two layers of 256. Settings that differ from the library's defaults are written out."""
    from sb3_contrib import CrossQ
    from stable_baselines3 import PPO, SAC, TD3
    from stable_baselines3.common.noise import NormalActionNoise
    same = dict(gamma=gamma, seed=seed, device="cpu", verbose=0)
    if algo == "ppo":
        return PPO("MlpPolicy", env, n_steps=96, batch_size=4096, n_epochs=6, learning_rate=3e-4, gae_lambda=0.95,
                   target_kl=0.03, policy_kwargs=dict(net_arch=[256, 256], log_std_init=float(np.log(NOISE[algo][0]))), **same)
    off = dict(buffer_size=1_000_000, batch_size=512, learning_starts=10 * T * env.num_envs, train_freq=(1, "step"),
               gradient_steps=8, **same)
    if algo == "td3":
        return TD3("MlpPolicy", env, learning_rate=3e-4, policy_kwargs=dict(net_arch=[256, 256]),
                   action_noise=NormalActionNoise(np.zeros(1), NOISE[algo][0] * np.ones(1)), **off)
    if algo == "sac":
        return SAC("MlpPolicy", env, learning_rate=3e-4, policy_kwargs=dict(net_arch=[256, 256]), **off)
    return CrossQ("MlpPolicy", env, learning_rate=3e-4, policy_kwargs=dict(net_arch=[256, 256]), **off)


def quieter(model, size):
    """Sets the noise of TD3's decisions. The library keeps one copy of the noise for each environment."""
    for x in getattr(model.action_noise, "noises", [model.action_noise]):
        x._sigma = size * np.ones(1)


def play(model, tests, peak):
    """The policy without noise on a test set. Returns what was played (a Market)."""
    w = Market(0, peak, cases=[r["case"] for r in tests])
    for _ in range(w.days * T):
        w.play(model.predict(w.look(), deterministic=True)[0].reshape(-1))
    return w


def train(a, out):
    from stable_baselines3.common.callbacks import BaseCallback
    peak = make(0, N)[0].peak
    valid, tests = (computed.load(x) for x in (("small", "small") if a.small else ("val", "test")))
    env, start, log = Market(1000 + a.seed, peak, markets=a.markets, gamma=a.gamma), time.time(), []
    model = build(a.algo, env, a.gamma, a.seed)
    name = out / f"{a.algo}_{a.gamma}_{a.seed}"
    spent = [0.0]                                           # time of the tests does not count

    class Clock(BaseCallback):
        """Ends the training when the time is over, lowers the noise by a fixed schedule, tests the policy."""

        def _on_step(self):
            used = time.time() - start - spent[0]
            part = min(used / (60 * a.minutes), 1.0)
            if a.algo in NOISE:
                size = float(np.exp(np.log(NOISE[a.algo][0]) + part * np.log(NOISE[a.algo][1] / NOISE[a.algo][0])))
                if a.algo == "ppo":
                    if self.n_calls % 96 == 1:
                        with torch.no_grad():
                            self.model.policy.log_std.fill_(np.log(size))
                elif self.n_calls % 100 == 1:
                    quieter(self.model, size)
            if used > 60 * a.every * (len(log) + 1) or part >= 1:
                now = time.time()
                r = computed.compare(valid, play(self.model, valid, peak))
                r.update(minutes=used / 60, days=self.num_timesteps / T, noise=size if a.algo in NOISE else None)
                log.append(r)
                with open(f"{name}.curve.jsonl", "a") as f:
                    f.write(json.dumps(r) + "\n")
                if np.isfinite(r["more"]) and r["more"] <= min(x["more"] for x in log):
                    self.model.save(f"{name}_best.zip")
                print(a.algo, a.gamma, a.seed, {k: round(v, 3) for k, v in r.items() if v is not None}, flush=True)
                spent[0] += time.time() - now
            return part < 1

    Path(f"{name}.curve.jsonl").unlink(missing_ok=True)
    model.learn(10 ** 12, callback=Clock())
    best = type(model).load(f"{name}_best.zip", device="cpu")
    r = computed.compare(tests, play(best, tests, peak))
    r.update(algo=a.algo, gamma=a.gamma, seed=a.seed, minutes=a.minutes, days=log[-1]["days"],
             valid=min(x["more"] for x in log), still=float(np.mean([(x["still"]["cost"] - x["computed"]["cost"]).mean()
                                                                     for x in tests])))
    Path(f"{name}.json").write_text(json.dumps(r))
    print("test", {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)


def table(out):
    rows = [json.loads(f.read_text()) for f in sorted(out.glob("*.json"))]
    lines = ["# Four algorithms learn to play a prosumer", "", "Written by `train.py --table`. Test set: new tariffs, prosumers, "
             "weather. Money per battery owner and day, mean over the training seeds (worst seed in brackets).", ""]
    if rows:
        lines += [f"An idle battery costs {rows[0]['still']:.2f} more than the computed plan. Conditions of STAGE2.md, number 5: "
                  "(a) at most 0.10 more than the computed plan, (b) at most 0.03 error in the order of tariffs.", ""]
    lines += ["| Algorithm | Discount | Seeds | (a) more than the computed plan | Share of its savings | Worst market | "
              "(b) error in the order of tariffs | Simulated days, millions |", "|---|---|---|---|---|---|---|---|"]
    groups = {}
    for r in rows:
        groups.setdefault((r["algo"], r["gamma"]), []).append(r)
    for (algo, gamma), g in sorted(groups.items(), key=lambda x: np.mean([r["more"] for r in x[1]])):
        f = lambda k: np.mean([r[k] for r in g])
        lines.append(f"| {algo.upper()} | {gamma} | {len(g)} | {f('more'):.3f} ({max(r['more'] for r in g):.3f}) | {100 * f('share'):.0f}% | "
                     f"{f('worst'):.3f} | {f('order'):.3f} ({max(r['order'] for r in g):.3f}) | {f('days') / 1e6:.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=ALGOS, default="ppo")
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--every", type=float, default=10, help="minutes between two tests")
    ap.add_argument("--markets", type=int, default=8)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    out = RESULTS / ("trial" if a.small else "compare")
    out.mkdir(parents=True, exist_ok=True)
    if a.table:
        text = table(out)
        (RESULTS / f"{out.name}.md").write_text(text, encoding="utf-8")
        print(text)
        return
    if (out / f"{a.algo}_{a.gamma}_{a.seed}.json").exists():
        print("finished before, nothing to do")
        return
    torch.set_num_threads(a.threads)
    train(a, out)


if __name__ == "__main__":
    main()
