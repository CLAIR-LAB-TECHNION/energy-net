"""
Experiment D (README.md): does less noise repair the training, and does a start from a planner help?

    python -m research.h8_learning_prosumers.bootstrap --noise low --start planner --who 0
    python -m research.h8_learning_prosumers.bootstrap --table

Four variants of the learner of experiment B, everything else equal:
    noise   high = PPO begins with a standard deviation of 0.37 of the power limit, as in learner.py
            low  = 0.05. PPO may change both while it trains
    start   scratch = random network, as in learner.py
            planner = the network first imitates the day-by-day planner. This planner ignores later
            baselines, so it does not show the learner that readings move them. The critic then
            learns for WARM rollouts before PPO may change the policy
Two changes against learner.py, found on market 0 and not on the market we report: the learning rate
is in proportion to the first noise (with 0.05 and the old rate, the first update destroyed a good
policy), and PPO stops an update that changes the policy too much (KL, in all four variants).
"""

import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic.core import T
from research.h7_checked_days.model import Checks, _battery, _bill
from research.h8_learning_prosumers.diagnose import START, account, empty, load, rollout, shares
from research.h8_learning_prosumers.learner import Daily
from research.h8_learning_prosumers.patience import OUT, RULES, market
from research.n0_prosumer_model.qp import QP

NOISE = {"high": START, "low": 0.05}
STARTS = ("scratch", "planner")
WARM = 10                                                   # rollouts in which only the critic learns
RATE = 3e-4                                                 # learning rate of learner.py, for high noise
KL = 0.02                                                   # PPO stops an update that changes the policy more


def day_plan(env):
    """[copies, T] actions of the day-by-day planner in the present state of env: the cheapest day
    that ends with at least the energy of the start of the program. Idle on measuring days."""
    w, i, d = env.w, env.i, env.t // T
    b = np.zeros((env.num_envs, T))
    for e in range(env.num_envs):
        if env.on[d[e]]:
            qp = QP()
            ch, dis = _battery(qp, w, i, 1, env.level[e], False, end=w.s0[i])
            z = qp.var(T)
            qp.eq([(z, 1.0), (ch[0], -1.0), (dis[0], 1.0)], env.n[d[e]] - env.base[e, d[e]])
            _bill(qp, env.rule, z, env.v[d[e]])
            x = qp.solve(1e-7).x
            b[e] = x[ch[0]] - x[dis[0]]
    return shares(w, i, b)


def lessons(make, passes=2, copies=32, seed=0):
    """(observations, planner's actions). The copies act with different noise, from none to high, so
    that the policy also learns what to do after a mistake."""
    obs, act = [], []
    env = make(copies)

    def mean(o, d):
        a = day_plan(env)
        obs.append(o.copy())
        act.append(a)
        return a

    for k in range(passes):
        rollout(env, mean, np.linspace(0, START, copies)[:, None], seed=[seed, k])
    return np.concatenate(obs), np.concatenate(act)


def imitate(policy, obs, act, epochs=300, seed=0):
    """Fit the mean of the policy to the planner's actions. Returns the mean squared error."""
    import torch
    actor = [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]
    opt, rng = torch.optim.Adam(actor, 1e-3), np.random.default_rng(seed)
    x, y = (torch.as_tensor(a, dtype=torch.float32) for a in (obs, act))
    for _ in range(epochs):
        for k in np.array_split(rng.permutation(len(x)), max(len(x) // 640, 1)):
            loss = ((policy.get_distribution(x[k]).distribution.mean - y[k]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return float(loss.detach())


def actor_learns(policy, yes):
    for p in (*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters(), policy.log_std):
        p.requires_grad_(yes)


def train(setting, share, seed, name, who, gamma, noise, start, rl_seed, steps, out=OUT / "bootstrap", n=32):
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import VecNormalize
    torch.set_num_threads(1)
    world, L, v = market(setting, share, seed)
    rule = RULES[name]
    ck, i = Checks(world, rule, L), int(np.flatnonzero(world.bat.cap > 0)[who])
    key = [setting, share, seed, name, who, gamma, noise, start, rl_seed]
    folder = out / "_".join(map(str, key)).replace(" ", "-")
    folder.mkdir(parents=True, exist_ok=True)
    make = lambda copies: Daily(world, rule, ck, i, v, copies, spread=False)
    env, roll = Daily(world, rule, ck, i, v, n, seed=rl_seed), world.days * n

    def mean(obs, d):
        with torch.no_grad():
            return model.policy.get_distribution(torch.as_tensor(obs)).distribution.mean.numpy().astype(float)

    def test(sigma, copies):
        x = [dict(account(world, rule, ck, i, v, *y), empty=empty(world, i, y[0]))
             for y in rollout(make(copies), mean, sigma)]
        return {k: float(np.mean([r[k] for r in x])) for k in x[0]}

    def save():
        """The curve, then the model. Files are replaced in one step, so a stop leaves no half file."""
        own = model.policy.log_std.exp().detach().numpy()
        with open(folder / "curve.jsonl", "a") as f:
            f.write(json.dumps(dict(steps=model.num_timesteps, sigma=float(own.mean()), **test(0.0, 1))) + "\n")
        vec.save(str(folder / "norm.tmp"))
        model.save(folder / "model.tmp.zip")
        os.replace(folder / "norm.tmp", folder / "norm.pkl")
        os.replace(folder / "model.tmp.zip", folder / "model.zip")
        return own

    if (folder / "model.zip").exists():                     # continue after a stop
        vec = VecNormalize.load(str(folder / "norm.pkl"), env)
        model = PPO.load(folder / "model.zip", env=vec, device="cpu")
    else:
        vec = VecNormalize(env, norm_obs=False, gamma=gamma)
        model = PPO("MlpPolicy", vec, n_steps=world.days, batch_size=640, gamma=gamma, gae_lambda=0.98,
                    learning_rate=RATE, target_kl=KL, seed=rl_seed, verbose=0, device="cpu",
                    policy_kwargs=dict(net_arch=[128, 128], log_std_init=float(np.log(NOISE[noise]))))
        if start == "planner":
            print("imitation error", imitate(model.policy, *lessons(make, seed=rl_seed), seed=rl_seed), flush=True)
        save()
    rate = RATE * NOISE[noise] / START                      # steps in proportion to the noise
    warm = WARM * roll if start == "planner" else 0
    while model.num_timesteps < steps:
        left = steps - model.num_timesteps
        cold = model.num_timesteps < warm
        actor_learns(model.policy, not cold)
        model.lr_schedule = lambda _, r=RATE if cold else rate: r
        model.learn(min(warm - model.num_timesteps if cold else max(steps // 40, roll), left), reset_num_timesteps=False)
        actor_learns(model.policy, True)
        save()
    own = model.policy.log_std.exp().detach().numpy()
    res = dict(key=key, steps=model.num_timesteps, i=i, sigma=float(own.mean()), learned=test(0.0, 1), noisy=test(own, 32))
    (folder / "result.json").write_text(json.dumps(res))
    return res


def table():
    rows = [json.loads(f.read_text()) for f in sorted((OUT / "bootstrap").glob("*/result.json"))]
    ceil = load("ceiling*.jsonl")                           # experiment C1, for the same prosumers
    lines = ["# Experiment D: less noise, and a start from a planner", "", "Written by `bootstrap.py --table`. Saving against an idle"
             " battery in cu per day, without noise if nothing else is said. Mean over prosumers and training seeds. *Lowest /"
             " highest seed*: mean over the prosumers for one training seed.", ""]
    for g in sorted({(*r["key"][:2], r["key"][3], r["key"][5], r["steps"]) for r in rows}, key=str):
        mine = [r for r in rows if (*r["key"][:2], r["key"][3], r["key"][5], r["steps"]) == g]
        lines += [f"## {g[2]}, patience {g[3]}, {g[0]}, share {g[1]}, {g[4]:,} days", ""]
        who = sorted({(r["key"][2], r["key"][4]) for r in mine})
        bar = lambda kind: [ceil.get((g[0], g[1], s, g[2], w, g[3], kind), {}).get("saving", np.nan) for s, w in who]
        lines += ["Planners for the same prosumers: " + ", ".join(f"{k} {np.mean(bar(k)):.3f}" for k in ("foresight", "seen", "today")) + ".", "",
                  "| Noise | Start | Policies | Saving at the start | Saving | Lowest / highest seed | Share of *seen* | With its own noise |"
                  " Noise after training | Moved baseline earns | Battery use (kWh) | Battery empty (hours) |", "|---|" + "---|" * 11]
        for noise in NOISE:
            for start in STARTS:
                x = [r for r in mine if r["key"][6:8] == [noise, start]]
                if not x:
                    continue
                m = lambda k, part="learned": np.mean([r[part][k] for r in x])
                first = [json.loads((OUT / "bootstrap" / "_".join(map(str, r["key"])).replace(" ", "-") / "curve.jsonl")
                                    .read_text().splitlines()[0])["saving"] for r in x]
                seeds = [np.mean([r["learned"]["saving"] for r in x if r["key"][8] == s]) for s in sorted({r["key"][8] for r in x})]
                seen = np.mean([ceil.get((*r["key"][:6], "seen"), {}).get("saving", np.nan) for r in x])
                lines.append(f"| {noise} | {start} | {len(x)} | {np.mean(first):.3f} | {m('saving'):.3f} | {min(seeds):.3f} / {max(seeds):.3f} |"
                             f" {m('saving') / seen:.0%} | {m('saving', 'noisy'):+.3f} | {np.mean([r['sigma'] for r in x]):.3f} |"
                             f" {m('pays'):+.3f} | {m('used'):.1f} | {m('empty'):.0%} |")
        lines.append("")
    (OUT / "summary_bootstrap.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", default="new")
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=1, help="market")
    ap.add_argument("--rule", default="combined", choices=list(RULES))
    ap.add_argument("--who", type=int, default=0, help="which of the prosumers with a battery")
    ap.add_argument("--gamma", type=float, default=0.99, help="patience per day")
    ap.add_argument("--noise", default="low", choices=list(NOISE))
    ap.add_argument("--start", default="planner", choices=STARTS)
    ap.add_argument("--rl-seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=2_000_000, help="days")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        table()
    else:
        print(json.dumps(train(a.setting, a.share, a.seed, a.rule, a.who, a.gamma, a.noise, a.start, a.rl_seed, a.steps), indent=1))


if __name__ == "__main__":
    main()
