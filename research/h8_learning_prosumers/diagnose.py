"""
Experiment C (README.md): why do learners save so little under the combined rule? No training.

    python -m research.h8_learning_prosumers.diagnose --ceiling --workers 4    # C1
    python -m research.h8_learning_prosumers.diagnose --noise --workers 4      # C2
    python -m research.h8_learning_prosumers.diagnose --table

C1, a fair ceiling. Three planners with exact optimization and different knowledge:
    foresight  knows all prices and net loads of the program (planner.patient)
    seen       knows today, its own past, the mean prices of the next block (the learner sees them
               too) and the rule. It replans every day and expects later days to look like that
    today      plans every day on its own and ignores later baselines (h7 one_day)
C2, the price of exploring. The trained policy, the foresight planner and an idle battery, each with
the random actions that PPO adds while it trains.

One line per case in results/ceiling*.jsonl and results/noise*.jsonl. A rerun skips those that exist.
"""

import argparse
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic.core import P0, T
from research.h7_checked_days.model import Checks, one_day
from research.h8_learning_prosumers.learner import Daily
from research.h8_learning_prosumers.patience import OUT, RULES, judge, market
from research.h8_learning_prosumers.planner import CUT, patient, window

AHEAD = 40                                                  # days that ``seen`` looks ahead
START = float(np.exp(-1.0))                                 # PPO's first noise (learner.py)


def account(world, rule, ck, i, v, b, wear):
    """judge(), with the energy that is missing at the end bought back, as in the learner's reward."""
    bat, r = world.bat, judge(world, rule, ck, i, v, b, wear)
    left = (np.maximum(b, 0) * bat.eta_c[i] - np.maximum(-b, 0) / bat.eta_d[i]).sum()
    refill = max(-left, 0.0) * (P0 + bat.wear[i]) / bat.eta_c[i] / world.days
    return dict(saving=-r["regret"] - refill, pays=r["pays"], real=r["real"], used=r["used"])


def empty(world, i, b):
    """Share of the hours that end with less than 1% of the battery's energy."""
    x = np.maximum(b, 0) * world.bat.eta_c[i] - np.maximum(-b, 0) / world.bat.eta_d[i]
    return float((world.s0[i] + np.cumsum(x) < 0.01 * world.bat.cap[i]).mean())


# ------------------------------------------------------------------ C1

def coming(ck, i, v):
    """[days, T] mean price difference on the program days of the next block (as the learner sees it)."""
    on = ck.on[i][:, None]
    sums = (v * on).reshape(ck.blocks, ck.L, T).sum(1) / on.reshape(ck.blocks, ck.L).sum(1)[:, None]
    return sums[np.minimum(np.arange(len(v)) // ck.L + 1, ck.blocks - 1)]


def seen(world, rule, ck, i, v, gamma, ahead=AHEAD):
    """(b, wear) of a planner that replans every day with what is known on that day. For later days it
    expects the mean price of the next block, and the mean surprise (net load minus first estimate)
    of the days so far. The weather of later days hardly matters, because it moves the net load and
    the baseline together."""
    D, bat = world.days, world.bat
    if gamma < 1:
        ahead = min(ahead, max(int(np.ceil(np.log(CUT) / np.log(gamma))), 2))
    surprise, later_v = world.net[i] - world.frozen[i], coming(ck, i, v)
    guess = copy.copy(world)
    b, wear, level = np.zeros((D, T)), np.zeros(D), float(world.s0[i])
    for d in range(D):
        last = min(d + ahead, D)
        guess.net, u = world.net.copy(), v.copy()
        guess.net[i, d + 1:] = world.frozen[i, d + 1:] + surprise[:d + 1].mean(0)
        u[d + 1:] = later_v[d]
        ch, dis = window(guess, rule, ck, i, u, b, d, last, level, gamma, end=world.s0[i])
        b[d], wear[d] = ch[0] - dis[0], (ch[0] + dis[0]).sum() * bat.wear[i]
        level = float(np.clip(level + (ch[0] * bat.eta_c[i] - dis[0] / bat.eta_d[i]).sum(), 0, bat.cap[i]))
    return b, wear


PLANNERS = {
    "foresight": patient,
    "seen": seen,
    "today": lambda world, rule, ck, i, v, gamma: one_day(world, rule, ck, i, v),
}


def ceiling(key):
    setting, share, seed, name, who, gamma, kind = key
    world, L, v = market(setting, share, seed)
    rule = RULES[name]
    ck, i = Checks(world, rule, L), int(np.flatnonzero(world.bat.cap > 0)[who])
    return dict(key=list(key), **account(world, rule, ck, i, v, *PLANNERS[kind](world, rule, ck, i, v, gamma)))


# ------------------------------------------------------------------ C2

def shares(world, i, b):
    """The schedule b [days, T] as actions: shares of the power limits."""
    return np.where(b > 0, b / world.bat.rate_c[i], b / world.bat.rate_d[i])


def rollout(env, mean, sigma, seed=0):
    """[(b, wear)] of one program per copy of env (made with spread=False). mean(obs, day) -> actions
    [copies, T], sigma: standard deviation of the noise that is added before clipping, as in PPO."""
    rng = np.random.default_rng(seed)
    env.fresh, obs, d = False, env.reset(), 0
    while True:
        a = mean(obs, d)
        env.step_async(a + sigma * rng.standard_normal(a.shape))
        obs, _, done, info = env.step_wait()
        d += 1
        if done.all():
            return [(x["b"], x["wear"]) for x in info]


def noise(key, copies=32):
    """One trained policy, by the name of its folder in results/ppo."""
    import torch
    from stable_baselines3 import PPO
    torch.set_num_threads(1)
    folder = OUT / "ppo" / key
    setting, share, seed, name, who, gamma, _ = json.loads((folder / "result.json").read_text())["key"]
    world, L, v = market(setting, share, seed)
    rule = RULES[name]
    ck, i = Checks(world, rule, L), int(np.flatnonzero(world.bat.cap > 0)[who])
    policy = PPO.load(folder / "model.zip", device="cpu").policy
    own = policy.log_std.exp().detach().numpy()

    def learned(obs, d):
        with torch.no_grad():
            return policy.get_distribution(torch.as_tensor(obs)).distribution.mean.numpy().astype(float)

    plan = shares(world, i, patient(world, rule, ck, i, v, gamma)[0])
    means = {"learner": learned, "planner": lambda obs, d: np.tile(plan[d], (len(obs), 1)),
             "idle": lambda obs, d: np.zeros((len(obs), T))}
    rows = []
    for who_acts, mean in means.items():
        for label, sigma in (("none", 0.0), ("trained", own), ("start", START)):
            env = Daily(world, rule, ck, i, v, copies if label != "none" else 1, spread=False)
            x = [dict(account(world, rule, ck, i, v, *y), empty=empty(world, i, y[0])) for y in rollout(env, mean, sigma)]
            rows.append(dict(policy=who_acts, noise=label, sigma=float(np.mean(sigma)),
                             sd=float(np.std([r["saving"] for r in x])),
                             **{k: float(np.mean([r[k] for r in x])) for k in x[0]}))
    return dict(key=key, setting=setting, share=share, seed=seed, rule=name, who=who, gamma=gamma, rows=rows)


# ------------------------------------------------------------------ files

def load(pattern):
    res = {}
    for f in sorted(OUT.glob(pattern)):
        for x in f.read_text().splitlines():
            if x.startswith("{") and x.endswith("}"):       # a killed run may leave half a line
                r = json.loads(x)
                res[tuple(r["key"]) if isinstance(r["key"], list) else r["key"]] = r
    return res


def compute(what, todo, file, workers):
    print(len(todo), "cases", flush=True)
    with ProcessPoolExecutor(workers) as pool, open(OUT / file, "a") as f:
        for job in as_completed([pool.submit(what, k) for k in todo]):
            f.write(json.dumps(job.result()) + "\n")
            f.flush()


def table():
    lines = ["# Experiment C: why learners save so little", "", "Written by `diagnose.py --table`. Saving against an idle battery"
             " in cu per day, averages over prosumers. Missing energy at the end is bought back.", ""]
    ceil, noisy = load("ceiling*.jsonl"), load("noise*.jsonl")
    learned = {}                                            # prosumer -> saving of its trained policies
    for r in noisy.values():
        k = (r["setting"], r["share"], r["seed"], r["rule"], r["who"], r["gamma"])
        learned.setdefault(k, []).append(next(x["saving"] for x in r["rows"] if (x["policy"], x["noise"]) == ("learner", "none")))
    if ceil:
        lines += ["## C1: a fair ceiling", "", "Only prosumers for which all three planners are done. The learner's columns use"
                  " those that also have a trained policy.", "",
                  "| Setting | Share | Rule | Patience | Prosumers | Foresight | Seen | Today | Seen / foresight | Today / foresight |"
                  " With a policy | Learner | Learner / seen | Learner / today |", "|---|" + "---|" * 13]
    for g in sorted({(*k[:2], k[3], k[5]) for k in ceil}):
        who = sorted({(k[2], k[4]) for k in ceil if (*k[:2], k[3], k[5]) == g})
        full = lambda s, w: (g[0], g[1], s, g[2], w, g[3])
        who = [x for x in who if all((*full(*x), n) in ceil for n in PLANNERS)]
        if not who:
            continue
        mean = lambda n, some: np.mean([ceil[(*full(*x), n)]["saving"] for x in some])
        f, s, t = (mean(n, who) for n in PLANNERS)
        both = [x for x in who if full(*x) in learned]
        row = f"| {g[0]} | {g[1]} | {g[2]} | {g[3]} | {len(who)} | {f:.3f} | {s:.3f} | {t:.3f} | {s / f:.0%} | {t / f:.0%} | {len(both)} |"
        if both:
            x = np.mean([np.mean(learned[full(*x)]) for x in both])
            row += f" {x:.3f} | {x / mean('seen', both):.0%} | {x / mean('today', both):.0%} |"
        else:
            row += " | | |"
        lines.append(row)
    if noisy:
        lines += ["", "## C2: the price of exploring", "", "*Trained* is the noise of the policy after training, *start* the"
                  f" noise with which PPO begins ({START:.2f} of the power limit). *Spread* is the standard deviation of the saving"
                  " between repetitions of the same program, caused by the noise alone.", "",
                  "| Rule | Patience | Policies | Who acts | Saving without noise | Trained noise | Start noise | Spread, trained | Spread, start |"
                  " Battery empty without noise (hours) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for g in sorted({(r["rule"], r["gamma"]) for r in noisy.values()}):
        rs = [r for r in noisy.values() if (r["rule"], r["gamma"]) == g]
        for p in ("learner", "planner", "idle"):
            m = lambda n, k: np.mean([x[k] for r in rs for x in r["rows"] if (x["policy"], x["noise"]) == (p, n)])
            lines.append(f"| {g[0]} | {g[1]} | {len(rs)} | {p} | {m('none', 'saving'):+.3f} | {m('trained', 'saving'):+.3f} |"
                         f" {m('start', 'saving'):+.3f} | {m('trained', 'sd'):.3f} | {m('start', 'sd'):.3f} |"
                         f" {m('none', 'empty'):.0%} |")
    (OUT / "summary_diagnose.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ceiling", action="store_true", help="experiment C1")
    ap.add_argument("--noise", action="store_true", help="experiment C2, for all policies in results/ppo")
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--setting", default="new")
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--seeds", nargs="+", type=int, default=[1], help="markets")
    ap.add_argument("--rules", nargs="+", default=["combined", "announced days"], choices=list(RULES))
    ap.add_argument("--who", nargs="+", type=int, default=list(range(6)), help="which of the prosumers with a battery")
    ap.add_argument("--gammas", nargs="+", type=float, default=[0.99, 0.3], help="patience per day")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="added to the file name, for runs at the same time")
    a = ap.parse_args()
    if not (a.ceiling or a.noise or a.table):
        ap.error("choose --ceiling, --noise or --table")
    if a.ceiling:
        done = load("ceiling*.jsonl")
        for s in a.seeds:
            market(a.setting, a.share, s)                   # prices first, each once
        todo = [k for s in a.seeds for r in a.rules for w in a.who for g in a.gammas for n in PLANNERS
                if (k := (a.setting, a.share, s, r, w, g, n)) not in done]
        compute(ceiling, todo, f"ceiling{a.tag}.jsonl", a.workers)
    if a.noise:
        done = load("noise*.jsonl")
        todo = [f.parent.name for f in sorted((OUT / "ppo").glob("*/result.json")) if f.parent.name not in done]
        compute(noise, todo, f"noise{a.tag}.jsonl", a.workers)
    table()


if __name__ == "__main__":
    main()
