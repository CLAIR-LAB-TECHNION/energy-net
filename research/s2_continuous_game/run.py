"""
Experiment 1, a fixed population (README.md): which parts of the tariff matter, and how close to the best is
each side?

    python -m research.s2_continuous_game.run --n 1000 --seed 0 --years 100          # all methods, one market
    python -m research.s2_continuous_game.run --n 10000 --seed 0 --years 100 --methods "our tariff"
    python -m research.s2_continuous_game.run --table

Threads: NUMBA_NUM_THREADS. The ISO designs with typical batteries on its own random years, and is judged with
the real batteries on other years. Finished cases are kept.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from research.s2_continuous_game import iso
from research.s2_continuous_game.game import (C0, GAP_MIN, WEAR, RESERVE, SPARE, U, UNSERVED, VOLL, X, Policy,
                                              crowd, demand, expected_supply, hats, make, measured_supply, memory,
                                              net_mean)
from research.s2_continuous_game.planner import best_plan
from research.s2_continuous_game.prosumers import T

OUT = Path(__file__).parent / "results"


def marginal(mkt, short, know, long, p, rounds=15, wide=0.03, everybody=False):
    """Price = marginal cost of supply at the load that this price causes, with the same quadratic penalty. The
    jumps between 0, the cost of reserves and of unserved energy are smoothed over +-3% of the peak. Loads are
    averaged over the rounds. everybody: all prosumers have to take part, without a fee."""
    ref = iso.base(mkt, p, know)
    use, mem = ref["use"].sum(0), memory(p)
    for k in range(rounds):
        trade = net_mean(p)[:, :, None] + use
        plan = expected_supply(mkt, trade)["plan"]
        gap = trade + (mkt.others[:, None] - mkt.utility[:, None] * X - plan)[:, :, None] + mkt.shock(U)
        above = lambda edge: np.clip((gap - edge) / (2 * wide * mkt.peak) + 0.5, 0, 1)
        lam = RESERVE * above(0.0) + (VOLL - RESERVE) * above(SPARE * mkt.fleet)
        new = crowd(mkt, p, Policy(lam, lam - GAP_MIN, C0), mem, rounds=1, damp=0.3, path=False)["use"].sum(0)
        use = use + (new - use) * 2 / (k + 3)
    pol = Policy(lam, lam - GAP_MIN, C0, forced=everybody)
    ans = crowd(know, p, pol, mem)
    if everybody:
        return iso.secure(mkt, long, p, pol, mem, ref, np.ones(p.n, bool))
    pol, join, _ = iso.fee(mkt, p, pol, ref, ans)
    return iso.secure(mkt, long, p, pol, mem, ref, join)


def ours(**kw):
    return lambda mkt, short, know, long, p: iso.design(mkt, short, know, long, p, **kw)


METHODS = {                             # every tariff has the quadratic penalty
    "our tariff": ours(),
    "our tariff without a fee": ours(fees=False),
    "same average price on every day": ours(level=True),
    "price = marginal cost": marginal,
    "smallest gap": ours(gaps=(GAP_MIN,)),
    "without the rising weight": ours(safe=False),
    "ISO knows the batteries": ours(),
    "ISO knows the size of panels": ours(),
    "battery wear 0.15": ours(),
    "price = marginal cost, everybody": lambda *a: marginal(*a, everybody=True),
}


def case(seed, n, years, name):
    start = time.time()
    wear = 0.15 if "0.15" in name else WEAR
    mkt, p = make(seed, n, wear=wear)
    if name == "ISO knows the size of panels":
        mkt = replace(mkt, panels="size")
    short, know = mkt.path(100 + seed, 120), mkt.path(200 + seed, 3 * 365)
    long, test = mkt.path(300 + seed, years * 365), mkt.path(400 + seed, years * 365)
    ref, key = (iso.base(mkt, p, know), iso.base(mkt, p, test)), [seed, n, years, name]
    if name.startswith("bounds"):
        q, near = best_plan(mkt, p, short), iso.base(mkt, p, short)
        cost = lambda r: r["measured"]["cost"] + r["wear"].sum()
        g, worn = q["control"](test)
        total, mean = g + hats(test.xs, X) @ net_mean(p).T, net_mean(p)[:, :, None] + q["use"]
        w = iso.weight(mkt, mean, UNSERVED * demand(mkt, p), test, total)
        s = measured_supply(test, total, expected_supply(mkt, mean, w)["plan"])
        return dict(key=key, planner=(cost(ref[1]) - s["cost"] - worn) / n, bound=(cost(near) - q["bound"]) / n,
                    eue=s["eue"] / demand(mkt, p), seconds=time.time() - start)
    belief = p if name == "ISO knows the batteries" else iso.typical(p, seed)
    pol = METHODS[name](mkt, short, know, long, belief)
    built = time.time() - start
    out, _ = iso.judge(know, test, p, pol, ref)
    np.savez_compressed(OUT / f"tariff_{seed}_{n}_{name.replace(' ', '_')}.npz", lam=pol.lam, mu=pol.mu, c=pol.c,
                        m=pol.m, guard=pol.guard)
    return dict(key=key, seconds=time.time() - start, design_seconds=built, **out)


def table(rows):
    lines = []
    for n, years in sorted({(r["key"][1], r["key"][2]) for r in rows}):
        here = [r for r in rows if (r["key"][1], r["key"][2]) == (n, years)]
        get = lambda name: {r["key"][0]: r for r in here if r["key"][3] == name}
        bound, seeds = get("bounds"), sorted(get("bounds"))
        if not seeds:
            continue
        mean = lambda b, k: np.mean([b[s][k] for s in seeds])
        lines += [f"## {n} prosumers, {len(seeds)} markets, judged on {years} years", "",
                  "Per prosumer and day, compared with the base tariff (fixed prices with the same quadratic penalty). "
                  f"A planner that controls all batteries without knowing the future makes the grid cheaper by "
                  f"{mean(bound, 'planner'):.2f}. Nobody can reach more than {mean(bound, 'bound'):.2f}.", "",
                  "| Tariff | ISO earns more | Prosumers save | Grid cheaper by | of the planner | ISO at most this far "
                  "from its best | Pay more | Take part | Fee per day | Gap | Unserved energy (limit 0.0020%) | Worst market "
                  "| Imitated panels, kW | Sold by homes with only a battery, kWh per day |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for name in METHODS:
            q, b = get(name), get("bounds, battery wear 0.15") if "0.15" in name else bound
            if sorted(q) != seeds or sorted(b) != seeds:
                continue
            f = lambda k: np.mean([q[s][k] for s in seeds])
            cert = np.mean([q[s]["saving"] + b[s]["bound"] - q[s]["grid"] for s in seeds])
            lines.append(f"| {name} | {f('profit'):.2f} | {f('saving'):.2f} | {f('grid'):.2f} | "
                         f"{100 * f('grid') / mean(b, 'planner'):.0f}% | {cert:.2f} | {100 * f('worse'):.0f}% | "
                         f"{100 * f('joined'):.0f}% | {f('fee'):.2f} | {f('gap'):.2f} | {100 * f('eue'):.4f}% | "
                         f"{100 * max(q[s]['eue'] for s in seeds):.4f}% | {f('imitation'):.2f} | "
                         f"{f('sold_battery_only'):.2f} |")
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--years", type=int, default=20)
    ap.add_argument("--methods", nargs="+", default=["bounds", "bounds, battery wear 0.15", *METHODS])
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = [json.loads(x) for f in sorted(OUT.glob("fixed_*.jsonl")) for x in f.read_text().splitlines()]
    if a.table:
        text = "\n".join(["# A fixed population", "", "Written by `run.py --table`.", ""] + table(rows))
        (OUT / "fixed.md").write_text(text, encoding="utf-8")
        print(text)
        return
    done = {tuple(r["key"]) for r in rows}
    for name in a.methods:
        if (a.seed, a.n, a.years, name) in done:
            continue
        r = case(a.seed, a.n, a.years, name)
        with open(OUT / f"fixed_{a.n}_{a.seed}.jsonl", "a") as f:
            f.write(json.dumps(r, default=float) + "\n")
        print(name, {k: round(float(v), 5) for k, v in r.items() if k != "key"}, flush=True)


if __name__ == "__main__":
    main()
