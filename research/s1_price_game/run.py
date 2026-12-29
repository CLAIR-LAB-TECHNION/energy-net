"""
E1, a fixed population (README.md): how close to their optimum are the ISO and the prosumers?

    python -m research.s1_price_game.run --seeds 0 1 2 --workers 6      # finished cases are kept
    python -m research.s1_price_game.run --table

The ISO designs its tariff on its own random days of weather and failures, with typical batteries
(iso.typical). It is judged on 1,500 other days, with the real batteries.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.s1_price_game import iso
from research.s1_price_game.certificate import cheapest
from research.s1_price_game.game import Policy, make, supply
from research.s1_price_game.planner import planner

OUT = Path(__file__).parent / "results"
C = 0.2                                 # curvature of the penalty, NIS per kWh^2
LONG = 1500                             # days on which everything is measured


def marginal(short, long, p, rec):
    lam, _ = iso.marginal_prices(long, p, C, h=0.05)
    pol, ans = iso.best_menu(long, p, Policy(lam, lam, ((C, 0.0),)), iso.today(long, p))
    return iso.secured(long, p, pol, ans=ans, record=rec)


def ours(cs=(C,), **kw):
    return lambda short, long, p, rec: iso.design(short, long, p, cs, record=rec, **kw)


METHODS = {     # name: function of (short path, long path, what the ISO believes, its record of today)
    "price = marginal cost": marginal,
    "both learn at once": lambda a, b, p, rec: iso.secured(b, p, iso.together(b, p, C), record=rec),
    "our tariff": ours(),
    "our tariff, fees not allowed": ours(fees=False),
    "without the reliability limit": ours(safe=False),
    "without today's tariff as an option": ours(option=False),
    "without the penalty": ours((0.0,)),
    "selling price 0.16 below buying price": ours(spread=0.16),
    "three penalties to choose from": ours((0.05, C, 0.8)),
    "our tariff, batteries known": ours(),
    "our tariff + search": lambda a, b, p, rec: iso.search(b, p, ours()(a, b, p, rec), record=rec),
}


def case(key):
    seed, n, name = key
    start = time.time()
    mkt, p = make(seed, n)
    test = mkt.path(400 + seed, LONG)
    ref = iso.today(test, p)
    cost = lambda r: r["supply"]["cost"] + sum(o["wear"] for o in r["out"])
    if name == "bounds":        # the bound needs a linear program on a shorter path, against today there
        near = mkt.path(200 + seed, 240)
        q = planner(near, p)
        trade, wear = q["control"](test)
        s = supply(test, trade, iso.caution(test, trade, ref["supply"]["eue"]))
        return dict(key=key, planner=(cost(ref) - s["cost"] - wear) / n, eue=s["eue"] / n,
                    gain=(cost(iso.today(near, p)) - q["bound"]) / n, seconds=time.time() - start)
    long = mkt.path(300 + seed, LONG)
    pol = METHODS[name](mkt.path(100 + seed, 120), long, p if "known" in name else iso.typical(p, seed),
                        iso.today(long, p)["supply"]["eue"])
    r = iso.evaluate(test, p, pol, ref)
    out = iso.report(test, p, r, ref)
    wear = (r["wear"].sum() - sum(o["wear"] for o in ref["out"])) / n
    return dict(key=key, seconds=time.time() - start, wear=float(wear), menu=[list(x) for x in pol.menu],
                low=float(pol.lam.min()), high=float(pol.lam.max()), guard=pol.guard,
                extra=np.round(-r["saving"], 4).tolist(), **out)


def table(rows, n):
    bound = {r["key"][0]: r for r in rows if r["key"][2] == "bounds" and r["key"][1] == n}
    seeds = sorted(bound)
    mean = lambda x: float(np.mean(x))
    half = lambda x: 2.776 if len(x) == 5 else 1.96
    lines = [f"## {n} prosumers, {len(seeds)} markets", "",
             f"NIS per prosumer and day, compared with today's tariff. Planner without foresight and "
             f"with today's reliability: grid benefit {mean([bound[s]['planner'] for s in seeds]):.2f}. Upper bound of the grid benefit: "
             f"{mean([bound[s]['gain'] for s in seeds]):.2f}.", "",
             "| Tariff | ISO profit | (lowest, highest market) | Prosumers save | Grid benefit | of the "
             "planner | ISO at most this far from its best | Prosumers that pay more | Take part | Unserved "
             "energy (today = 1) | Worst market |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name in METHODS:
        q = {r["key"][0]: r for r in rows if r["key"][1] == n and r["key"][2] == name}
        if sorted(q) != seeds:
            continue
        f = lambda k: [q[s][k] for s in seeds]
        grid = [q[s]["supply"] - q[s]["wear"] for s in seeds]
        cert = [q[s]["saving"] + bound[s]["gain"] - g for s, g in zip(seeds, grid)]
        today_eue = f("eue_today")
        lines.append(f"| {name} | {mean(f('profit')):.2f} | {min(f('profit')):.2f}, {max(f('profit')):.2f} | "
                     f"{mean(f('saving')):.2f} | {mean(grid):.2f} | "
                     f"{100 * sum(grid) / sum(bound[s]['planner'] for s in seeds):.0f}% | {mean(cert):.2f} | "
                     f"{100 * mean(f('worse')):.0f}% | {100 * mean(f('joined')):.0f}% | "
                     f"{mean(f('eue')) / mean(today_eue):.2f} | "
                     f"{max(a / b for a, b in zip(f('eue'), today_eue)):.2f} |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--file", default="e1_local.jsonl")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows = [json.loads(x) for f in sorted(OUT.glob("e1_*.jsonl")) for x in f.read_text().splitlines()]
    if a.table:
        text = ["# E1: a fixed population", "", "Written by `run.py --table`.", ""]
        for n in sorted({r["key"][1] for r in rows}):
            text += table(rows, n)
        (OUT / "e1.md").write_text("\n".join(text), encoding="utf-8")
        print("\n".join(text))
        return
    done = {tuple(r["key"]) for r in rows}
    todo = [(s, a.n, m) for m in ["bounds", *METHODS] for s in a.seeds if (s, a.n, m) not in done]
    with ProcessPoolExecutor(a.workers) as ex, open(OUT / a.file, "a") as f:
        for job in as_completed([ex.submit(case, k) for k in todo]):
            r = job.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["key"], round(r["seconds"], 1), "s", {k: round(r[k], 2) for k in ("profit", "saving", "supply")
                                                       if k in r}, flush=True)


if __name__ == "__main__":
    main()
