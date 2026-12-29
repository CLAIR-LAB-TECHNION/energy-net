"""
Experiment A (README.md): exact planners with different patience, against Theorem 1.

    python -m research.h8_learning_prosumers.patience --seeds 0 1 2 --workers 5
    python -m research.h8_learning_prosumers.patience --table

One line per case in results/patience*.jsonl. A rerun skips the cases that exist.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic.core import P0
from research.h7_checked_days.model import Checks, CheckedWorld, Rule, play, realized
from research.h7_checked_days.run import SETTINGS
from research.h8_learning_prosumers.adjusted import adjusted, fixed_price_cost, full_days
from research.h8_learning_prosumers.planner import patient

OUT = Path(__file__).parent / "results"
RULES = {
    "announced days": Rule(trust=1.0),
    "average of all days": Rule(source="secret", trust=0.37, checks=0, rest=False),
    "daily totals": Rule(source="none", trust=0.0, level=True, checks=0, rest=False),
    "combined": Rule(source="secret", trust=0.37, level=True, checks=0, rest=False),
}
HOURLY = (0.9, 0.95, 0.99, 0.999, 1.0)                      # patience per hour


def market(setting, share, seed):
    """(world, L, v): the prices after three rounds with planners under the combined rule."""
    days, L = SETTINGS[setting]
    world = CheckedWorld(seed, days=days, share=share, profile=0.25, new=setting == "new")
    f = OUT / "prices" / f"{setting}_{share}_{seed}.npy"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        tmp = f.with_suffix(f".{os.getpid()}.npy")
        np.save(tmp, play(world, RULES["combined"], "whole", L)["v"])
        tmp.replace(f)
    return world, L, np.load(f)


def judge(world, rule, ck, i, v, b, wear, gamma=1.0):
    """What the schedule b does, per day, against an idle battery under the same rule."""
    on, D = ck.on[i][:, None], world.days
    nhat, idle = (realized(world, rule, ck, i, x, v)[0] for x in (b, 0 * b))
    bill = lambda z: ((v * z + 0.5 * rule.c * z * z) * on).sum()
    n = world.net[i]
    return dict(regret=float((P0 * b.sum() + wear.sum() + bill(n + b - nhat) - bill(n - idle)) / D),
                pays=float((v * (nhat - idle) * on).sum() / D),     # what the moved baseline earns
                real=float(-(v * b * on).sum() / D),                # what the moved energy is worth
                moved=float((np.abs(nhat - idle) * on).sum() / on.sum()),
                used=float(np.abs(b).sum() / D),
                days=float(full_days(rule, ck, i, gamma).max()))


def case(key):
    setting, share, seed, name, hourly = key
    world, L, v = market(setting, share, seed)
    rule, gamma = RULES[name], hourly ** 24
    ck, rows = Checks(world, rule, L), []
    for i in np.flatnonzero(world.bat.cap > 0):
        b, wear = patient(world, rule, ck, i, v, gamma)
        r = judge(world, rule, ck, i, v, b, wear, gamma)
        if gamma == 1:
            price, _ = adjusted(world, rule, ck, i, v, b)
            mine, best = fixed_price_cost(world, i, price, b, wear)
            r.update(lowest=float(price.min()), miss=(mine - best) / world.days)
        rows.append(dict(i=int(i), **r))
    return dict(key=list(key), rows=rows)


def load():
    res = {}
    for f in sorted(OUT.glob("patience*.jsonl")):
        for x in f.read_text().splitlines():
            if x.startswith("{") and x.endswith("}"):
                r = json.loads(x)
                res[tuple(r["key"])] = r["rows"]
    return res


def table(res):
    lines = ["# Experiment A: patience", "", "Written by `patience.py --table`. Averages over prosumers with a battery.",
             "Money in cu, energy in kWh, per prosumer and day. Prices are the same for all rules.", ""]
    for setting, share in sorted({k[:2] for k in res}, reverse=True):
        seeds = sorted({k[2] for k in res if k[:2] == (setting, share)})
        seeds = [s for s in seeds if all((setting, share, s, n, g) in res for n in RULES for g in HOURLY)]
        if not seeds:
            continue
        lines += [f"## {'One year' if setting == 'year' else 'New prosumers'}, flexible share {share}: {len(seeds)} markets", "",
                  "| Rule | Patience per hour | Full days a reading counts | Moved baseline pays | Moved energy is worth |"
                  " Saving against an idle battery | Baseline moved (kWh) | Battery use (kWh) |", "|---|---|---|---|---|---|---|---|"]
        for n in RULES:
            for g in HOURLY:
                rows = [r for s in seeds for r in res[setting, share, s, n, g]]
                m = lambda k: np.mean([r[k] for r in rows])
                lines.append(f"| {n} | {g} | {m('days'):.2f} | {m('pays'):+.2f} | {m('real'):.2f} |"
                             f" {-m('regret'):.2f} | {m('moved'):.1f} | {m('used'):.1f} |")
        full = [r for s in seeds for n in RULES for r in res[setting, share, s, n, 1.0]]
        lines += ["", f"Theorem 1 for the {len(full)} plans with patience 1: the plan costs at most"
                  f" {max(r['miss'] for r in full):.4f} cu per day more than the best plan at its adjusted prices.",
                  "Lowest adjusted price (cu per kWh): " + ", ".join(
                      f"{n} {min(r['lowest'] for s in seeds for r in res[setting, share, s, n, 1.0]):+.3f}" for n in RULES) + ".", ""]
    (OUT / "summary_patience.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["new", "year"])
    ap.add_argument("--shares", nargs="+", type=float, default=[0.3, 0.6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--file", default="patience.jsonl", help="must start with patience")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.table:
        done, groups = load(), [(t, sh, s) for t in a.settings for sh in a.shares for s in a.seeds]
        todo = [(*g, n, h) for g in groups for n in RULES for h in HOURLY if (*g, n, h) not in done]
        print(len(todo), "cases", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, open(OUT / a.file, "a") as f:
            list(pool.map(market, *zip(*groups)))           # prices first, each once
            for job in as_completed([pool.submit(case, k) for k in todo]):
                f.write(json.dumps(job.result()) + "\n")
                f.flush()
    table(load())


if __name__ == "__main__":
    main()
