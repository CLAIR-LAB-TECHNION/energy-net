"""
Experiment A2 (README.md): a sharp test of Corollary 1a (Proposition 1 of the proposal).

    python -m research.h8_learning_prosumers.threshold --workers 5
    python -m research.h8_learning_prosumers.threshold --table

Batteries end every day where they started, as the corollary assumes. For every prosumer and every
patience, ratio = largest (reward / cost) over the announced days, computed exactly for the best
schedule that rests on them. Prediction: nobody moves its battery on an announced day if the ratio
is below 1, and everybody does if it is above 1.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic.core import P0
from research.h7_checked_days.model import Checks, realized
from research.h8_learning_prosumers.patience import OUT, RULES, judge, market
from research.h8_learning_prosumers.planner import patient

HOURLY = (0.95, 0.97, 0.98, 0.985, 0.99, 0.993, 0.996, 0.999, 1.0)


def ratio(world, rule, ck, i, v, b, gamma):
    """(largest reward / cost, full days of that reading) over the announced days, for a schedule
    b that rests on them."""
    y = (v + rule.c * (world.net[i] + b - realized(world, rule, ck, i, b, v)[0])) * ck.on[i][:, None]
    eta = world.bat.eta_c[i] * world.bat.eta_d[i]
    cost, best = P0 * (1 - eta) + world.bat.wear[i] * (1 + eta), (0.0, 0.0)
    for k in range(ck.blocks - 1):
        j = ck.announced[i, k]
        d = np.arange((k + 1) * ck.L, world.days)
        d = d[ck.on[i, d]]
        w = gamma ** (d - j) * ck.W[d // ck.L, k]
        s = w @ y[d]                                        # kappa times the average value
        best = max(best, (float((s.max() - eta * s.min()) / cost), float(w.sum())))
    return best


def case(key):
    setting, share, seed, hourly = key
    world, L, v = market(setting, share, seed)
    rule, gamma = RULES["announced days"], hourly ** 24
    ck, rows = Checks(world, rule, L), []
    for i in np.flatnonzero(world.bat.cap > 0):
        r, days = ratio(world, rule, ck, i, v, patient(world, rule, ck, i, v, gamma, daily=True, rest=True)[0], gamma)
        b, wear = patient(world, rule, ck, i, v, gamma, daily=True)
        rows.append(dict(i=int(i), ratio=r, full=days, shown=float(np.abs(b[~ck.on[i]]).sum(1).mean()),
                         **judge(world, rule, ck, i, v, b, wear, gamma)))
    return dict(key=list(key), rows=rows)


def load():
    res = {}
    for f in sorted(OUT.glob("threshold*.jsonl")):
        for x in f.read_text().splitlines():
            if x.startswith("{") and x.endswith("}"):
                r = json.loads(x)
                res[tuple(r["key"])] = r["rows"]
    return res


def table(res):
    lines = ["# Experiment A2: when does moving the baseline pay?", "", "Written by `threshold.py --table`.", ""]
    for g in sorted({k[:2] for k in res}):
        rows = [r for k, x in res.items() if k[:2] == g for r in x]
        a = np.array([(r["ratio"], r["shown"], r["pays"], r["full"]) for r in rows]).T
        lines += [f"## {g[0]}, flexible share {g[1]}: {len({k[2] for k in res if k[:2] == g})} markets, {len(rows)} plans", "",
                  "| Reward / cost | Plans | Move on announced days (more than 0.01 kWh) | kWh moved there | Moved baseline earns (cu per day) |", "|---|---|---|---|---|"]
        for lo, hi in ((0, .5), (.5, .9), (.9, .99), (.99, 1.01), (1.01, 1.1), (1.1, 1.5), (1.5, 3), (3, 1e9)):
            m = (a[0] >= lo) & (a[0] < hi)
            if m.any():
                lines.append(f"| {lo} to {hi if hi < 1e9 else 'more'} | {m.sum()} | {np.mean(a[1][m] > 0.01):.0%} | {a[1][m].mean():.2f} | {a[2][m].mean():+.2f} |")
        wrong = np.mean((a[0] > 1) != (a[1] > 0.01))
        need = a[3] / a[0]
        lines += ["", f"Prediction wrong for {wrong:.1%} of the plans. Full days that a reading must count for:"
                  f" median {np.median(need):.2f}, 5% to 95% {np.quantile(need, .05):.2f} to {np.quantile(need, .95):.2f}.", ""]
    (OUT / "summary_threshold.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", default=["new"])
    ap.add_argument("--shares", nargs="+", type=float, default=[0.3])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--file", default="threshold.jsonl", help="must start with threshold")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if not a.table:
        done = load()
        todo = [k for k in ((t, sh, s, h) for t in a.settings for sh in a.shares for s in a.seeds for h in HOURLY) if k not in done]
        print(len(todo), "cases", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, open(OUT / a.file, "a") as f:
            for r in pool.map(case, todo):
                f.write(json.dumps(r) + "\n")
                f.flush()
    table(load())


if __name__ == "__main__":
    main()
