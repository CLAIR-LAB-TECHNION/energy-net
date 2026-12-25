"""
Certified Pareto rounds (CPR) and the anchored tariff on the same days.

    python -m research.h0_idle_anchor.cpr_row --workers 5       # a few minutes

The days are those of research/r2_rp_shield/billed_rounds.py. Loads change daily, while the
batteries and the outage scenarios are the same every day, so (B1) holds: this favours CPR.
The anchored tariff is priced from forecasts with 10% errors and an average battery.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h0_idle_anchor.core import BATTERY_ONLY, respond
from research.n0_prosumer_model.devices import sample_prosumers
from research.n0_prosumer_model.social import Dispatch, solve_social
from research.r2_rp_shield.billed_rounds import Days, run

OUT = Path(__file__).parent / "results"


def job(args):
    seed, n, n_days, c = args
    days = Days(seed=seed, n_prosumers=n, n_days=n_days, planner=True)
    rounds = run(days, "cpr")
    rng, bat, p0 = np.random.default_rng([seed, 3]), days.battery, rounds.p0
    out = []
    for k in range(1, n_days):
        grid = Dispatch(days.capacity, days.costs, days.voll, days.base[k])
        ps = sample_prosumers(days.load[k], days.pv[k], bat, wear=days.kappa, mix=BATTERY_ONLY)
        best = solve_social(ps, grid).social_cost
        idle = grid.cost(days.net[k].sum(0))
        rough = [p.with_(base=p.base * (1 + 0.1 * rng.standard_normal()), bat_cap=bat.capacity.mean(),
                         bat_rate_c=bat.charge_rate.mean(), bat_rate_d=bat.discharge_rate.mean(),
                         bat_init=0.5 * bat.capacity.mean()) for p in ps]
        fc = Dispatch(days.capacity, days.costs, days.voll,
                      days.base[k] * (1 + 0.03 * rng.standard_normal()))
        lam = solve_social(rough, fc, curvature=c,
                           reference=np.stack([p.scheduled for p in rough])).price
        Q, f = respond(ps, lam, c, days.net[k])
        out.append(dict(seed=seed, day=k, gain=idle - best, cpr=idle - rounds.records[k]["W"],
                        anchored=idle - grid.cost(Q.sum(0)) - f.sum(),
                        fallback=bool(rounds.records[k]["fallback"])))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--days", type=int, default=8)
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(job, [(s, a.n, a.days, 0.1) for s in range(a.seeds)])
                for r in part]
    lines = ["# CPR and the anchored tariff on the same days", "",
             f"{a.seeds} seeds, {a.n} prosumers, {a.days - 1} billed days, anchored curvature 0.1."
             " Share of the possible gain, ratio of sums, jackknife standard error.", "",
             "| Rule | Captured | Lowest seed | Highest seed |", "|---|---|---|---|"]
    seeds = sorted({r["seed"] for r in rows})
    tot = lambda key: np.array([sum(r[key] for r in rows if r["seed"] == s) for s in seeds])
    gain = tot("gain")
    for key in ("cpr", "anchored"):
        v = tot(key)
        loo = (v.sum() - v) / (gain.sum() - gain)
        se = np.sqrt((len(v) - 1) / len(v) * ((loo - loo.mean()) ** 2).sum())
        lines.append(f"| {key} | {v.sum() / gain.sum():.2f} ({se:.2f}) | {(v / gain).min():.2f} |"
                     f" {(v / gain).max():.2f} |")
    lines += ["", f"CPR used its fallback on {np.mean([r['fallback'] for r in rows]):.0%} of days."]
    text = "\n".join(lines) + "\n"
    (OUT / "cpr_runs.json").write_text(json.dumps(rows))
    (OUT / "cpr.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
