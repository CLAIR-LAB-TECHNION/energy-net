"""
H0 experiment: how much of the possible gain does the anchored tariff reach without (B1)?

    python -m research.h0_idle_anchor.run --workers 7          # about 10 minutes
    python -m research.h0_idle_anchor.run --quick

Prices: ``exact`` (true devices, loads and outage probabilities), ``rough`` (the ISO's
rough model, see core.World), ``lagged`` (yesterday's realised marginal cost) and
``uniform`` (rough price, no curvature). Writes results/runs.json and results/summary.md.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research.h0_idle_anchor.core import (DayOutcome, World, plan_price, respond,
                                          status_quo_price)

OUT = Path(__file__).parent / "results"
CURVATURES = (0.03, 0.1, 0.3)          # cu/kWh^2, rough prices
BASE_EXTRA = (0.01, 1.0)               # added in the base setting only
SETTINGS = {                      # name -> World arguments and status quo
    "base": {},
    "tou status quo": dict(status="tou"),
    "share 0.6": dict(share=0.6),
    "general devices": dict(general=True),
    "general, tou": dict(general=True, status="tou"),
    "outages x2": dict(outage_scale=2.0),
    "ISO: fleet x0.5": dict(fleet_error=0.5),
    "ISO: fleet x1.5": dict(fleet_error=1.5),
    "ISO: outages x0.5": dict(outage_error=0.5),
    "ISO: outages x2": dict(outage_error=2.0),
    "100 prosumers": dict(n=100, days=2),
    "200 prosumers": dict(n=200, days=1),
}


def job(args):
    name, seed, quick = args
    kw = dict(SETTINGS[name])
    p0 = status_quo_price(kw.pop("status", "flat"))
    if quick:
        kw["days"] = 2
    kw.setdefault("days", 3)
    world, rows, previous = World(seed=seed, **kw), [], {}
    curvatures = (0.1,) if quick else CURVATURES + (BASE_EXTRA if name == "base" else ())
    exact = curvatures if name == "base" else (0.1,)
    for k in range(world.n_days):
        day = world.day(k)
        out = DayOutcome(day, p0)
        prices = [("exact", c, plan_price(day.prosumers, day.grid, c, p0)) for c in exact]
        prices += [("rough", c, plan_price(day.iso_prosumers, day.iso_grid, c, p0))
                   for c in curvatures]
        prices += [("uniform", 0.0, plan_price(day.iso_prosumers, day.iso_grid, 0.0, p0))]
        prices += [("lagged", c, previous[c]) for c in previous]
        for kind, c, lam in prices:
            rows.append(dict(setting=name, seed=seed, day=k, price=kind, c=c,
                             **out.score(lam, c)))
        for c in curvatures:      # lagged rule: marginal cost at the aggregate it produced
            lam = previous.get(c, p0)
            Q, _ = respond(day.prosumers, lam, c, out.Q0)
            previous[c] = day.grid.price(Q.sum(0))
    return rows


def ratio(rows, num, seeds):
    """Ratio of sums with a leave-one-seed-out (jackknife) standard error."""
    a = np.array([[sum(r[num] for r in rows if r["seed"] == s),
                   sum(r["gain"] for r in rows if r["seed"] == s)] for s in seeds])
    total = a.sum(0)
    est = total[0] / total[1]
    loo = (total[0] - a[:, 0]) / (total[1] - a[:, 1])
    m = len(seeds)
    return est, float(np.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum()))


def summarize(rows):
    seeds = sorted({r["seed"] for r in rows})
    lines = ["# H0: the anchored tariff without (B1)", "",
             f"{len(seeds)} seeds. Ratios of sums over days, jackknife standard error over seeds.",
             "Captured = share of the possible gain (optimum minus status quo). Guaranteed ="
             " 1 - bound / gain, with the bound of Theorem H0.1(c) (after the day, needs the"
             " optimum) and the meter certificate H0.2 (after the day, no optimum).", "",
             "| Setting | Price | c | Gain per day (cu) | Captured | Guaranteed, H0.1(c) |"
             " Guaranteed, meters | Worst prosumer (cu) | ISO profit change: mean, min (cu) |"
             " Max EUE change (kWh) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    checks = dict(bound=0, profit=0, prosumer=0, certificate=0, rows=len(rows))
    for r in rows:
        tol = 2e-2
        checks["bound"] += r["loss"] > r["bound"] + tol
        checks["profit"] += r["profit"] < r["profit_bound"] - tol
        checks["prosumer"] += r["worst_prosumer"] > 1e-3
        checks["certificate"] += r["certificate"] == r["certificate"] and \
            r["loss"] > r["certificate"] + tol
    for name in SETTINGS:
        for kind in ("exact", "rough", "uniform", "lagged"):
            sub = [r for r in rows if r["setting"] == name and r["price"] == kind]
            for c in sorted({r["c"] for r in sub}):
                s = [dict(r, g1=r["gain"] - r["bound"], g2=r["gain"] - r["certificate"])
                     for r in sub if r["c"] == c]
                if kind == "uniform":
                    s = [dict(r, g1=np.nan) for r in s]
                cap, g1, g2 = (ratio(s, key, seeds) for key in ("captured", "g1", "g2"))
                prof = [r["profit"] for r in s]
                show = lambda v: "n/a" if v[0] != v[0] else f"{v[0]:.2f} ({v[1]:.2f})"
                lines.append(
                    f"| {name} | {kind} | {c:g} | {np.mean([r['gain'] for r in s]):.1f} |"
                    f" {show(cap)} | {show(g1)} | {show(g2)} |"
                    f" {max(r['worst_prosumer'] for r in s):.4f} |"
                    f" {np.mean(prof):.1f}, {min(prof):.1f} | {max(r['d_eue'] for r in s):.3f} |")
    lines += ["", "Violations of the proved inequalities (tolerance 0.02 cu): " +
              ", ".join(f"{k} {v}" for k, v in checks.items()) + "."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=600)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds = range(a.first_seed, a.first_seed + (2 if a.quick else a.seeds))
    names = list(SETTINGS) if not a.quick else ["base", "general, tou"]
    jobs = [(n, s, a.quick) for n in sorted(names, key=lambda n: -SETTINGS[n].get("n", 20))
            for s in seeds]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(job, jobs) for r in part]
    text = summarize(rows)
    if not a.quick:
        OUT.mkdir(exist_ok=True)
        (OUT / "runs.json").write_text(json.dumps(rows))
        (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
