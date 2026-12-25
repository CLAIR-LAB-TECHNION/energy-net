"""
H3 experiment: learn the baseline while the tariff runs.

    python -m research.h3_unknown_baseline.run --workers 7       # a few minutes

Policies (all post the rough plan's price, curvature 0.1):
  oracle       the true net load is the anchor (H0)
  frozen       baseline fitted once on the 14 days before the program
  naive        baseline refitted on every metered day, battery movements included
  idle10       every prosumer stays on the old tariff on a random 10% of days, and the
               baseline is refitted on those days only
  +opt-out     the prosumer may choose the old tariff every day after seeing both bills
  +margin      a discount equal to the 90% conformal quantile of (p0 - lam).E + c/2 |E|^2 on
               earlier baseline days (E = anchor minus net load): a transfer that makes a
               loss unlikely
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):      # one thread per worker process
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h3_unknown_baseline.core import P0, Baseline, Outcome, World
from research.n0_prosumer_model.social import solve_social

OUT = Path(__file__).parent / "results"
C = 0.1
POLICIES = ("oracle", "frozen", "frozen +opt-out", "frozen +margin", "naive", "idle10 +opt-out",
            "idle10 +margin")


def job(args):
    seed, share, days = args
    w = World(seed, share=share, days=days)
    rng = np.random.default_rng([seed, 5])
    books = {p: Baseline(w.n) for p in POLICIES}
    scores = {p: [] for p in POLICIES if "margin" in p}  # baseline-day losses (cu)
    history = []
    for k in range(w.history):                           # flat price: the battery is idle
        D = np.stack([p.scheduled for p in w.day(k)[0]])
        for i in range(w.n):
            if k >= 7:                                   # calibration part of the history
                history.append((i, k, D[i]))
            for b in books.values():
                b.observe(i, k, w.weather[k], D[i])
    rows = []
    for k in range(w.history, w.total):
        ps, grid, iso_grid = w.day(k)
        res = Outcome(ps, grid)
        idle = rng.random(w.n) < 0.10
        for name in POLICIES:
            anchor = res.D if name == "oracle" else books[name].predict(k, w.weather[k])
            lam = solve_social(w.average_battery(anchor), iso_grid, curvature=C,
                               reference=anchor).price
            margin = 0.0
            if name in scores:
                if not scores[name]:                     # leave-one-out errors on the history
                    for i, d0, D0 in history:
                        b = Baseline(1)
                        for row in books[name].rows[i]:
                            if row[0] != d0:
                                b.observe(0, *row)
                        e = b.predict(k, w.weather[d0])[0] - D0
                        scores[name].append((P0 - lam) @ e + 0.5 * C * e @ e)
                past = np.sort(scores[name])
                rank = min(int(np.ceil(0.9 * (past.size + 1))), past.size)
                margin = max(past[rank - 1], 0.0)
            r = res.score(lam, C, anchor, margin, "opt-out" in name,
                          idle if name.startswith("idle10") else None)
            if name == "idle10 +margin":
                for i in np.flatnonzero(idle):
                    e = anchor[i] - res.D[i]
                    scores[name].append((P0 - lam) @ e + 0.5 * C * e @ e)
            for i in range(w.n):
                if name.startswith("naive") or (name.startswith("idle10") and idle[i]):
                    books[name].observe(i, k, w.weather[k], r["Q"][i])
            on = ~r["out"]
            rows.append(dict(seed=seed, share=share, day=k - w.history, policy=name,
                             gain=r["gain"], captured=r["captured"], profit=r["profit"],
                             excess=r["excess"].tolist(), on=on.tolist(), margin=float(margin), rent=r["rent"],
                             anchor_error=float(np.abs(anchor - res.D).sum(1).mean())))
    return rows


def ratio(a):
    t, m = a.sum(0), len(a)
    loo = (t[0] - a[:, 0]) / (t[1] - a[:, 1])
    return t[0] / t[1], float(np.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum()))


def summarize(rows):
    lines = ["# H3: learning a baseline that the meter never shows", "",
             "Ratios of sums, jackknife standard error over seeds. Worse off = share of"
             " prosumer-days with a total cost above the old tariff (tolerance 0.001 cu)."
             " Net over the run = share of prosumers whose summed cost over all days is higher."
             " Margin and rent are per prosumer and day.",
             "", "| Flexible share | Policy | Captured | Worse off, days | Mean loss when worse"
             " off (cu) | Net worse off | ISO profit change per day (cu) | On old tariff |"
             " Anchor error (kWh/day) | Margin (cu) | Rent r (cu) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    seeds = sorted({r["seed"] for r in rows})
    for share in sorted({r["share"] for r in rows}):
        for name in POLICIES:
            s = [r for r in rows if r["share"] == share and r["policy"] == name]
            a = np.array([[sum(r["captured"] for r in s if r["seed"] == z),
                           sum(r["gain"] for r in s if r["seed"] == z)] for z in seeds])
            est, se = ratio(a)
            ex = np.array([r["excess"] for r in s])
            net = np.array([np.sum([r["excess"] for r in s if r["seed"] == z], axis=0)
                            for z in seeds])
            bad = ex[ex > 1e-3]
            lines.append(f"| {share} | {name} | {est:.3f} ({se:.3f}) | {np.mean(ex > 1e-3):.1%} |"
                         f" {bad.mean() if bad.size else 0:.2f} | {np.mean(net > 1e-3):.1%} |"
                         f" {np.mean([r['profit'] for r in s]):.1f} |"
                         f" {1 - np.mean([r['on'] for r in s]):.1%} |"
                         f" {np.mean([r['anchor_error'] for r in s]):.2f} |"
                         f" {np.mean([r['margin'] for r in s]):.2f} |"
                         f" {np.mean([r['rent'] for r in s]):.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds, days = (2, 4) if a.quick else (a.seeds, a.days)
    jobs = [(700 + s, share, days) for share in (0.3, 0.6) for s in range(seeds)]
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
