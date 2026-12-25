"""
One curved bill for everyone against the personal anchored tariff, on the H0 days.

    python -m research.h0_idle_anchor.common_row --workers 6     # a few minutes

    common bill(y) = lam . y + c/2 ||y - r||^2 + w      (the same lam, c, r, w for all)

Expanding the square shows that r only shifts the linear price. For a prosumer with net load
D_i this is an anchored tariff with baseline error r - D_i, so Proposition H3.2 applies: the
loss bound is smallest when r is the mean optimal usage. We use the mean usage of the ISO's
rough plan, and the mean forecast net load for comparison. The fixed amount w returns the
whole ISO gain, in equal parts, so the ISO's profit is exactly the status-quo profit. This is
the most generous equal payment that does not cost the ISO money.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h0_idle_anchor.core import DayOutcome, World, respond, status_quo_price
from research.n0_prosumer_model.social import solve_social

OUT = Path(__file__).parent / "results"
SETTINGS = {"base": {}, "share 0.6": dict(share=0.6), "general devices": dict(general=True),
            "outages x2": dict(outage_scale=2.0)}
CURVATURES = (0.01, 0.03, 0.1)


def job(args):
    setting, seed = args
    p0, world, rows = status_quo_price("flat"), World(seed=seed, days=2, **SETTINGS[setting]), []
    for k in range(world.n_days):
        day = world.day(k)
        out = DayOutcome(day, p0)
        D = np.stack([p.scheduled for p in day.iso_prosumers])
        plan = solve_social(day.iso_prosumers, day.iso_grid, curvature=0.03, reference=D)
        old_bill, old_grid = out.Q0 @ p0, day.grid.cost(out.Q0.sum(0))

        def add(name, c, lam, anchor, personal):
            Q, f = respond(day.prosumers, lam, c, anchor)
            grid = day.grid.cost(Q.sum(0))
            bill = Q @ lam + 0.5 * c * ((Q - anchor) ** 2).sum(1)
            bill += (anchor @ (p0 - lam) if personal
                     else (old_bill.sum() - old_grid + grid - bill.sum()) / len(bill))
            extra = bill + f - old_bill - out.f0
            rows.append(dict(setting=setting, seed=seed, day=k, tariff=name, c=c, gain=out.gain,
                             captured=out.W0 - grid - f.sum(), extra=extra.tolist(),
                             profit=bill.sum() - grid - old_bill.sum() + old_grid))

        add("personal", 0.03, plan.price, out.Q0, True)
        for name, r in (("common, planned usage", plan.q.mean(0)), ("common, net load", D.mean(0))):
            r = np.tile(r, (len(D), 1))
            for c in CURVATURES:
                lam = solve_social(day.iso_prosumers, day.iso_grid, curvature=c, reference=r).price
                add(name, c, lam, r, False)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = [r for part in pool.map(job, [(s, z) for s in SETTINGS for z in range(a.seeds)])
                for r in part]
    lines = ["# One curved bill for everyone", "",
             f"{a.seeds} seeds, 2 days, 20 prosumers, prices from the ISO's rough forecast."
             " Captured share of the possible gain, ratio of sums, jackknife standard error."
             " Worse off: share of prosumer-days with a higher total cost than under the old"
             " tariff. The common bill returns the whole ISO gain in equal parts.", "",
             "| Setting | Tariff | c | Captured | Worse off | Mean loss when worse off (cu) |"
             " Largest loss (cu) | ISO profit change (cu per day) |",
             "|---|---|---|---|---|---|---|---|"]
    for s, t, c in dict.fromkeys((r["setting"], r["tariff"], r["c"]) for r in rows):
        q = [r for r in rows if (r["setting"], r["tariff"], r["c"]) == (s, t, c)]
        v, g = (np.array([sum(r[k] for r in q if r["seed"] == z) for z in range(a.seeds)])
                for k in ("captured", "gain"))
        loo = (v.sum() - v) / (g.sum() - g)
        se = np.sqrt((len(v) - 1) / len(v) * ((loo - loo.mean()) ** 2).sum())
        e = np.concatenate([r["extra"] for r in q])
        bad = e[e > 1e-3]
        lines.append(f"| {s} | {t} | {c} | {v.sum() / g.sum():.3f} ({se:.3f}) | {np.mean(e > 1e-3):.0%}"
                     f" | {bad.mean() if bad.size else 0:.2f} | {max(e.max(), 0):.2f} |"
                     f" {np.mean([r['profit'] for r in q]):.1f} |")
    text = "\n".join(lines) + "\n"
    (OUT / "common_runs.json").write_text(json.dumps(rows))
    (OUT / "common.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
