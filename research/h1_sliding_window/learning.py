"""
H4: how much is learning the devices worth, and does a simple fit collect it?

    python -m research.h1_sliding_window.learning --workers 6    # about 2 minutes

The program runs 10 days with the pooled model. The ISO then fits every battery from its
meter readings (net load known) and prices the next 4 days with one of four models. All
start those days from the same stored energy and see the same outages.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h1_sliding_window.core import (Policy, World, clairvoyant, fit_batteries, later,
                                             score, simulate, stored_value)

OUT = Path(__file__).parent / "results"
SETTINGS = {"base": {}, "flexible share 0.6": dict(share=0.6), "3x outages": dict(outage_scale=3.0)}
MODELS = ("pooled", "fitted", "datasheet", "true")
DATASHEET = {5.0: 2.5, 10.0: 5.0, 13.5: 5.0}                 # product capacity kWh -> power kW


def with_datasheet(fit):
    """Look up the power limit of the product with the fitted capacity. A meter shows a limit
    only when it binds, so the largest rate seen is too small."""
    sizes = np.array(list(DATASHEET))
    power = np.array([DATASHEET[sizes[np.abs(sizes - c).argmin()]] if c > 1 else 1e-3
                      for c in fit.cap])
    return replace(fit, rate_c=power, rate_d=power)


def job(args):
    setting, seed, warm, days, c = args
    w = World(seed, days=warm + days, **SETTINGS[setting])
    v = stored_value(w)
    first = copy_hours(w, warm * 24)
    log = simulate(first, Policy(24, 24, "value", c), v)
    test = later(w, warm * 24, log["level"][:, -1])
    test.fit, test.fit_s0 = fit_batteries(log["x"])
    owners, used = w.bat.cap > 0, test.fit
    row = dict(setting=setting, seed=seed, gain=test.realized(0, test.hours).cost(
        np.zeros(test.hours)) - clairvoyant(test, v),
        capacity_error=float(np.abs(used.cap / np.maximum(w.bat.cap, 1e-9) - 1)[owners].mean()),
        power_error=float((used.rate_d / np.maximum(w.bat.rate_d, 1e-9) - 1)[owners].mean()))
    for m in MODELS:
        test.fit = with_datasheet(used) if m == "datasheet" else used
        kind = "fitted" if m == "datasheet" else m
        row[m] = score(test, simulate(test, Policy(24, 24, "value", c, model=kind), v), v)["saving"]
    return row


def copy_hours(world, hours):
    """The first ``hours`` hours of the world (later days stay visible to forecasts)."""
    w = later(world, 0, world.s0)
    w.hours = hours
    return w


def jack(num, den):
    loo = (num.sum() - num) / (den.sum() - den)
    return num.sum() / den.sum(), np.sqrt((len(num) - 1) / len(num) * ((loo - loo.mean()) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(job, [(s, 4000 + z, 10, 4, 0.03) for s in SETTINGS
                                   for z in range(a.seeds)]))
    lines = ["# H4: value of learning the devices", "",
             f"{a.seeds} seeds, 10 days of logs, 4 test days, curvature 0.03, prices posted daily"
             " 24 to 48 hours ahead. Captured share of the clairvoyant gain, ratio of sums,"
             " jackknife standard error. The net load is known to the ISO. 'Datasheet': the fitted"
             " capacity identifies the product, and its power limit is looked up.", "",
             "| Setting | Pooled model | Fitted from 10 days of logs | Fitted + datasheet |"
             " True devices | True minus datasheet | Capacity error of the fit | Power error of the"
             " fit |", "|---|---|---|---|---|---|---|---|"]
    for s in SETTINGS:
        get = lambda k: np.array([r[k] for r in rows if r["setting"] == s])
        g = get("gain")
        cells = ["%.3f (%.3f)" % jack(get(m), g) for m in MODELS]
        lines.append(f"| {s} | " + " | ".join(cells)
                     + " | %+.3f (%.3f)" % jack(get("true") - get("datasheet"), g)
                     + f" | {get('capacity_error').mean():.1%} | {get('power_error').mean():+.0%} |")
    text = "\n".join(lines) + "\n"
    (OUT / "learning_runs.json").write_text(json.dumps(rows))
    (OUT / "learning.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
