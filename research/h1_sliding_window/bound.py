"""
H2: is the clairvoyant bound meaningful for tariffs? (THEORY.md, section 5)

    python -m research.h1_sliding_window.bound --workers 6       # about 10 minutes

The planner that knows the future saves more than any real policy can. Here it pays for that
knowledge: per kWh used it pays the surprise in this hour's marginal cost, and per kWh stored
the revision of the price forecast at which the energy would be sold. Both have mean zero for
a policy without foresight, so the bound stays valid for every posted tariff. Conditional
means are exact, which needs exact base-load forecasts (noise = 0) and leaves outages as news.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h1_sliding_window.core import Policy, World, clairvoyant, score, simulate, stored_value

OUT = Path(__file__).parent / "results"
SETTINGS = {"base": {}, "3x outages": dict(outage_scale=3.0),
            "3x outages, share 0.6": dict(outage_scale=3.0, share=0.6)}
SCALES = (0.0, 0.5, 1.0)
AHEAD, SELL = 24, 4             # forecast window and number of hours in which energy is sold


def penalties(world, run):
    """(use, hold): [H] surprise in the marginal cost, [H] revision of the forecast price."""
    H, x = world.hours, run["x"].sum(0)
    use, hold = np.zeros(H), np.zeros(H)
    real = world.realized(0, H).price(x)
    for t in range(H):
        use[t] = real[t] - world.forecast(t, t, 1).price(x[[t]])[0]
        load = run["plans"][t][1:AHEAD + 1]                 # planned at t: known before hour t
        before = world.forecast(t, t + 1, AHEAD).price(load)
        after = world.forecast(t + 1, t + 1, AHEAD).price(load)
        sell = np.argsort(-before)[:SELL]                   # chosen before hour t as well
        hold[t] = (after - before)[sell].mean() * world.bat.eta_d.mean()
    return use, hold


def job(args):
    setting, seed, days = args
    w = World(seed, days=days, noise=0.0, **SETTINGS[setting])
    v = stored_value(w)
    idle = w.realized(0, w.hours).cost(np.zeros(w.hours))
    runs = {"sliding, 24 h notice": simulate(w, Policy(c=0.03), v),
            "sliding, 1 h notice + forecast": simulate(w, Policy(1, 1, "indicative", 0.01), v),
            "daily, 24-48 h notice": simulate(w, Policy(24, 24, "value", 0.03), v)}
    use, hold = penalties(w, runs["sliding, 24 h notice"])
    row = dict(setting=setting, seed=seed, idle=idle,
               policies={k: score(w, r, v)["saving"] for k, r in runs.items()},
               means=[float(use.mean()), float(hold.mean())])
    row["bounds"] = {"foresight free": idle - clairvoyant(w, v)}
    for a in SCALES:
        row["bounds"][f"use charged, holding x {a:g}"] = idle - clairvoyant(w, v, use, a * hold)
    return row


def summarize(rows):
    out = ["# H2: how much of the clairvoyant gap is foresight", "",
           "Savings over idle batteries in cu per run, mean over paths. The bounds hold on"
           " average over outages, not on every path. Last column: the bound minus the saving of"
           " the sliding tariff, paired by path, with its standard error, and as a share of the"
           " bound.", ""]
    for setting in SETTINGS:
        s = [r for r in rows if r["setting"] == setting]
        if not s:
            continue
        ref = np.array([r["policies"]["sliding, 24 h notice"] for r in s])
        out += [f"## {setting} ({len(s)} paths)", "", "| | Saving | Minus the sliding tariff |"
                " Sliding tariff reaches |", "|---|---|---|---|"]
        for kind in ("policies", "bounds"):
            for name in s[0][kind]:
                a = np.array([r[kind][name] for r in s])
                d = a - ref
                out.append(f"| {'bound: ' if kind == 'bounds' else ''}{name} | {a.mean():.1f} |"
                           f" {d.mean():+.2f} ({d.std(ddof=1) / np.sqrt(len(d)):.2f}) |"
                           f" {ref.mean() / a.mean():.1%} |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=40)
    ap.add_argument("--days", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds, days = (3, 2) if a.quick else (a.seeds, a.days)
    jobs = [(s, 2000 + z, days) for s in SETTINGS for z in range(seeds)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(job, jobs))
    text = summarize(rows)
    if not a.quick:
        OUT.mkdir(exist_ok=True)
        (OUT / "bound_runs.json").write_text(json.dumps(rows))
        (OUT / "bound.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
