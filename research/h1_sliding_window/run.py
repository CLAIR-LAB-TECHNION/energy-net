"""
H1 experiment: once-a-day prices against a sliding window of final prices.

    python -m research.h1_sliding_window.run --workers 6         # about 25 minutes on a laptop
    python -m research.h1_sliding_window.run --quick

Every policy sees the same outages and loads for a given seed. "Captured" is the saving
over idle batteries divided by the saving of a planner that knows the future (an upper
bound on what any policy can save).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS"):          # one thread per worker process
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h1_sliding_window.core import Policy, World, clairvoyant, score, simulate, stored_value

OUT = Path(__file__).parent / "results"
SETTINGS = {"base": {}, "flexible share 0.6": dict(share=0.6),
            "3x outages": dict(outage_scale=3.0)}
C = 0.03
MAIN = {
    "sliding, 24 h notice": Policy(c=C),
    "daily, 0-24 h notice, keep level": Policy(1, 24, "keep", C),
    "daily, 0-24 h notice, fixed value": Policy(1, 24, "value", C),
    "daily, 24-48 h notice": Policy(24, 24, "value", C),
    "sliding, 1 h notice + forecast": Policy(1, 1, "indicative", C),
}
MORE = {
    "daily, 0-24 h notice + forecast": Policy(1, 24, "indicative", C),
    "sliding, 6 h notice + forecast": Policy(6, 1, "indicative", C),
    "sliding, 24 h notice + forecast": Policy(24, 1, "indicative", C),
    "sliding, keep level": Policy(24, 1, "keep", C),
    "sliding, stored energy worth 0": Policy(24, 1, "free", C),
    "sliding, c = 0.01": Policy(c=0.01),
    "sliding, c = 0.1": Policy(c=0.1),
    "sliding, c = 0.3": Policy(c=0.3),
    "sliding, yesterday anchor, c = 0.03": Policy(c=C, anchor="yesterday"),
    "sliding, yesterday anchor, c = 0.3": Policy(c=0.3, anchor="yesterday"),
}


def job(args):
    setting, name, seed, days = args
    w = World(seed, days=days, **SETTINGS[setting])
    v = stored_value(w)
    if name == "clairvoyant":
        idle = w.realized(0, w.hours).cost(np.zeros(w.hours))
        return dict(setting=setting, policy=name, seed=seed, gain=idle - clairvoyant(w, v))
    r = score(w, simulate(w, {**MAIN, **MORE}[name], v), v)
    return dict(setting=setting, policy=name, seed=seed, days=days, **r)


def ratio(num, den):
    """Ratio of sums with a jackknife standard error over seeds."""
    est, m = num.sum() / den.sum(), num.size
    loo = (num.sum() - num) / (den.sum() - den)
    return est, float(np.sqrt((m - 1) / m * ((loo - loo.mean()) ** 2).sum()))


def summarize(rows):
    out = ["# H1: final prices on a sliding window", "",
           "Captured: ratio of sums over seeds, jackknife standard error. Difference: captured"
           " share minus that of the sliding window with 24 h notice, on the same seeds. Losses"
           " are cumulative extra costs of the worst prosumer over all seeds (cu).", ""]
    seeds = sorted({r["seed"] for r in rows})
    get = lambda s, p, key: np.array([next(r[key] for r in rows if r["setting"] == s
                                           and r["policy"] == p and r["seed"] == z) for z in seeds])
    for setting in SETTINGS:
        names = [n for n in {**MAIN, **MORE}
                 if any(r["setting"] == setting and r["policy"] == n for r in rows)]
        if not names:
            continue
        gain = get(setting, "clairvoyant", "gain")
        ref = get(setting, names[0], "saving")
        out += [f"## {setting}", "",
                "| Policy | Captured | Difference | Worse off at the end | Worst loss at any time |"
                " Worst loss at the end | ISO profit per day | Plan revision (kWh/prosumer) |",
                "|---|---|---|---|---|---|---|---|"]
        for n in names:
            s = get(setting, n, "saving")
            est, se = ratio(s, gain)
            d, dse = ratio(s - ref, gain)
            days = get(setting, n, "days")
            out.append(f"| {n} | {est:.3f} ({se:.3f}) | {d:+.3f} ({dse:.3f}) |"
                       f" {get(setting, n, 'worse_off').mean():.1%} |"
                       f" {get(setting, n, 'worst_ever').max():.2f} |"
                       f" {get(setting, n, 'worst_final').max():.2f} |"
                       f" {(get(setting, n, 'profit') / days).mean():.1f} |"
                       f" {get(setting, n, 'revision').mean():.2f} |")
        out.append("")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    seeds, days = (2, 2) if a.quick else (a.seeds, a.days)
    jobs = [(s, p, 900 + z, days) for s in SETTINGS for z in range(seeds)
            for p in ["clairvoyant", *MAIN, *(MORE if s == "base" and not a.quick else ())]]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(job, jobs))
    text = summarize(rows)
    if not a.quick:
        OUT.mkdir(exist_ok=True)
        (OUT / "runs.json").write_text(json.dumps(rows))
        (OUT / "summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
