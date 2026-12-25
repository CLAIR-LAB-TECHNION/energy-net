"""
What the anchored tariff misses, with and without news, and with a rough or exact device model.

    python -m research.h1_sliding_window.no_news --workers 6     # about 2 minutes

Without news (no outages, exact forecasts) the clairvoyant knows nothing the ISO does not
know, so the gap is the cost of the design: curvature, one price for all, device model.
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


def job(args):
    news, seed, share, c, model = args
    quiet = {} if news else dict(noise=0.0, outage_scale=0.0)
    w = World(seed, days=4, share=share, **quiet)
    v = stored_value(w)
    gain = w.realized(0, w.hours).cost(np.zeros(w.hours)) - clairvoyant(w, v)
    return dict(news=news, seed=seed, share=share, c=c, model=model, gain=gain,
                saving=score(w, simulate(w, Policy(24, 24, "value", c, model=model), v), v)["saving"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    grid = [(n, s, c, m) for n in (False, True) for s in (0.3, 0.6) for m in ("pooled", "true")
            for c in (0.003, 0.01, 0.03, 0.1)]
    jobs = [(n, 3000 + z, s, c, m) for n, s, c, m in grid for z in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(job, jobs))
    lines = ["# Which part of the gap is design, device model or news", "",
             f"{a.seeds} seeds, 4 days, prices posted daily 24 to 48 hours ahead. Missed share of"
             " the clairvoyant gain, ratio of sums, jackknife standard error. 'No news': no"
             " outages and exact forecasts. 'Pooled': the ISO models one battery of the fleet's"
             " size. 'True': it knows every battery.", "",
             "| News | Flexible share | Device model | c = 0.003 | c = 0.01 | c = 0.03 | c = 0.1 |",
             "|---|---|---|---|---|---|---|"]
    cells = []
    for n, s, c, m in grid:
        g, x = (np.array([r[k] for r in rows if (r["news"], r["share"], r["c"], r["model"])
                          == (n, s, c, m)]) for k in ("gain", "saving"))
        loo = 1 - (x.sum() - x) / (g.sum() - g)
        se = np.sqrt((len(g) - 1) / len(g) * ((loo - loo.mean()) ** 2).sum())
        cells.append(f"{1 - x.sum() / g.sum():.1%} ({se:.1%})")
        if len(cells) == 4:
            lines.append(f"| {'yes' if n else 'no'} | {s} | {m} | " + " | ".join(cells) + " |")
            cells = []
    text = "\n".join(lines) + "\n"
    (OUT / "no_news_runs.json").write_text(json.dumps(rows))
    (OUT / "no_news.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
