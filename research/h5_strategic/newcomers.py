"""
Exploratory, not part of the fixed pass/fail rule: prosumers without any history.

    python -m research.h5_strategic.newcomers --seeds 6 --workers 2 [--days 360 --cases month]

Nobody has readings from before the program, so the baseline starts from a class average:
  class        the average net load of all prosumers, for everyone, for ever
  class+size   the same shape scaled to each prosumer's consumption (needs its size)
  own K        corrected by own readings on one day in every K (mean of the last five)
  first month  28 days on the old tariff, then the baseline is frozen at the class average plus
               the mean surprise of those days. Prosumers know this in advance
  opt-out      a prosumer stays on the old tariff if the program would cost it more. It knows
               the outcome of the whole program, and leaving is repeated until nobody wants to
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic import core
from research.h5_strategic.core import Design, World, play

MONTH = 28
FIRST = Design(every=10 ** 6, window=MONTH)
#        name, design, plan, scaled to size, first month, opt-out
CASES = [("known", Design(known=True), "day", 0, 0, 0),
         ("class", Design(), "day", 0, 0, 0),
         ("class, half power", Design(power=0.5), "day", 0, 0, 0),
         ("class, quarter power", Design(power=0.25), "day", 0, 0, 0),
         ("class+size", Design(), "day", 1, 0, 0),
         ("class, own 30", Design(every=30), "day", 0, 0, 0),
         ("class, own 30", Design(every=30), "whole", 0, 0, 0),
         ("class, own 10", Design(every=10), "day", 0, 0, 0),
         ("class, own 10", Design(every=10), "whole", 0, 0, 0),
         ("first month", FIRST, "day", 0, 1, 0),
         ("first month", FIRST, "whole", 0, 1, 0),
         ("first month, half power", Design(every=10 ** 6, window=MONTH, power=0.5), "whole",
          0, 1, 0),
         ("class, opt-out", Design(), "day", 0, 0, 1),
         ("class+size, opt-out", Design(), "day", 1, 0, 1),
         ("class+size, half power, opt-out", Design(power=0.5), "day", 1, 0, 1)]


class Fixed(core.Schedule):
    """Everybody is on the old tariff for the first ``month`` days, those in ``out`` always."""

    month, out = 0, ()

    def __init__(self, world, design):
        super().__init__(world, design)
        self.measured[:] = False
        self.measured[:, :self.month] = True
        self.measured[list(self.out)] = True
        self.epoch = np.cumsum(self.measured, 1) - self.measured


def simulate(w, design, plan, month=0, out=()):
    Fixed.month, Fixed.out, keep = month, out, core.Schedule
    core.Schedule = Fixed if month or len(out) else keep
    try:
        return play(w, design, [plan] * w.n)
    finally:
        core.Schedule = keep


def job(a):
    seed, days, share, k = a
    _, design, plan, sized, month, leave = CASES[k]
    w = World(seed, days=days, share=share)
    scale = w.size / w.size.mean() if sized else np.ones(w.n)
    w.frozen = scale[:, None, None] * w.frozen.mean(0)
    out = np.array([], int)
    r = simulate(w, design, plan, MONTH * month)
    while leave:
        worse = np.flatnonzero(r["extra"] > 1e-3)
        if not worse.size:
            break
        out = np.union1d(out, worse)
        if out.size == w.n:                                 # nobody is left, nothing happens
            r = dict(extra=np.zeros(w.n), profit=0.0, gain=0.0, eue=0.0, error=0.0)
            break
        r = simulate(w, design, plan, 0, out)
    return a, dict({k: r[k] for k in ("extra", "profit", "gain", "eue", "error")},
                   left=out.size / w.n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=6)
    ap.add_argument("--days", type=int, default=120)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--cases", default="", help="only cases whose name contains this, and known")
    a = ap.parse_args()
    use = [k for k, c in enumerate(CASES) if k == 0 or a.cases in c[0]]
    jobs = [(s, a.days, sh, k) for sh in (0.3, 0.6) for k in use for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as pool:
        res = list(pool.map(job, jobs))
    lines = [f"# H5, exploratory: prosumers without history ({a.days} days, 20 prosumers,"
             f" {a.seeds} seeds)", "", __doc__.split("\n\n")[2].strip(), "",
             "Money in cu per prosumer and day. Discount = smallest flat amount that leaves 5%"
             " worse off, chosen with hindsight.", "",
             "| Share | Baseline rule | Prosumers | Left the program | Worse off |"
             " Discount needed | ISO profit | Left after protection | Welfare gain |"
             " Baseline error (kWh/day) |", "|---|---|---|---|---|---|---|---|---|---|"]
    for sh in (0.3, 0.6):
        ref = np.mean([r["gain"] for j, r in res if j[2] == sh and j[3] == 0])
        for k in use:
            rs = [r for j, r in res if j[2] == sh and j[3] == k]
            ex = np.concatenate([r["extra"] for r in rs])
            m, p = max(np.quantile(ex, 0.95), 0), np.mean([r["profit"] for r in rs])
            g = np.mean([r["gain"] for r in rs])
            lines.append(f"| {sh} | {CASES[k][0]} | {CASES[k][2]} |"
                         f" {np.mean([r['left'] for r in rs]):.0%} | {np.mean(ex > 0.01):.0%} |"
                         f" {m:.2f} | {p:.2f} | {p - m:.2f} | {g:.2f} ({g / ref:.0%}) |"
                         f" {np.mean([r['error'] for r in rs]):.1f} |")
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    name = f"newcomers_{a.days}{'_' + a.cases.replace(' ', '_') if a.cases else ''}.md"
    (out / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
