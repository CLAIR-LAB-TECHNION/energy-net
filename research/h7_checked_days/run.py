"""
H7 experiment: announced days, secret checks and a fine (README.md).

    python -m research.h7_checked_days.run --settings year --seeds 0 --workers 5
    python -m research.h7_checked_days.run --table

Every finished case is one line of results/runs.jsonl. A rerun skips the lines that exist.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic import core
from research.h5_strategic.core import Design
from research.h7_checked_days.model import CheckedWorld, Rule, play

OUT = Path(__file__).parent / "results"
SETTINGS = {"year": (360, 30), "new": (120, 10)}            # days, days in a block
# expected fine per kWh of distance that just stops inflation: spread / (1 + efficiency)
RAW = {0.3: 0.13, 0.6: 0.08}
RULES = {
    "announced, constant trust": Rule(),
    "announced, growing trust": Rule(grow=3),
    "secret, constant trust": Rule(source="secret", trust=0.6),
    "secret, growing trust": Rule(source="secret", trust=0.6, grow=3),
    "announced + fine on hourly distance": Rule(raw=1.0),   # replaced by RAW[share]
    "daily totals only": Rule(source="none", level=True, checks=0),
    "daily totals + announced, no fine": Rule(level=True),
    "daily totals + announced + fine, 4 secret checks": Rule(level=True, fine=1.0),
    "daily totals + announced + fine, checked daily": Rule(level=True, fine=1.0, checks=0),
    # added after the first market (year, seed 0) was seen, see README 5
    "announced, constant trust 0.61": Rule(trust=0.61),     # the mean of the growing trust
    "secret, constant trust 0.37": Rule(source="secret", trust=0.37),
    "split baseline, no fine": Rule(level=True, split=True),
    "split baseline + fine, 4 secret checks": Rule(level=True, split=True, fine=1.0),
    "split baseline + fine, checked daily": Rule(level=True, split=True, fine=1.0, checks=0),
    # at 1.0 a planner does not mind passing the tolerance, above 1.0 it loses by doing so
    "split baseline + fine x1.25, 4 secret checks": Rule(level=True, split=True, fine=1.25),
    "split baseline + fine x1.25, checked daily": Rule(level=True, split=True, fine=1.25, checks=0),
}
EXTRA = {                                                   # cluster only
    "announced, trust 0.25": Rule(trust=0.25),
    "secret, constant trust 0.3": Rule(source="secret", trust=0.3),
    "split baseline + fine, checked daily, tolerance 0.1":
        Rule(level=True, split=True, fine=1.0, checks=0, tol=0.1),
    "split baseline + fine, checked daily, tolerance 0.4":
        Rule(level=True, split=True, fine=1.0, checks=0, tol=0.4),
}
OPEN = {                                                    # README 5b: nothing to hide
    "all days, trust 0.6": Rule(source="secret", trust=0.6, checks=0, rest=False),
    "all days, trust 0.37": Rule(source="secret", trust=0.37, checks=0, rest=False),
    "all days, trust 0.3": Rule(source="secret", trust=0.3, checks=0, rest=False),
    "daily totals only, no day off": Rule(source="none", level=True, checks=0, rest=False),
    "secret, trust 0.37, no day off": Rule(source="secret", trust=0.37, rest=False),
    "all days, trust 0.37, one day off": Rule(source="secret", trust=0.37, checks=0),
    # the amount from daily totals, the hours from the average of all days
    "daily totals + all days, trust 0.37":
        Rule(source="secret", level=True, trust=0.37, checks=0, rest=False),
    "daily totals + all days, trust 0.6":
        Rule(source="secret", level=True, trust=0.6, checks=0, rest=False),
    # Muthirayan and Khargonekar, tariff (7) of the proposal
    "regression on price, all days": Rule(source="regression", checks=0, rest=False),
}
BASE = {"separate battery meter": Design(known=True), "never updated": Design()}
KEEP = ("profit", "gain", "eue", "old_eue", "error", "gap")


def case(key):
    """key = setting, profile drift, share, seed, rule, behaviour."""
    from dataclasses import replace
    setting, profile, share, seed, name, behaviour = key
    days, L = SETTINGS[setting]
    world = CheckedWorld(seed, days=days, share=share, profile=profile, new=setting == "new")
    if name in BASE:
        r = core.play(world, BASE[name], [behaviour] * world.n)
        r.update(moved=0.0, fine=0.0, fined=np.zeros(world.n),
                 used=float(np.abs(r["b"]).sum() / (world.n * days)))
    else:
        rule = (RULES | EXTRA | OPEN)[name]
        r = play(world, replace(rule, raw=RAW[share]) if rule.raw else rule, behaviour, L)
    return dict(key=list(key), extra=np.round(r["extra"], 5).tolist(),
                fined=np.round(r["fined"], 5).tolist(),
                **{k: float(r[k]) for k in KEEP + ("moved", "fine", "used")})


def keys(settings, profiles, shares, seeds, extra):
    names = list(BASE) + list(RULES) + (list(EXTRA) if extra else [])
    return [(t, p, sh, s, name, b) for t in settings for p in profiles for s in seeds
            for sh in shares for name in names for b in ("day", "whole")
            if not (name == "separate battery meter" and b == "whole")]


def load(out, pattern="runs*.jsonl"):
    rows = []
    for f in sorted(out.glob(pattern)):
        for x in f.read_text().splitlines():
            if x.startswith("{") and x.endswith("}"):       # a killed task may leave half a line
                rows.append(json.loads(x))
    return {tuple(r["key"]): r for r in rows}


def table(res, out):
    lines = ["# H7: results", "", "Written by `run.py --table`. 20 prosumers per market. Money in cu"
             " per prosumer and day, energy in kWh per prosumer and day. Rules: README.md.", "",
             "- **Day / plan:** prosumers that plan day by day / the whole program.",
             "- **Discount:** smallest flat amount with at most 5% of prosumers worse off under either"
             " behaviour, with hindsight.",
             "- **Profit after protection:** ISO profit (with fines) minus the discount. In brackets:"
             " lowest and highest market.",
             "- **Gain:** welfare gain, share of a separate battery meter with day-by-day prosumers.",
             "- **Moved:** how far battery use moved the baselines. **Error:** distance of the"
             " baseline from the net load.",
             "- **Fines:** average paid, and share of prosumers fined more than 0.01 per day.", ""]
    for setting, profile in sorted({k[:2] for k in res}, reverse=True):
        for share in sorted({k[2] for k in res if k[:2] == (setting, profile)}):
            here = {k[3:]: r for k, r in res.items() if k[:3] == (setting, profile, share)}
            names = [n for n in [*BASE, *RULES, *EXTRA] if any(k[1] == n for k in here)]
            need = [(n, b) for n in names for b in ("day", "whole") if n != "separate battery meter"]
            seeds = [s for s in sorted({k[0] for k in here})
                     if all((s, n, b) in here for n, b in need + [("separate battery meter", "day")])]
            if not seeds:
                continue
            g = lambda n, b: [here[s, n, b] for s in seeds]
            avg = lambda rs, k: np.mean([r[k] for r in rs])
            ref = avg(g("separate battery meter", "day"), "gain")
            lines += [f"## {'One year' if setting == 'year' else 'New prosumers'}, profile drift"
                      f" {profile:.0%}, flexible share {share}: {len(seeds)} markets", "",
                      f"Separate battery meter: profit {avg(g('separate battery meter', 'day'), 'profit'):.2f},"
                      f" gain {ref:.2f} cu.", "",
                      "| Rule | Discount | Profit after protection, day | plan | Gain, day | plan |"
                      " Moved, plan | Error, day / plan | Fines, day | plan | Pass |",
                      "|---|---|---|---|---|---|---|---|---|---|---|"]
            for n in names[1:]:
                rs = {b: g(n, b) for b in ("day", "whole")}
                m = max(0.0, *(np.quantile(np.concatenate([r["extra"] for r in x]), 0.95)
                               for x in rs.values()))
                ok = all(avg(x, "gain") >= 0.9 * ref and avg(x, "profit") >= m
                         and avg(x, "eue") <= 1e-6 for x in rs.values())
                after = {b: [r["profit"] - m for r in x] for b, x in rs.items()}
                money = lambda a: f"**{np.mean(a):.2f}** ({min(a):.2f} to {max(a):.2f})"
                fined = lambda x: f"{avg(x, 'fine'):.2f} ({np.mean(np.concatenate([r['fined'] for r in x]) > 0.01):.0%})"
                lines.append(f"| {n} | {m:.2f} | {money(after['day'])} | {money(after['whole'])} |"
                             f" {avg(rs['day'], 'gain') / ref:.0%} | {avg(rs['whole'], 'gain') / ref:.0%} |"
                             f" {avg(rs['whole'], 'moved'):.1f} | {avg(rs['day'], 'error'):.1f} /"
                             f" {avg(rs['whole'], 'error'):.1f} | {fined(rs['day'])} |"
                             f" {fined(rs['whole'])} | {'yes' if ok else 'no'} |")
            lines.append("")
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=["year"])
    ap.add_argument("--profiles", nargs="+", type=float, default=[0.25])
    ap.add_argument("--shares", nargs="+", type=float, default=[0.3, 0.6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--extra", action="store_true", help="also the rules in EXTRA")
    ap.add_argument("--reference", action="store_true",
                    help="only the separate battery meter with prosumers that plan the program")
    ap.add_argument("--open", action="store_true",
                    help="only the rules in OPEN with prosumers that plan the program")
    ap.add_argument("--rules", nargs="+", help="only these names")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--file", default="runs.jsonl", help="must start with runs")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.table:
        done = load(OUT, a.file)
        todo = [(t, p, sh, s, "separate battery meter", "whole") for t in a.settings
                for p in a.profiles for s in a.seeds for sh in a.shares] if a.reference else \
            [(t, p, sh, s, n, "whole") for t in a.settings for p in a.profiles for s in a.seeds
             for sh in a.shares for n in OPEN] if a.open else \
            keys(a.settings, a.profiles, a.shares, a.seeds, a.extra)
        todo = [k for k in todo if k not in done and (not a.rules or k[4] in a.rules)]
        todo.sort(key=lambda k: (k[5] == "day", "secret, " not in k[4]))    # slow ones first
        print(len(todo), "cases", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, open(OUT / a.file, "a") as f:
            f.write("\n")                                   # ends a half line, if there is one
            jobs = {pool.submit(case, k): k for k in todo}
            for job in as_completed(jobs):
                if job.exception():                         # keep the other cases
                    print("FAILED", jobs[job], job.exception(), flush=True)
                    continue
                f.write(json.dumps(job.result()) + "\n")
                f.flush()
    if a.table or a.file == "runs.jsonl":                   # not from parallel cluster tasks
        table(load(OUT), OUT)


if __name__ == "__main__":
    main()
