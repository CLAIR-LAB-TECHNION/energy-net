"""
H6 experiment: secret measuring days (README.md).

    python -m research.h6_secret_days.run --part main --workers 5
    python -m research.h6_secret_days.run --table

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
from research.h5_strategic.core import Design, World
from research.h6_secret_days import secret

OUT = Path(__file__).parent / "results"
#           days, days in a block, markets
SETTINGS = {"year": (360, 30, 3), "new": (120, 10, 5)}
KEEP = ("profit", "gain", "eue", "old_eue", "moved", "error", "used", "gap")


def make(setting, seed, share):
    world = World(seed, days=SETTINGS[setting][0], share=share)
    if setting == "new":                                    # no history: the class average
        world.frozen = np.repeat(world.frozen.mean(0)[None], world.n, axis=0)
    return world


def case(key):
    """key = setting, seed, share, rule, trust, behaviour. rule: "secret" (this folder),
    "secret*" (prices from the true total load), or an H5 rule "meter", "first", "known"."""
    setting, seed, share, rule, trust, behaviour = key
    world, L = make(setting, seed, share), SETTINGS[setting][1]
    if rule.startswith("secret"):
        r = secret.play(world, Design(w=trust), behaviour, L, true_load=rule == "secret*")
    else:
        d = {"meter": Design(known=True), "first": Design(), "known": Design(every=L, w=trust)}[rule]
        r = core.play(world, d, [behaviour] * world.n)
        r["used"] = float(np.abs(r["b"]).sum() / (world.n * world.days))
    return dict(key=list(key), extra=np.round(r["extra"], 5).tolist(), **{k: r[k] for k in KEEP})


def keys(part, seeds=None):
    out = []
    for setting, (_, _, n) in SETTINGS.items():
        for seed in range(seeds or n):
            for share in (0.3, 0.6):
                add = lambda *x: out.append((setting, seed, share) + x)
                if part == "main":
                    for b in ("day", "secret", "told"):
                        add("secret", 1.0, b)
                    add("meter", 1.0, "day")
                    for rule in ("first", "known"):
                        add(rule, 1.0, "day")
                        add(rule, 1.0, "whole")
                else:
                    for b in ("day", "secret"):
                        for trust in (0.5, 0.25):
                            add("secret", trust, b)
                        add("secret*", 1.0, b)
    return out


def load():
    f = OUT / "runs.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return {tuple(r["key"]): r for r in rows}


NAMES = {"first": "never updated", "known": "known days", "secret": "secret days",
         "secret*": "secret days, true load forecast"}


def table(res):
    lines = ["# H6: results", "", "Written by `run.py --table`. 20 prosumers. Money in cu per prosumer"
             " and day, energy in kWh per prosumer and day. Ranges are over the markets.", "",
             "- **Discount:** smallest flat amount that leaves at most 5% of prosumers worse off under"
             " either behaviour (day by day, or the planner of the row).",
             "- **Gain:** welfare gain, as a share of a separate battery meter with day-by-day"
             " prosumers.",
             "- **Moved:** distance between the baseline and the one without any battery use on"
             " measuring days. It includes the normal use of the battery.",
             "- **Error:** distance between the baseline and the true net load.",
             "- **Worse off:** prosumers that pay over 0.01 more than under the old tariff, before"
             " the discount.",
             "- **Pass:** the rule of README.md. It needs both behaviours.", ""]
    for setting, (days, L, _) in SETTINGS.items():
        seeds = sorted({k[1] for k in res if k[0] == setting})
        lines += [f"## {'One year' if setting == 'year' else 'New prosumers'}: {days} days, one"
                  f" measuring day in {L}, {len(seeds)} markets", "",
                  "| Share | Baseline | Trust | Prosumers | ISO profit | Discount | Profit after"
                  " protection (range) | Gain | Unserved energy, change | Battery use | Moved |"
                  " Error | Worse off | Pass |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for share in (0.3, 0.6):
            get = lambda *x: [res[(setting, s, share) + x] for s in seeds
                              if (setting, s, share) + x in res]
            q = lambda rs: max(np.quantile(np.concatenate([r["extra"] for r in rs]), 0.95), 0)
            mean = lambda rs, k: np.mean([r[k] for r in rs])
            ref = get("meter", 1.0, "day")
            lines.append(f"| {share} | separate battery meter | | day by day |"
                         f" {mean(ref, 'profit'):.2f} | | | {mean(ref, 'gain'):.2f} cu = 100% |"
                         f" {mean(ref, 'eue') / mean(ref, 'old_eue'):+.0%} | {mean(ref, 'used'):.1f}"
                         " | | | | |")
            for rule, trust in (("first", 1.0), ("known", 1.0), ("secret", 1.0), ("secret", 0.5),
                                ("secret", 0.25), ("secret*", 1.0)):
                day = get(rule, trust, "day")
                for b, name in (("day", "day by day"), ("whole", "plan ahead"),
                                ("secret", "plan ahead"), ("told", "plan ahead, told the days")):
                    rs = get(rule, trust, b)
                    if not rs:
                        continue
                    plans = "whole" if rule in ("first", "known") else "secret" if b == "day" else b
                    other = get(rule, trust, plans)
                    m = max(q(day), q(other)) if other else q(day)
                    after = [r["profit"] - m for r in rs]
                    ok = [mean(x, "gain") >= 0.9 * mean(ref, "gain") and mean(x, "profit") >= m
                          and mean(x, "eue") <= 0 for x in (day, other or day)]
                    verdict = "" if b == "day" else "yes" if all(ok) else "no"
                    lines.append(
                        f"| {share} | {NAMES[rule]} | {'' if rule == 'first' else trust} | {name} |"
                        f" {mean(rs, 'profit'):.2f} | {m:.2f} | **{np.mean(after):.2f}**"
                        f" ({min(after):.2f} to {max(after):.2f}) |"
                        f" {mean(rs, 'gain') / mean(ref, 'gain'):.0%} |"
                        f" {mean(rs, 'eue') / mean(rs, 'old_eue'):+.0%} | {mean(rs, 'used'):.1f} |"
                        f" {mean(rs, 'moved'):.1f} | {mean(rs, 'error'):.1f} |"
                        f" {np.mean(np.concatenate([r['extra'] for r in rs]) > 0.01):.0%} |"
                        f" {verdict} |")
        lines.append("")
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("main", "trust"), nargs="+", default=["main"])
    ap.add_argument("--seeds", type=int, default=None, help="markets per setting")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if not a.table:
        done = load()
        todo = [k for p in a.part for k in keys(p, a.seeds) if k not in done]
        todo.sort(key=lambda k: (k[5] not in ("secret", "told"), k[0] == "new"))   # slow ones first
        print(len(todo), "cases", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, open(OUT / "runs.jsonl", "a") as f:
            for job in as_completed([pool.submit(case, k) for k in todo]):
                f.write(json.dumps(job.result()) + "\n")
                f.flush()
    table(load())


if __name__ == "__main__":
    main()
