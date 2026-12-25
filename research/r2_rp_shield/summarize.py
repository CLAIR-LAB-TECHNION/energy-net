"""
Aggregate the R2 cluster runs: training-time violations and held-out evaluation.

Run after the SLURM arrays finish:  python -m research.r2_rp_shield.summarize
Writes results/summary.md.

Runs are named <method>_<days>_s<seed>. Every table is split by day type (stationary or
drift), because the baselines (cpr, fixed:*, shield:*, hindsight) are evaluated inside each
run directory on that run's day type: pooling the two day types would compare a learner on
one day type with baselines averaged over both. Evaluation columns are means per evaluated
market, so a baseline that every run directory re-evaluates is not counted several times.
"""

import json
import pathlib
import re
from collections import defaultdict

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent / "results"


RUN_NAME = re.compile(r"^(?P<method>.+)_(?P<days>[a-z]+)_s(?P<seed>\d+)$")


def split_run_name(name: str):
    """'ppo_shield_drift_s3' -> ('ppo_shield', 'drift', 3). None for other names
    (quick runs, custom --tag), which the summary leaves out."""
    m = RUN_NAME.match(name)
    return (m["method"], m["days"], int(m["seed"])) if m else None


def main(out: pathlib.Path = OUT):
    train_rows = []
    eval_rows = defaultdict(lambda: defaultdict(list))   # (days, shift) -> policy -> runs
    skipped, ignored = [], []
    for run in sorted(p for p in out.iterdir() if p.is_dir()):
        parsed = split_run_name(run.name)
        if parsed is None:
            ignored.append(run.name)
            continue
        if (run / "SKIPPED.txt").exists():
            skipped.append(run.name)
            continue
        method, days, seed = parsed
        log = run / "training_log.json"
        if log.exists():
            rows = json.loads(log.read_text())
            if rows:
                last = rows[-1]
                train_rows.append((method, days, seed, last["steps"], last["violations"],
                                   last["fallbacks"],
                                   1000.0 * last["violations"] / max(last["steps"], 1)))
        ev = run / "evaluation.json"
        if ev.exists():
            data = json.loads(ev.read_text())
            for shift, per in data["results"].items():
                for name, runs in per.items():
                    key = f"learned:{method}" if name == "learned" else name
                    eval_rows[(days, shift)][key] += runs

    lines = ["# R2: safe RL with a revealed-preference shield", "",
             "## Training-time constraint violations (anytime safety)", "",
             "| method | days | seed | steps | violations | fallbacks | violations per 1000 steps |",
             "|---|---|---|---|---|---|---|"]
    lines += [f"| {m} | {d} | {s} | {st} | {v} | {f} | {r:.2f} |"
              for m, d, s, st, v, f, r in sorted(train_rows)]
    groups = defaultdict(list)
    for m, d, _, st, v, f, r in train_rows:
        groups[(m, d)].append((r, 100.0 * f / max(st, 1)))
    if groups:
        lines += ["", "### Per method and day type, over seeds", "",
                  "| method | days | seeds | violations per 1000 steps: mean (min-max) "
                  "| fallback share of steps (%) |", "|---|---|---|---|---|"]
        for (m, d), vals in sorted(groups.items()):
            rates, fb = np.array([x[0] for x in vals]), np.array([x[1] for x in vals])
            lines.append(f"| {m} | {d} | {len(vals)} | {rates.mean():.1f} "
                         f"({rates.min():.1f}-{rates.max():.1f}) | {fb.mean():.1f} |")
    if skipped:
        lines += ["", "Skipped (MPAC not plugged in): " + ", ".join(skipped)]
    if ignored:
        lines += ["", "Not summarized (name is not <method>_<days>_s<seed>): " + ", ".join(ignored)]

    for (days, shift), per in sorted(eval_rows.items()):
        lines += ["", f"## Held-out evaluation: {days} days, {shift} shift", "",
                  "| policy | markets | mean ISO cost (cu) | sd over markets "
                  "| violations per market | fallbacks per market | mean welfare gap |",
                  "|---|---|---|---|---|---|---|"]
        for name, runs in sorted(per.items()):
            if not runs:
                continue
            cost = np.array([r["iso_cost"] for r in runs])
            lines.append(f"| {name} | {len(runs)} | {cost.mean():.2f} | {cost.std():.2f} | "
                         f"{np.mean([r['violations'] for r in runs]):.2f} | "
                         f"{np.mean([r['fallbacks'] for r in runs]):.2f} | "
                         f"{np.nanmean([r['mean_gap'] for r in runs]):.3f} |")
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
