"""
Aggregate the R2 cluster runs: training-time violations and held-out evaluation.

Run after the SLURM arrays finish:  python -m research.r2_rp_shield.summarize
Writes results/summary.md.
"""

import json
import pathlib
from collections import defaultdict

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent / "results"


def main():
    train_rows, eval_rows = [], defaultdict(lambda: defaultdict(list))
    skipped = []
    for run in sorted(p for p in OUT.iterdir() if p.is_dir()):
        if (run / "SKIPPED.txt").exists():
            skipped.append(run.name)
            continue
        log = run / "training_log.json"
        if log.exists():
            rows = json.loads(log.read_text())
            if rows:
                last = rows[-1]
                train_rows.append((run.name, last["steps"], last["violations"],
                                   last["fallbacks"],
                                   1000.0 * last["violations"] / max(last["steps"], 1)))
        ev = run / "evaluation.json"
        if ev.exists():
            data = json.loads(ev.read_text())
            method = run.name.rsplit("_s", 1)[0]
            for shift, per in data["results"].items():
                for name, runs in per.items():
                    key = method if name == "learned" else name
                    eval_rows[shift][key] += runs
    lines = ["# R2: safe RL with a revealed-preference shield", "",
             "## Training-time constraint violations (anytime safety)", "",
             "| run | steps | violations | fallbacks | violations per 1000 steps |",
             "|---|---|---|---|---|"]
    lines += [f"| {n} | {s} | {v} | {f} | {r:.2f} |" for n, s, v, f, r in train_rows]
    if skipped:
        lines += ["", "Skipped (MPAC not plugged in): " + ", ".join(skipped)]
    for shift, per in eval_rows.items():
        lines += ["", f"## Held-out evaluation: {shift}", "",
                  "| policy | runs | mean ISO cost (cu) | violations | fallbacks | mean welfare gap |",
                  "|---|---|---|---|---|---|"]
        for name, runs in sorted(per.items()):
            if not runs:
                continue
            lines.append(f"| {name} | {len(runs)} | {np.mean([r['iso_cost'] for r in runs]):.2f} | "
                         f"{sum(r['violations'] for r in runs)} | "
                         f"{sum(r['fallbacks'] for r in runs)} | "
                         f"{np.nanmean([r['mean_gap'] for r in runs]):.3f} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
