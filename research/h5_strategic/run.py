"""
H5 experiment: five guarantees, several baseline rules, prosumers that look ahead or not.

    python -m research.h5_strategic.run --days 120 --shares 0.3 0.6 --seeds 10 --workers 6
    python -m research.h5_strategic.run --table            # rebuild results/summary.md

Every finished case is one line of results/runs.jsonl. A rerun skips the lines that exist, so
runs can be stopped, split and moved to the cluster (slurm/run.sbatch).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic.core import Design, World, play

OUT = Path(__file__).parent / "results"
DESIGNS = {
    "known": Design(known=True),                            # a separate battery meter
    "frozen": Design(),
    "frozen, half power": Design(power=0.5),
    "frozen, quarter power": Design(power=0.25),
    "own 30": Design(every=30),
    "own 90": Design(every=90, window=2),
    "own 30, half power": Design(every=30, power=0.5),
    "own 30, quarter power": Design(every=30, power=0.25),
    "peers 30": Design(every=30, w=0.0, group=10),
    "peers 30, half power": Design(every=30, w=0.0, group=10, power=0.5),
    "mixed 30": Design(every=30, w=0.2, group=10),
}
BEHAVIOURS = ("day", "rule", "alone", "whole", "half", "coalition")


def relevant(design, behaviour):
    d = DESIGNS[design]
    if behaviour in ("rule", "alone", "half"):
        return d.every > 0 and d.w > 0
    if behaviour == "coalition":
        return d.group > 0
    return True


def case(key):
    seed, n, days, share, drift, wear, name, behaviour = key
    world, d = World(seed, n=n, days=days, share=share, drift=drift, wear=wear), DESIGNS[name]
    who, rounds, members = ["day"] * n, 3, ()
    if behaviour in ("rule", "whole"):
        who = [behaviour] * n
    elif behaviour == "alone":                              # first round: nobody else has moved
        who, rounds = ["whole"] * n, 1
    elif behaviour == "half":
        who = ["whole" if i % 2 else "day" for i in range(n)]
    elif behaviour == "coalition":                          # everyone, counting each other's bills
        members = tuple(range(n))
    r = play(world, d, who, rounds, members)
    out = {k: r[k] for k in ("profit", "gain", "eue", "old_eue", "moved", "error", "gap")}
    out["extra"] = np.round(r["extra"], 5).tolist()
    out["planner"] = [k != "day" or bool(members) for k in who]
    return dict(key=list(key), **out)


def load(out):
    f = out / "runs.jsonl"
    rows = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
    return {tuple(r["key"]): r for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--days", type=int, nargs="+", default=[120])
    ap.add_argument("--shares", type=float, nargs="+", default=[0.3])
    ap.add_argument("--drifts", type=float, nargs="+", default=[0.25])
    ap.add_argument("--wears", type=float, nargs="+", default=[1.0])
    ap.add_argument("--designs", nargs="+", default=list(DESIGNS))
    ap.add_argument("--behaviours", nargs="+", default=["day", "whole"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not a.table:
        done = load(a.out)
        keys = [(s, a.n, d, sh, dr, w, name, b) for d in a.days for dr in a.drifts for w in a.wears
                for sh in a.shares for s in range(a.first_seed, a.first_seed + a.seeds)
                for name in a.designs for b in a.behaviours if relevant(name, b)]
        keys = [k for k in keys if k not in done]
        print(len(keys), "cases", flush=True)
        with ProcessPoolExecutor(a.workers) as pool, open(a.out / "runs.jsonl", "a") as f:
            for job in as_completed([pool.submit(case, k) for k in keys]):
                f.write(json.dumps(job.result()) + "\n")
                f.flush()
    from research.h5_strategic.table import write
    write(load(a.out), a.out)


if __name__ == "__main__":
    main()
