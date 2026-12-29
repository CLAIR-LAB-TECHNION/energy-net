"""
H9: a trust that is computed from the battery size, without learning (README.md).

    python -m research.h9_computed_trust.run --kinds new --seeds 0 1 2 3 --rules "none 1, battery 0.37"
    python -m research.h9_computed_trust.run --table

The market, the best responses and the bills are those of h7_checked_days. New here: every
prosumer has its own trust, and a market can contain new prosumers next to others.
Every finished case is one line of results/runs*.jsonl. A rerun skips the lines that exist.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import copy
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from research.h5_strategic.core import T, Design, prices
from research.h7_checked_days import run as h7
from research.h7_checked_days.model import CheckedWorld, Checks, Rule, realized, score, whole

OUT = Path(__file__).parent / "results"
METER = "separate battery meter"
DAYS, L, PROFILE = 120, 10, 0.25
# trust by battery size (kWh): the last entry whose size is not above the battery counts
RULES = {
    "all 0.37": {0: 0.37},
    "none 1, battery 0.37": {0: 1.0, 1: 0.37},              # the rule that is tested
    "all 0.6": {0: 0.6},
    "all 0": {0: 0.0},                                      # daily totals only
    "none 1, battery 0": {0: 1.0, 1: 0.0},
    "none 1, battery 0.2": {0: 1.0, 1: 0.2},
    "none 1, battery 0.6": {0: 1.0, 1: 0.6},
    "none 1, falling with size": {0: 1.0, 1: 0.6, 9: 0.37, 13: 0.2},
}
STORED = {"all 0.37": "daily totals + all days, trust 0.37",  # the same rule in h7, all new
          "all 0.6": "daily totals + all days, trust 0.6",
          "all 0": "daily totals only, no day off"}


def market(kind, share, seed, **size):
    """(world, new [N]). kind "new": the market of h7, everybody is new. "mixed": a random half is
    new, and its first estimate is the average first estimate of the other half."""
    size = dict(days=DAYS, profile=PROFILE) | size
    world = CheckedWorld(seed, share=share, new=kind == "new", **size)
    new = np.ones(world.n, bool)
    if kind == "mixed":
        new = np.random.default_rng([seed, 53]).permutation(world.n) < world.n // 2
        world.alpha, world.beta, world.frozen = world.alpha.copy(), world.beta.copy(), world.frozen.copy()
        world.alpha[new], world.beta[new] = world.alpha[~new].mean(0), world.beta[~new].mean(0)
        world.frozen[new] = (world.alpha[new][:, None]
                             + world.beta[new][:, None] * world.sun[None, :, None])
    return world, new


def trusts(world, by_size):
    return [by_size[max(s for s in by_size if s <= cap + 1e-6)] for cap in world.bat.cap]


def play(world, new, trust, L, rounds=3):
    """h7's ``play`` for prosumers that plan the program, with one trust and one origin of the
    first estimate per prosumer."""
    n = world.n
    rules = [Rule(source="secret", level=True, trust=t, checks=0, rest=False) for t in trust]
    ck = {r: Checks(world, r, L) for r in set(rules)}
    views = []
    for i in range(n):                                      # level_map asks the world who is new
        views.append(copy(world))
        views[i].new = bool(new[i])
    base_of = lambda i, b, v: realized(views[i], rules[i], ck[rules[i]], i, b, v)
    idle = lambda v: np.stack([base_of(i, 0 * v, v)[0] for i in range(n)])
    rest = idle(np.zeros((world.days, T)))
    design = Design(c=rules[0].c)
    base, v, gap = rest, None, 0.0
    for _ in range(rounds):
        fresh = prices(world, design, base.sum(0))
        gap = 0.0 if v is None else float(np.abs(fresh - v).mean())
        v = fresh if v is None else 0.5 * (v + fresh)
        out = [whole(views[i], rules[i], ck[rules[i]], i, v)[:2] for i in range(n)]
        b, wear = np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
        both = [base_of(i, b[i], v) for i in range(n)]
        base, shift = np.stack([x[0] for x in both]), np.stack([x[1] for x in both])
    return score(world, rules[0], ck[rules[0]], v, b, wear, base, shift, rest, gap)


def case(key):
    kind, share, seed, name = key
    world, new = market(kind, share, seed)
    r = play(world, new, trusts(world, RULES[name]), L)
    per = lambda x: np.round(np.abs(x).sum(2).mean(1), 4).tolist()      # kWh per day, by prosumer
    return dict(key=list(key), new=new.tolist(), cap=world.bat.cap.tolist(),
                extra=np.round(r["extra"], 5).tolist(), errors=per(r["nhat"] - world.net),
                uses=per(r["b"]), **{k: float(r[k]) for k in h7.KEEP})


def load():
    return {tuple(r["key"]): r for f in sorted(OUT.glob("runs*.jsonl"))
            for x in f.read_text().splitlines() if x.startswith("{") and x.endswith("}")
            for r in [json.loads(x)]}


def rebates(rs):
    """One rebate for new prosumers and one for the others: the smallest amounts with which at most
    5% of each group pay more. Returns (rebate by group, [markets, N] rebate of each prosumer)."""
    x, new = np.array([r["extra"] for r in rs]), np.array([r["new"] for r in rs], bool)
    m = {g: max(0.0, float(np.quantile(x[new == g], 0.95))) for g in (True, False) if (new == g).any()}
    return m, np.vectorize(lambda g: m[bool(g)])(new)


def rows(kind, share, seeds, names, here, old):
    """The table of one kind of market: all rules on the same markets."""
    ref = [old["new", PROFILE, share, s, METER, "whole"]["gain"] for s in seeds]
    lines = [f"## {'All new' if kind == 'new' else 'Half new'}, flexible share {share}:"
             f" markets {', '.join(map(str, seeds))}", "",
             "| Trust | Rebate, new | others | Profit after rebates | by market | Gain |"
             " by market | Pay more, no battery | battery | Baseline error, no battery |"
             " battery | Goals |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n in names:
        rs = [here[s, n] for s in seeds]
        m, each = rebates(rs)
        left = np.array([r["profit"] for r in rs]) - each.mean(1)
        gain = np.array([r["gain"] for r in rs])
        none = np.array([r["cap"] for r in rs]) < 1e-6
        more = np.array([r["extra"] for r in rs]) > each + 1e-9
        err = None if rs[0]["errors"] is None else np.array([r["errors"] for r in rs])
        ok = gain.mean() >= 0.9 * np.mean(ref) and left.mean() >= 0 \
            and np.mean([r["eue"] for r in rs]) <= 1e-6
        show = lambda q: "-" if err is None else f"{err[q].mean():.1f}"
        other = f"{m[False]:.2f}" if False in m else "-"
        lines.append(f"| {n} | {m[True]:.2f} | {other} | {left.mean():.2f} |"
                     f" {' / '.join(f'{x:.2f}' for x in left)} | {gain.mean() / np.mean(ref):.1%} |"
                     f" {' / '.join(f'{g / q:.0%}' for g, q in zip(gain, ref))} |"
                     f" {more[none].sum()} of {none.sum()} | {more[~none].sum()} of"
                     f" {(~none).sum()} | {show(none)} | {show(~none)} | {'**yes**' if ok else 'no'} |")
    return lines + [""]


def table():
    res, old = load(), h7.load(h7.OUT, "runs_open*.jsonl") | h7.load(h7.OUT, "runs_reference*.jsonl")
    for (t, p, share, s, name, b), r in old.items():        # h7's fixed trusts, all prosumers new
        for mine, theirs in STORED.items():
            if (t, p, name, b) == ("new", PROFILE, theirs, "whole"):
                like = next((q for k, q in res.items() if k[:3] == ("new", share, s)), None)
                if like:
                    res.setdefault(("new", share, s, mine),
                                   r | dict(new=[True] * 20, cap=like["cap"], errors=None))
    lines = ["# H9: results", "", "Written by `run.py --table`. 120 days, 20 rational prosumers per"
             " market, all with the combined rule. Money in cu and energy in kWh, per prosumer and"
             " day. **Goals:** gain at least 90% of the separate battery meter, profit after the"
             " rebates at least 0, unserved energy not higher. The rebates are the smallest ones with"
             " which at most 5% of the new and of the other prosumers pay more.", ""]
    for kind in ("new", "mixed"):
        for share in (0.3, 0.6):
            here = {k[2:]: r for k, r in res.items() if k[:2] == (kind, share)}
            ran = {n: frozenset(s for s, m in here if m == n) for n in RULES}
            for group in sorted({g for g in ran.values() if g}, key=lambda g: (-len(g), sorted(g))):
                names = [n for n in RULES if ran[n] >= group]   # one table per set of markets
                if len(names) > 1:
                    lines += rows(kind, share, sorted(group), names, here, old)
    (OUT / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", nargs="+", choices=["new", "mixed"], default=["new", "mixed"])
    ap.add_argument("--shares", nargs="+", type=float, default=[0.3, 0.6])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--rules", nargs="+", choices=list(RULES), default=list(RULES))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--file", default="runs.jsonl", help="must start with runs")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if a.table:
        return table()
    done = load()
    todo = [k for s in a.seeds for kind in a.kinds for sh in a.shares for n in a.rules
            if (k := (kind, sh, s, n)) not in done]
    print(len(todo), "cases", flush=True)
    with ProcessPoolExecutor(a.workers) as pool, open(OUT / a.file, "a") as f:
        f.write("\n")                                       # ends a half line, if there is one
        jobs = {pool.submit(case, k): k for k in todo}
        for job in as_completed(jobs):
            if job.exception():                             # keep the other cases
                print("FAILED", jobs[job], job.exception(), flush=True)
                continue
            f.write(json.dumps(job.result()) + "\n")
            f.flush()
            print("done", jobs[job], flush=True)


if __name__ == "__main__":
    main()
