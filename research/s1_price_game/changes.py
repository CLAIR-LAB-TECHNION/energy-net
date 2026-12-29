"""
E2, sudden changes (README.md): when must the ISO compute its policy again?

    python -m research.s1_price_game.changes --seeds 0 1 2 --workers 6
    python -m research.s1_price_game.changes --far                  # how far can the population move?
    python -m research.s1_price_game.changes --table

Time runs in months. Before a month starts, some prosumers change: a new electric car, new solar
panels, or somebody moves out and a new prosumer moves in. Between changes, habits stay the same.

In the month of a change the ISO still uses the old baseline of a prosumer with a new car, because it
only sees that month's readings afterwards. A new prosumer has no readings and stays on today's tariff
for its first month. Panels are registered, so their baseline is right at once.

The ISO reacts one month late, because it knows a month only when it is over: a policy trained for the
population of month d can be used from month d+1. Its own estimate of the certificate uses the meters
(THEORY.md, Lemma 1) and typical batteries, never the true ones.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from energy_net.market.population import household_load_shape
from research.s1_price_game import iso
from research.s1_price_game.certificate import cheapest
from research.s1_price_game.game import SHIFT, T, draw, make, respond

OUT = Path(__file__).parent / "results"
C, LONG = 0.2, 1500
YEARLY = {"car": 0.02, "panels": 0.01, "move": 0.07}        # chance per prosumer and year (README.md)
SCENARIOS = {                                               # times the yearly chances
    "as today": dict(car=1, panels=1, move=1),
    "five times as many": dict(car=5, panels=5, move=5),    # people are replaced by similar people
    "fast electrification": dict(car=20, panels=20, move=1),    # the whole population shifts
}
CAR = 10                                                    # kWh per day charged at home


def change(rng, p, kinds):
    """Apply the events ``kinds`` [N] ("" = nothing). Returns the new population."""
    load, shape, kw, cap, ev = (np.array(x) for x in (p.load, p.shape, p.kw, p.cap, p.ev))
    mean = np.roll(household_load_shape(T), -SHIFT)
    for i in np.flatnonzero(np.asarray(kinds) != ""):
        if kinds[i] == "car":
            ev[i] = CAR
        elif kinds[i] == "panels":
            kw[i] = rng.uniform(5.0, 15.0)
        else:
            q = draw(rng, 1)
            load[i], shape[i], kw[i], cap[i], ev[i] = q.load[0], mean / mean.sum(), q.kw[0], q.cap[0], 0
    return replace(p, load=load, shape=shape, kw=kw, cap=cap, ev=ev)


def history(seed, p, months, scenario):
    """[(population, kinds)] per month. Month 0 has no change."""
    factor = SCENARIOS[scenario]
    rng, out, none = np.random.default_rng([seed, 77]), [], np.full(p.n, "", object)
    out.append((p, none))
    for _ in range(1, months):
        u, kinds = rng.random(p.n), none.copy()
        edge = 0.0
        for name, chance in YEARLY.items():
            hit = (u >= edge) & (u < edge + factor[name] * chance / 12)
            edge += factor[name] * chance / 12
            if name == "car":
                hit &= p.ev == 0
            if name == "panels":
                hit &= p.kw == 0
            kinds[hit] = name
        p = change(rng, p, kinds)
        out.append((p, kinds))
    return out


def month(mkt, p, kinds, pol, ref):
    """Settle one month. New prosumers have no tariff to choose, new cars are not in the baseline."""
    ans = []
    for i in range(p.n):
        row = [respond(mkt, p, i, pol.lam, pol.mu, c, 0.0 if kinds[i] == "car" else None)
               for c, _ in pol.menu]
        if kinds[i] == "move":
            row = [dict(a, cost=1e6) for a in row]
        ans.append(row)
    return iso.settle(mkt, p, pol, ref, ans)


class Month:
    """Everything about one month that does not depend on the ISO's policy."""

    def __init__(self, short, test, p, kinds, seed):
        self.p, self.kinds, self.test = p, kinds, test
        self.ref, near, q = iso.today(test, p), iso.today(short, p), iso.typical(p, seed)
        cost = lambda r: r["supply"]["cost"] + sum(o["wear"] for o in r["out"])
        self.bound = (cost(near) - cheapest(short, p)) / p.n        # upper bound of the grid benefit
        self.guess = cheapest(short, q) + self.ref["supply"]["cost"] - near["supply"]["cost"]

    def judge(self, pol):
        r = month(self.test, self.p, self.kinds, pol, self.ref)
        out = iso.report(self.test, self.p, r, self.ref)
        wear = (r["wear"].sum() - sum(o["wear"] for o in self.ref["out"])) / self.p.n
        grid = out["supply"] - float(wear)
        return dict(profit=out["profit"], saving=float(out["saving"]), grid=grid, worse=out["worse"],
                    joined=out["joined"], eue=out["eue"], eue_today=out["eue_today"],
                    cert=float(out["saving"]) + self.bound - grid,
                    seen=float(r["meter"].mean()) + (r["supply"]["cost"] - self.guess) / self.p.n)


def case(key):
    """All policies of one market: every design is judged in every later month. The rules of the table
    then only pick from this triangle, so they are compared on exactly the same months."""
    seed, n, months, scenario = key
    start = time.time()
    mkt, p = make(seed, n)
    short, long = mkt.path(100 + seed, 120), mkt.path(300 + seed, LONG)
    near, test = mkt.path(200 + seed, 240), mkt.path(400 + seed, LONG)
    past = history(seed, p, months, scenario)
    changed = [k for k in range(months) if k == 0 or (past[k][1] != "").any()]
    facts, designs, judged = {}, {}, {}
    for k in range(months):
        pk, kinds = past[k]
        if k in changed or k - 1 in changed:
            facts[k] = Month(near, test, pk, kinds, seed)
        else:
            facts[k] = facts[k - 1]
        if k in changed:
            last = designs.get(max(designs)) if designs else None
            designs[k] = iso.design(short, long, iso.typical(pk, seed), (C,), steps=2,
                                         rounds=25 if last is None else 12,
                                         start=None if last is None else last.lam - iso.P0,
                                         record=iso.today(long, pk)["supply"]["eue"])
        for d in designs:
            same = k > 0 and facts[k] is facts[k - 1] and (d, k - 1) in judged
            judged[d, k] = judged[d, k - 1] if same else facts[k].judge(designs[d])
    return dict(key=key, changed=changed, seconds=time.time() - start,
                kinds=[[str(x) for x in kinds if x] for _, kinds in past],
                judged=[[d, k, {a: round(float(b), 5) for a, b in v.items()}]
                        for (d, k), v in sorted(judged.items())])


# ------------------------------------------------------------------ how far can the population move?

FAR = [("cars", x) for x in (0.0, 0.25, 0.5, 0.75, 1.0)] + [("batteries", x) for x in (0.5, 1.5, 2.0, 3.0)]


def far(key):
    """A policy trained for the present population, used for another one, against a policy trained for the
    new one. cars: share of prosumers with a car. batteries: every battery times this factor."""
    seed, n, what, x = key
    start = time.time()
    mkt, p = make(seed, n)
    short, long = mkt.path(100 + seed, 120), mkt.path(300 + seed, LONG)
    near, test = mkt.path(200 + seed, 240), mkt.path(400 + seed, LONG)
    order = np.random.default_rng([seed, 9]).permutation(n)
    q, guess = p, iso.typical(p, seed)
    if what == "cars":
        q = replace(p, ev=np.where(order < round(x * n), CAR, 0))
        guess = iso.typical(q, seed)
    else:                                                   # the ISO hears that batteries grow
        q, guess = replace(p, cap=x * p.cap), replace(guess, cap=x * guess.cap)
    make_policy = lambda belief, real: iso.design(short, long, belief, (C,),
                                                  record=iso.today(long, real)["supply"]["eue"])
    m = Month(near, test, q, np.full(n, "", object), seed)
    out = {"old": m.judge(make_policy(iso.typical(p, seed), p)), "new": m.judge(make_policy(guess, q))}
    return dict(key=key, seconds=time.time() - start,
                **{k: {a: round(float(b), 5) for a, b in v.items()} for k, v in out.items()})


def far_table(rows):
    lines = ["## How far can the population move?", "",
             "One policy for the present population (no cars, batteries times 1), used for other populations. "
             "NIS per prosumer and day, 95% intervals over markets.", "",
             "| Population | ISO profit, old policy | trained again | gain from training | Certificate, old | "
             "Unserved energy, old (today = 1) | trained again |", "|---|---|---|---|---|---|---|"]
    for what, x in FAR:
        here = [r for r in rows if r["key"][2:] == [what, x]]
        if not here:
            continue
        f = lambda who, k: np.array([r[who][k] for r in here])
        d = f("new", "profit") - f("old", "profit")
        half = {5: 2.776}.get(len(d), 2.3) * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
        name = f"{x:.0%} have a car" if what == "cars" else f"batteries times {x:g}"
        eue = lambda who: f(who, "eue").mean() / f(who, "eue_today").mean()
        lines.append(f"| {name} | {f('old', 'profit').mean():.2f} | {f('new', 'profit').mean():.2f} | "
                     f"{d.mean():+.2f} ± {half:.2f} | {f('old', 'cert').mean():.2f} | {eue('old'):.2f} | "
                     f"{eue('new'):.2f} |")
    return lines + [""]


# ------------------------------------------------------------------ rules

def play_rule(r, rule, value):
    """(mean of each number over the months, trainings after month 0) of one rule on one market.
    never | every ``value`` months | threshold: the ISO's own certificate has grown by ``value``.
    At the start of month k, months 0 to k-1 are known."""
    j = {(d, k): v for d, k, v in r["judged"]}
    months, changed = max(k for _, k in j) + 1, r["changed"]
    fresh = lambda k: max(d for d in changed if d < k)      # training without news gives the same policy
    now, rows, count, start = 0, [], 0, j[0, 0]["seen"]
    for k in range(months):
        if k and rule == "every" and k % value == 0:
            now, count = fresh(k), count + 1
        if k and rule == "threshold" and j[now, k - 1]["seen"] > start + value and fresh(k) != now:
            new = fresh(k)
            count += 1
            if j[new, k - 1]["seen"] < j[now, k - 1]["seen"]:       # keep the old policy if better
                now = new
            start = j[now, k - 1]["seen"]
        rows.append(j[now, k])
    return {a: float(np.mean([x[a] for x in rows])) for a in rows[0]}, count


RULES = [("never", 0), ("every", 6), ("every", 3), ("every", 1), ("threshold", 0.05), ("threshold", 0.1),
         ("threshold", 0.2), ("threshold", 0.4)]


def table(rows):
    lines = []
    for n, months, scenario in sorted({tuple(r["key"][1:]) for r in rows}):
        here = sorted((r for r in rows if tuple(r["key"][1:]) == (n, months, scenario)), key=lambda r: r["key"][0])
        events = [sum(len(x) for x in r["kinds"]) for r in here]
        lines += [f"## {scenario.capitalize()}: {n} prosumers, {months} months, {len(here)} markets", "",
                  f"Changes per market: {', '.join(map(str, events))}. NIS per prosumer and day.", "",
                  "| Rule | ISO profit | against monthly training (95% interval) | Prosumers save | "
                  "Certificate | Prosumers that pay more | Unserved energy (today = 1) | Trainings |",
                  "|---|---|---|---|---|---|---|---|"]
        best = np.array([play_rule(r, "every", 1)[0]["profit"] for r in here])
        t = {3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}.get(len(here), 2.0)
        for rule, value in RULES:
            x = [play_rule(r, rule, value) for r in here]
            f = lambda k: np.array([a[0][k] for a in x])
            d = f("profit") - best
            half = t * d.std(ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan
            name = {"never": "never", "every": f"every {value} months" if value > 1 else "every month"}.get(
                rule, f"certificate grew by {value}")
            lines.append(f"| {name} | {f('profit').mean():.3f} | {d.mean():+.3f} ± {half:.3f} | "
                         f"{f('saving').mean():.2f} | {f('cert').mean():.2f} | {100 * f('worse').mean():.0f}% | "
                         f"{f('eue').mean() / f('eue_today').mean():.2f} | {np.mean([a[1] for a in x]):.1f} |")
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--scenarios", nargs="+", default=["five times as many", "fast electrification"])
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--file", default="e2_local.jsonl")
    ap.add_argument("--far", action="store_true", help="how far can the population move?")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    load = lambda name: [json.loads(x) for f in sorted(OUT.glob(name)) for x in f.read_text().splitlines()]
    rows = load("e2far_*.jsonl" if a.far else "e2_*.jsonl")
    if a.table:
        text = ["# E2: sudden changes", "", "Written by `changes.py --table`.", ""] + table(load("e2_*.jsonl")) \
            + far_table(load("e2far_*.jsonl"))
        (OUT / "e2.md").write_text("\n".join(text), encoding="utf-8")
        print("\n".join(text))
        return
    done = {tuple(r["key"]) for r in rows}
    todo = [(s, a.n, *x) for x in FAR for s in a.seeds] if a.far else \
        [(s, a.n, a.months, c) for c in a.scenarios for s in a.seeds]
    file = a.file.replace("e2_", "e2far_") if a.far else a.file
    with ProcessPoolExecutor(a.workers) as ex, open(OUT / file, "a") as f:
        for job in as_completed([ex.submit(far if a.far else case, k) for k in todo if k not in done]):
            r = job.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["key"], round(r["seconds"]), "s", flush=True)


if __name__ == "__main__":
    main()
