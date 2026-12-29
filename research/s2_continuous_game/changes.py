"""
Experiment 2, sudden changes (README.md): when must the ISO compute its tariff again?

    python -m research.s2_continuous_game.changes --n 1000 --seed 0 --months 24 --scenario "fast electrification"
    python -m research.s2_continuous_game.changes --n 1000 --seed 0 --far            # how far can it move?
    python -m research.s2_continuous_game.changes --table

Before a month starts, some prosumers change: a new electric car, new panels, or somebody moves out and a new
prosumer moves in. In the month of a change, a new car is not yet in the baseline, and a new prosumer is still
on the base tariff. The ISO knows a month only when it is over, so a tariff designed for the population of
month d can be used from month d+1.

Nobody tells the ISO who bought what. The power plants grow with the real demand (game.grow), but the ISO plans
their use from the meter readings of the month before. If more than the allowed 0.002% of all energy was not
served in a month, the weight of unserved energy in its plan rises, the more the larger the failure (``raised``).

Every design is judged in every later month. The rules of the table then only pick from these results, so they
are compared on exactly the same months.
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from energy_net.market.population import household_load_shape
from research.s2_continuous_game import iso
from research.s2_continuous_game.game import C0, SHIFT, T, UNSERVED, VOLL, draw, make
from research.s2_continuous_game.planner import cheapest

OUT = Path(__file__).parent / "results"
CAR = 10.0                              # kWh per day charged at home
YEARLY = {"car": 0.02, "panels": 0.01, "move": 0.07}        # chance per prosumer and year, free parameters
SCENARIOS = {
    "slow": dict(car=1, panels=1, move=1),
    "five times as many": dict(car=5, panels=5, move=5),    # people are replaced by similar people
    "fast electrification": dict(car=20, panels=20, move=1),        # the whole population shifts
}
FAR = [("cars", x) for x in (0.0, 0.1, 0.2, 0.3, 0.5)] + [("batteries", x) for x in (0.5, 1.5, 2.0, 3.0)]


def change(rng, p, kinds):
    """Apply the events ``kinds`` [N] ("" = nothing). Returns the new population."""
    load, shape, kw, cap, ev = (np.array(x) for x in (p.load, p.shape, p.kw, p.cap, p.ev))
    mean = np.roll(household_load_shape(T), -SHIFT)
    for i in np.flatnonzero(kinds != ""):
        if kinds[i] == "car":
            ev[i] = CAR
        elif kinds[i] == "panels":
            kw[i] = rng.uniform(5.0, 15.0)
        else:
            q = draw(rng, 1)
            load[i], shape[i], kw[i], cap[i], ev[i] = q.load[0], mean / mean.sum(), q.kw[0], q.cap[0], 0.0
    return replace(p, load=load, shape=shape, kw=kw, cap=cap, ev=ev)


def history(seed, p, months, scenario):
    """[(population, kinds)] per month. Month 0 has no change."""
    rng, factor, none = np.random.default_rng([seed, 77]), SCENARIOS[scenario], np.full(p.n, "", object)
    out = [(p, none)]
    for _ in range(1, months):
        u, kinds, edge = rng.random(p.n), none.copy(), 0.0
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


def raised(w, share):
    """Weight of unserved energy for the next month. With 5% unserved, 2,500 times the limit, it becomes 100 times
    as large at once. Below the limit it falls slowly, but never below the true cost."""
    return float(np.clip(w * np.clip(share / UNSERVED, 0.8, 100.0), VOLL, iso.TOP))


def case(seed, n, months, scenario, years):
    start = time.time()
    mkt, p = make(seed, n)
    short, know = mkt.path(100 + seed, 120), mkt.path(200 + seed, 365)
    long, test = mkt.path(300 + seed, years * 365), mkt.path(400 + seed, years * 365)
    past, judged, bounds, last = history(seed, p, months, scenario), [], [], None
    designs, weights, seen = {}, {}, {}                     # per design: tariff, present weight, last readings
    for k, (q, kinds) in enumerate(past):
        car = kinds == "car"
        ref = iso.base(mkt, q, know, car), iso.base(mkt, q, test, car)
        mkt = ref[1]["mkt"]                                 # power plants never shrink
        near, near_mkt = iso.base(mkt, q, short), replace(short, fleet=mkt.fleet)
        bounds.append((near["measured"]["cost"] + near["wear"].sum() - cheapest(near_mkt, q)[0]) / n)
        if k == 0 or (kinds != "").any():
            last = iso.design(mkt, short, know, long, iso.typical(q, seed), C0, rounds=30 if last is None else 12,
                              start=None if last is None else last.lam - iso.P0)
            designs[k], weights[k] = last, last.guard
        for d, pol in designs.items():
            out, seen[d] = iso.judge(know, test, q, replace(pol, guard=weights[d]), ref, car, kinds == "move",
                                     seen.get(d))
            judged.append([d, k, {a: round(float(b), 7) for a, b in out.items()}])
            weights[d] = raised(weights[d], out["eue"])
        print(f"month {k}: {int((kinds != '').sum())} changes, plants {mkt.fleet / mkt.peak:.2f}, "
              f"{time.time() - start:.0f} s", flush=True)
    return dict(key=[seed, n, months, scenario], bounds=bounds, judged=judged, seconds=time.time() - start,
                kinds=[[str(x) for x in kinds if x] for _, kinds in past])


def far(seed, n, what, x, years):
    """A tariff designed for the present population, used for another one, against a new design. The ISO knows
    the meter readings of the new population, and the power plants have grown to its demand."""
    mkt, p = make(seed, n)
    short, know = mkt.path(100 + seed, 120), mkt.path(200 + seed, 365)
    long, test = mkt.path(300 + seed, years * 365), mkt.path(400 + seed, years * 365)
    order, guess = np.random.default_rng([seed, 9]).permutation(n), iso.typical(p, seed)
    if what == "cars":
        q = replace(p, ev=np.where(order < round(x * n), CAR, 0.0))
        guess = iso.typical(q, seed)
    else:                                                   # the ISO hears that batteries grow
        q, guess = replace(p, cap=x * p.cap), replace(guess, cap=x * guess.cap)
    out, start = dict(key=[seed, n, what, x]), time.time()
    ref = iso.base(mkt, q, know), iso.base(mkt, q, test)
    near, big = iso.base(mkt, q, short), replace(short, fleet=ref[1]["mkt"].fleet)
    out["bound"] = (near["measured"]["cost"] + near["wear"].sum() - cheapest(big, q)[0]) / n
    for name, belief in (("old", iso.typical(p, seed)), ("new", guess)):
        pol = iso.design(mkt, short, know, long, belief, C0)
        out[name] = {k: float(v) for k, v in iso.judge(know, test, q, pol, ref)[0].items()}
    return dict(out, seconds=time.time() - start)


# ------------------------------------------------------------------ rules

def follow(r, rule, value):
    """(mean of each number over the months, designs after month 0) of one rule on one market.
    never | every ``value`` months | threshold: the certificate has grown by ``value``. The rule uses the
    certificate of the month before. At the start of month k, months 0 to k-1 are known."""
    j = {(d, k): v for d, k, v in r["judged"]}
    cert = lambda d, k: j[d, k]["saving"] + r["bounds"][k] - j[d, k]["grid"]
    months, designs = len(r["bounds"]), sorted({d for d, _ in j})
    fresh = lambda k: max(d for d in designs if d < k)
    now, rows, count, start = 0, [], 0, cert(0, 0)
    for k in range(months):
        if k and rule == "every" and k % value == 0:
            now, count = fresh(k), count + 1
        if k and rule == "threshold" and fresh(k) != now and cert(now, k - 1) > start + value:
            new, count = fresh(k), count + 1
            if cert(new, k - 1) < cert(now, k - 1):         # keep the old tariff if it is better
                now = new
            start = cert(now, k - 1)
        rows.append(dict(j[now, k], cert=cert(now, k)))
    out = {a: float(np.mean([x[a] for x in rows])) for a in rows[0]}
    return dict(out, worst=max(x["eue"] for x in rows)), count


RULES = [("never", 0), ("every", 6), ("every", 3), ("every", 1), ("threshold", 0.02), ("threshold", 0.05),
         ("threshold", 0.1), ("threshold", 0.2)]
STUDENT = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 8: 2.365, 10: 2.262}


def half(d):
    return STUDENT.get(len(d), 2.0) * np.std(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else np.nan


def table(rows, distance):
    lines = []
    for n, months, scenario in sorted({tuple(r["key"][1:]) for r in rows}):
        here = [r for r in rows if tuple(r["key"][1:]) == (n, months, scenario)]
        lines += [f"## {scenario.capitalize()}: {n} prosumers, {months} months, {len(here)} markets", "",
                  f"Changes per market: {', '.join(str(sum(map(len, r['kinds']))) for r in here)}. Per prosumer and day.",
                  "", "| New design | ISO earns more | against every month (95% interval) | Prosumers save | Certificate | "
                  "Pay more | Unserved energy (limit 0.0020%) | Worst month | Designs |", "|---|---|---|---|---|---|---|---|---|"]
        best = np.array([follow(r, "every", 1)[0]["profit"] for r in here])
        for rule, value in RULES:
            x = [follow(r, rule, value) for r in here]
            f = lambda k: np.array([a[0][k] for a in x])
            d = f("profit") - best
            name = {"never": "never", "every": f"every {value} months" if value > 1 else "every month"}.get(
                rule, f"certificate grew by {value}")
            lines.append(f"| {name} | {f('profit').mean():.3f} | {d.mean():+.3f} ± {half(d):.3f} | "
                         f"{f('saving').mean():.2f} | {f('cert').mean():.2f} | {100 * f('worse').mean():.0f}% | "
                         f"{100 * f('eue').mean():.4f}% | {100 * f('worst').max():.4f}% | {np.mean([a[1] for a in x]):.1f} |")
        lines.append("")
    for n in sorted({r["key"][1] for r in distance}):
        lines += [f"## How far can the population move? {n} prosumers", "",
                  "One tariff for the present population (no cars, batteries times 1), used for other populations.", "",
                  "| Population | ISO earns more, old tariff | new design | gain (95% interval) | Certificate, old | "
                  "Unserved energy, old (limit 0.0020%) | new |", "|---|---|---|---|---|---|---|"]
        for what, x in FAR:
            here = [r for r in distance if r["key"][1] == n and r["key"][2:] == [what, x]]
            if not here:
                continue
            f = lambda who, k: np.array([r[who][k] for r in here])
            d = f("new", "profit") - f("old", "profit")
            cert = np.mean([r["old"]["saving"] + r["bound"] - r["old"]["grid"] for r in here])
            eue = lambda who: 100 * f(who, "eue").mean()
            lines.append(f"| {f'{x:.0%} have a car' if what == 'cars' else f'batteries times {x:g}'} | "
                         f"{f('old', 'profit').mean():.2f} | {f('new', 'profit').mean():.2f} | {d.mean():+.2f} ± "
                         f"{half(d):.2f} | {cert:.2f} | {eue('old'):.4f}% | {eue('new'):.4f}% |")
        lines.append("")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--months", type=int, default=12)
    ap.add_argument("--years", type=int, default=10, help="simulated years behind the numbers of each month")
    ap.add_argument("--scenario", default="fast electrification", choices=list(SCENARIOS))
    ap.add_argument("--far", action="store_true")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    load = lambda name: [json.loads(x) for f in sorted(OUT.glob(name)) for x in f.read_text().splitlines()]
    rows, distance = load("changes_*.jsonl"), load("far_*.jsonl")
    if a.table:
        text = "\n".join(["# Sudden changes", "", "Written by `changes.py --table`.", ""] + table(rows, distance))
        (OUT / "changes.md").write_text(text, encoding="utf-8")
        print(text)
        return

    def save(name, r):
        with open(OUT / f"{name}_{a.n}_{a.seed}.jsonl", "a") as f:
            f.write(json.dumps(r, default=float) + "\n")
        print(r["key"], round(r["seconds"]), "s", flush=True)

    if a.far:
        done = {tuple(r["key"]) for r in distance}
        for what, x in FAR:
            if (a.seed, a.n, what, x) not in done:
                save("far", far(a.seed, a.n, what, x, a.years))
    elif (a.seed, a.n, a.months, a.scenario) not in {tuple(r["key"]) for r in rows}:
        save("changes", case(a.seed, a.n, a.months, a.scenario, a.years))


if __name__ == "__main__":
    main()
