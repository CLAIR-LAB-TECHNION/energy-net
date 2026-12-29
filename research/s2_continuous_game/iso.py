"""
The ISO in the continuous game: how it finds a tariff, and how a tariff is judged (README.md).

Design works with expected values (game.expected_supply), without random paths for the grid. Judging uses long
random paths. Both are independent of the number of prosumers, except for their best responses.
"""

from dataclasses import replace

import numpy as np

from research.s2_continuous_game.game import (M0, P0, PU, PW, U, VOLL, X, Policy, crowd, expected_supply,
                                              measured_supply, memory, net_mean)
from research.s2_continuous_game.planner import best_plan, planner
from research.s2_continuous_game.prosumers import T

SIZES = np.array([5.0, 10.0, 13.5])
MARGIN = 0.9                            # unserved energy that the ISO aims at, as a share of the reference


def typical(p, seed=0):
    """What the ISO believes: consumption, first estimates and (from the weather and the meters) panels are
    known, batteries are not. It gives 80% of the prosumers a battery, each size equally often, in random
    order. A car shows only as more consumption."""
    some = round(0.8 * p.n)
    cap = np.concatenate([np.zeros(p.n - some), SIZES[np.arange(some) % 3]])
    more = 1 + p.ev / p.load.sum(1)
    return replace(p, cap=np.random.default_rng([seed, 41]).permutation(cap), ev=np.zeros(p.n),
                   load=p.load * more[:, None])


def reference(mkt, p, path=None):
    """Everybody on the reference tariff: use, expected supply, and on ``path`` costs and measured supply."""
    r = crowd(path or mkt, p, path=path is not None)
    trade = net_mean(p)[:, :, None] + r["use"].sum(0)
    s = expected_supply(mkt, trade)
    out = dict(r, supply=s)
    if path is not None:
        out["measured"] = measured_supply(path, r["trade"][0], s["plan"])
    return out


def caution(mkt, trade, limit, path, total, top=3000.0):
    """Smallest weight of unserved energy in the generation plan with at most ``limit`` kWh per day on a long
    path. trade [T, X, U]: mean trade, from which the ISO makes its plan. total [D, T]: trade on the path."""
    lost = lambda g: measured_supply(path, total, expected_supply(mkt, trade, g)["plan"])["eue"]
    if lost(VOLL) <= limit:
        return VOLL
    lo, hi = VOLL, top
    if lost(hi) > limit:
        return top
    while hi / lo > 1.05:
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if lost(mid) <= limit else (mid, hi)
    return hi


def secure(mkt, long, p, pol, mem, ref_use, join, limit):
    """``pol`` with a generation plan that keeps unserved energy on the path ``long`` below the limit."""
    side = join.astype(int)
    b = crowd(long, p, pol, mem, rounds=1, damp=0.0, bucket=side, nb=2)
    stay = crowd(long, p, bucket=side, nb=2)["trade"][0]
    trade = net_mean(p)[:, :, None] + ref_use[~join].sum(0) + b["use"][join].sum(0)
    return replace(pol, guard=caution(mkt, trade, limit, long, b["trade"][1] + stay))


def same_level(lam):
    """Prices with the same average on every day, whatever the weather: then carrying energy from one day to
    another earns nothing by itself."""
    day = (lam @ PU).mean(0)                                # [X] average over the day and the shortages
    return lam - (day - PW @ day)[None, :, None]


def track(mkt, p, c, target, rounds=30, step=0.7, start=None, who=None, mem=None, level=False):
    """Prices under which the prosumers ``who`` together use the energy ``target`` [T, X, U] on average in
    every public state: where they use more, the price rises. One unit of price moves a prosumer by about
    1/c, so the step is scaled with the number of prosumers over c. level: see ``same_level``."""
    who = np.flatnonzero((p.cap > 0) | (p.ev > 0)) if who is None else who
    pull = who.size / max(c, 0.05)
    lam = -target / pull if start is None else start
    mem = memory(p) if mem is None else mem
    weight = PW[:, None] * PU
    best, keep, miss = np.inf, lam, []
    for k in range(rounds):
        lam = same_level(lam) if level else lam
        pol = Policy(lam + P0, lam + P0, c)
        use = crowd(mkt, p, pol, mem, rounds=1, damp=0.3, who=who, path=False)["use"].sum(0)
        err = use - target
        miss.append(float((np.abs(err) * weight).sum() / who.size))
        if miss[-1] < best:
            best, keep = miss[-1], lam
        lam = lam + step * err / pull
    return keep, miss, mem


def fee(mkt, p, pol, ref, ans, fees=True, points=24):
    """The flat discount m with the highest ISO profit. ref, ans: crowd() on the same path for the reference
    tariff and for ``pol``. The savings of the prosumers decide who takes part. Returns (policy, who takes
    part, profit per day)."""
    gain = ref["cost"] - ans["cost"]                        # without m
    net = net_mean(p)[:, :, None]
    values = np.unique(np.append(np.quantile(gain, np.linspace(0, 1, points)), 0.0))
    if not fees:
        values = values[values <= 0]
    best = None
    for v in values:
        join = gain > v - 1e-12 if not pol.forced else np.ones(p.n, bool)
        trade = net + ref["use"][~join].sum(0) + ans["use"][join].sum(0)
        s = expected_supply(mkt, trade, pol.guard)
        bills = ref["bill"][~join].sum() + (ans["bill"][join] + v).sum()
        if best is None or bills - s["cost"] > best[0]:
            best = bills - s["cost"], replace(pol, m=-float(v)), join
    return best[1], best[2], best[0]


def design(mkt, short, know, long, p, c=0.2, steps=2, rounds=30, fees=True, record=None, safe=True, start=None,
           level=False):
    """Prices, flat discount and generation plan for the population p, without RL. Paths: short for the linear
    program, know (a few years) for bills, long (many years) for unserved energy. record: unserved energy per
    day under the reference tariff, from the ISO's records."""
    ref = reference(mkt, p, know)
    limit = MARGIN * (ref["supply"]["eue"] if record is None else record)
    able = (p.cap > 0) | (p.ev > 0)
    join, lam, best, mem = able.copy(), start, None, None
    for k in range(steps):
        off = able & ~join
        q = replace(p, cap=np.where(off, 0.0, p.cap), ev=np.where(off, 0.0, p.ev))
        if not ((q.cap > 0) | (q.ev > 0)).any():
            break
        if k == 0:
            goal = best_plan(mkt, q, short)
        else:                                               # the others stay on the reference tariff
            goal = planner(mkt, q, plan, ref["use"][off].sum(0))
        lam, miss, mem = track(mkt, p, c, goal["use"], rounds if k == 0 else 12, start=lam,
                               who=np.flatnonzero(join & able), mem=mem, level=level)
        pol = Policy(lam + P0, lam + P0, c)
        found = mem.copy()                                  # as careful as in judge(), or the fee is wrong
        ans = crowd(know, p, pol, found, rounds=12)
        pol, member, profit = fee(mkt, p, pol, ref, ans, fees)
        trade = net_mean(p)[:, :, None] + ref["use"][~member].sum(0) + ans["use"][member].sum(0)
        if best is None or profit > best[0]:
            best = profit, pol, member, found
        plan, join = expected_supply(mkt, trade)["plan"], member & able
    return secure(mkt, long, p, best[1], best[3], ref["use"], best[2], limit) if safe else best[1]


def judge(mkt, know, test, p, pol, ref, mem=None, frozen=None, stay=None):
    """Judge a tariff on the path ``test``. Prosumers choose their tariff from what they expect (path ``know``).
    ref: (reference on know, reference on test). stay [N]: must keep the reference tariff.
    Per prosumer and day, compared with the reference."""
    mem = memory(p) if mem is None else mem
    a = crowd(know, p, pol, mem, rounds=12, frozen=frozen)
    join = np.ones(p.n, bool) if pol.forced else ref[0]["cost"] - a["cost"] + pol.m > 1e-9
    if stay is not None:
        join &= ~stay
    b = crowd(test, p, pol, mem, rounds=1, damp=0.0, frozen=frozen, bucket=join.astype(int), nb=2)
    r = ref[1]
    trade = b["trade"][1] + crowd(test, p, bucket=join.astype(int), nb=2)["trade"][0]
    s = expected_supply(mkt, net_mean(p)[:, :, None] + r["use"][~join].sum(0) + b["use"][join].sum(0), pol.guard)
    s = measured_supply(test, trade, s["plan"])
    cost = np.where(join, b["cost"] - pol.m, r["cost"])
    bill = np.where(join, b["bill"] - pol.m, r["bill"])
    wear = np.where(join, b["wear"], r["wear"])
    n, now = p.n, r["measured"]
    save = r["cost"] - cost
    return dict(profit=(bill.sum() - s["cost"] - r["bill"].sum() + now["cost"]) / n, saving=float(save.mean()),
                grid=(now["cost"] + r["wear"].sum() - s["cost"] - wear.sum()) / n, joined=float(join.mean()),
                worse=float((save < -0.02).mean()), eue=s["eue"], eue_ref=now["eue"], hours=s["hours"],
                hours_ref=now["hours"], imitation=float(np.abs(b["seen"][join, 1]).mean()) if join.any() else 0.0,
                fee=-pol.m, guard=pol.guard, low=float(pol.lam.min()), high=float(pol.lam.max()))
