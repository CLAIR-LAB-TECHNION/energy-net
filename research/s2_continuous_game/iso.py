"""
The ISO in the continuous game: how it finds a tariff, and how a tariff is judged (README.md).

All gains are measured against the base tariff: fixed prices with the same quadratic penalty (game.BASE). It is
always open to every prosumer. Design works with expected values (game.expected_supply). Judging uses long
random paths.
"""

from dataclasses import replace

import numpy as np

from research.s2_continuous_game.game import (BASE, C0, GAP_MAX, GAP_MIN, P0, PU, PW, U, UNSERVED, VOLL, X,
                                              Policy, crowd, demand, expected_supply, grow, measured_supply,
                                              memory, net_mean)
from research.s2_continuous_game.planner import best_plan, planner
from research.s2_continuous_game.prosumers import T

SIZES = np.array([5.0, 10.0, 13.5])
MARGIN = 0.9                            # the ISO aims at 90% of the allowed unserved energy
GAPS = (GAP_MIN, 0.08, GAP_MAX)         # differences between what it charges and pays that the design tries
TOP = 1e5                               # largest weight of unserved energy


def typical(p, seed=0):
    """What the ISO believes: consumption, first estimates and (from the weather and the meters) panels are
    known, batteries are not. It gives 80% of the prosumers a battery, each size equally often, in random
    order. A car shows only as more consumption."""
    some = round(0.8 * p.n)
    cap = np.concatenate([np.zeros(p.n - some), SIZES[np.arange(some) % 3]])
    more = 1 + p.ev / p.load.sum(1)
    return replace(p, cap=np.random.default_rng([seed, 41]).permutation(cap), ev=np.zeros(p.n),
                   load=p.load * more[:, None])


def base(mkt, p, path=None, frozen=None):
    """Everybody on the base tariff, with power plants that have grown to the demand (game.grow).
    dict: the answers of the prosumers, ``mem`` to play them again, ``mkt`` the grown market, ``supply``
    (expected), and on ``path`` the costs and ``measured`` supply."""
    mem = memory(p)
    if frozen is not None:
        mem.fit[frozen] = 0.0
    r = crowd(path or mkt, p, BASE, mem, frozen=frozen, path=path is not None)
    trade = net_mean(p)[:, :, None] + r["use"].sum(0)
    big = grow(mkt, p, trade)
    out = dict(r, mem=mem, mkt=big, trade=trade, supply=expected_supply(big, trade), frozen=frozen)
    if path is not None:
        out["measured"] = measured_supply(replace(path, fleet=big.fleet), r["trade"][0], out["supply"]["plan"])
    return out


def played(path, p, pol, mem, ref, join, frozen=None):
    """(answers to ``pol``, total trade [D, T] on the path) when the prosumers ``join`` take the new tariff and
    the others stay on the base tariff. mem: memory of the search for pol."""
    side = join.astype(int)
    a = crowd(path, p, pol, mem, rounds=1, damp=0.0, frozen=frozen, bucket=side, nb=2)
    b = crowd(path, p, BASE, ref["mem"], rounds=1, damp=0.0, frozen=ref["frozen"], bucket=side, nb=2)
    return a, a["trade"][1] + b["trade"][0]


def weight(mkt, trade, limit, path, total):
    """Smallest weight of unserved energy in the generation plan, at least its true cost, with at most
    ``limit`` kWh per day unserved on a long path: the weight rises until the limit holds.
    trade [T, X, U]: mean trade, from which the ISO makes its plan. total [D, T]: trade on the path."""
    path = replace(path, fleet=mkt.fleet)
    lost = lambda g: measured_supply(path, total, expected_supply(mkt, trade, g)["plan"])["eue"]
    if lost(VOLL) <= limit:
        return VOLL
    lo, hi = VOLL, TOP
    if lost(hi) > limit:
        return TOP
    while hi / lo > 1.05:
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if lost(mid) <= limit else (mid, hi)
    return hi


def secure(mkt, long, p, pol, mem, ref, join):
    """``pol`` with a generation plan that keeps unserved energy on the path ``long`` below the limit."""
    a, total = played(long, p, pol, mem, ref, join)
    trade = net_mean(p)[:, :, None] + ref["use"][~join].sum(0) + a["use"][join].sum(0)
    return replace(pol, guard=weight(mkt, trade, MARGIN * UNSERVED * demand(mkt, p), long, total))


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
    pull = who.size / c
    lam = -target / pull if start is None else start
    mem = memory(p) if mem is None else mem
    share = PW[:, None] * PU
    best, keep, miss = np.inf, lam, []
    for k in range(rounds):
        lam = same_level(lam) if level else lam
        pol = Policy(lam + P0, lam + P0 - GAP_MIN, c)
        use = crowd(mkt, p, pol, mem, rounds=1, damp=0.3, who=who, path=False)["use"].sum(0)
        err = use - target
        miss.append(float((np.abs(err) * share).sum() / who.size))
        if miss[-1] < best:
            best, keep = miss[-1], lam
        lam = lam + step * err / pull
    return keep, miss, mem


def fee(mkt, p, pol, ref, ans, fees=True, points=24):
    """The flat discount m with the highest ISO profit. ref, ans: answers on the same path to the base tariff and
    to ``pol``. The savings of the prosumers decide who takes part. Returns (policy, who takes part, profit per
    day)."""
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


def design(mkt, short, know, long, p, c=C0, steps=2, rounds=30, fees=True, safe=True, start=None, level=False,
           gaps=GAPS):
    """Prices, flat discount and generation plan for the population p, without RL. Paths: short for the linear
    program, know (a few years) for bills, long (many years) for unserved energy. The ISO also chooses by how
    much it pays less than it charges (``gaps``)."""
    ref = base(mkt, p, know)
    mkt, short = ref["mkt"], replace(short, fleet=ref["mkt"].fleet)
    able = (p.cap > 0) | (p.ev > 0)
    join, lam, best, mem = able.copy(), start, None, None
    for k in range(steps):
        off = able & ~join
        q = replace(p, cap=np.where(off, 0.0, p.cap), ev=np.where(off, 0.0, p.ev))
        if not ((q.cap > 0) | (q.ev > 0)).any():
            break
        if k == 0:
            goal = best_plan(mkt, q, short)
        else:                                               # the others stay on the base tariff
            goal = planner(mkt, q, plan, ref["use"][off].sum(0))
        lam, _, mem = track(mkt, p, c, goal["use"], rounds if k == 0 else 12, start=lam,
                            who=np.flatnonzero(join & able), mem=mem, level=level)
        for gap in gaps:
            found = mem.copy()                              # as careful as in judge(), or the fee is wrong
            pol = Policy(lam + P0, lam + P0 - gap, c)
            ans = crowd(know, p, pol, found)
            pol, member, profit = fee(mkt, p, pol, ref, ans, fees)
            if best is None or profit > best[0]:
                use = ref["use"][~member].sum(0) + ans["use"][member].sum(0)
                best = profit, pol, member, found, net_mean(p)[:, :, None] + use
        plan, join = expected_supply(mkt, best[4])["plan"], best[2] & able
    return secure(mkt, long, p, best[1], best[3], ref, best[2]) if safe else best[1]


def judge(know, test, p, pol, ref, frozen=None, stay=None, forecast=None):
    """Judge a tariff on the path ``test``. Prosumers choose between it and the base tariff from what they expect
    (path ``know``). ref: (base on know, base on test). frozen [N]: baseline not yet updated. stay [N]: must keep
    the base tariff. forecast [T, X, U]: mean trade that the ISO knows from past meter readings, default the
    present one (if nothing changes, the past shows it). Returns (numbers per prosumer and day compared with the
    base tariff, the present mean trade)."""
    mkt, mem = ref[1]["mkt"], memory(p)
    if frozen is not None:
        mem.fit[frozen] = 0.0
    a = crowd(know, p, pol, mem, frozen=frozen)
    join = np.ones(p.n, bool) if pol.forced else ref[0]["cost"] - a["cost"] + pol.m > 1e-9
    if stay is not None:
        join &= ~stay
    r = ref[1]
    b, total = played(test, p, pol, mem, r, join, frozen)
    trade = net_mean(p)[:, :, None] + r["use"][~join].sum(0) + b["use"][join].sum(0)
    plan = expected_supply(mkt, trade if forecast is None else forecast, pol.guard)["plan"]
    s = measured_supply(replace(test, fleet=mkt.fleet), total, plan)
    pick = lambda k: np.where(join, b[k], r[k])
    cost, bill, wear = pick("cost") - pol.m * join, pick("bill") - pol.m * join, pick("wear")
    n, now, save = p.n, r["measured"], r["cost"] - cost
    only = (p.kw == 0) & (p.cap > 0)
    return dict(profit=(bill.sum() - s["cost"] - r["bill"].sum() + now["cost"]) / n, saving=float(save.mean()),
                grid=(now["cost"] + r["wear"].sum() - s["cost"] - wear.sum()) / n, joined=float(join.mean()),
                joined_battery=float(join[p.cap > 0].mean()) if (p.cap > 0).any() else 0.0,
                worse=float((save < -0.02).mean()), eue=s["eue"] / demand(mkt, p), eue_base=now["eue"] / demand(mkt, p),
                hours=s["hours"], hours_base=now["hours"],
                imitation=float(np.abs(b["seen"][join, 1]).mean()) if join.any() else 0.0,
                sold_battery_only=float(pick("sold")[only].mean()) if only.any() else 0.0,
                sold_panels=float(pick("sold")[p.kw > 0].mean()) if (p.kw > 0).any() else 0.0,
                fee=-pol.m, gap=float((pol.lam - pol.mu).mean()), weight=pol.guard, fleet=mkt.fleet / mkt.peak,
                low=float(pol.lam.min()), high=float(pol.lam.max())), trade
