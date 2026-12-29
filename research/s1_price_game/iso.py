"""
The ISO: evaluating a policy, and ways to find one (README.md).

``answers`` holds the exact best response of every prosumer to every tariff on the menu. The flat
discounts m do not change what a prosumer does under a tariff, only which tariff it takes, so they
can be optimized without solving the responses again.

Two paths of public states: ``short`` (about 120 days) for the planner's linear program, and ``long``
(1,500 days) for everything that is measured, because unserved energy is rare.
"""

from dataclasses import replace

import numpy as np

from research.s1_price_game.game import P0, RESERVE, SHOCK, T, VOLL, Policy, net_load, respond, supply
from research.s1_price_game.planner import planner


def answers(mkt, p, pol, extra=None):
    """[N][K] responses to the tariffs of the menu. extra [N]: frozen baselines (changes.py)."""
    return [[respond(mkt, p, i, pol.lam, pol.mu, c, None if extra is None else extra[i])
             for c, _ in pol.menu] for i in range(p.n)]


def today(mkt, p):
    """Everybody on today's tariff: the reference for profit, costs and unserved energy."""
    out = [respond(mkt, p, i) for i in range(p.n)]
    trade = sum(o["trade"] for o in out)
    s = supply(mkt, trade)
    return dict(out=out, cost=np.array([o["cost"] for o in out]), trade=trade, supply=s,
                profit=sum(o["bill"] for o in out) - s["cost"])


def settle(mkt, p, pol, ref, ans):
    """Every prosumer takes its cheapest tariff. Money per day. ``pick`` = -1: today's tariff.
    meter: today's bill for the same readings minus the actual bill, which the ISO can see."""
    m = np.array([x[1] for x in pol.menu])
    cost = np.array([[a["cost"] for a in row] for row in ans]) - m              # [N, K]
    pick = cost.argmin(1)
    best = cost[np.arange(p.n), pick]
    if not pol.forced:
        pick = np.where(best < ref["cost"] - 1e-9, pick, -1)
    take = [ref["out"][i] if k < 0 else ans[i][k] for i, k in enumerate(pick)]
    own = np.where(pick < 0, ref["cost"], best)
    trade = sum(a["trade"] for a in take)
    s = supply(mkt, trade, pol.guard)
    wear = np.array([a["wear"] for a in take])
    return dict(pick=pick, cost=own, wear=wear, trade=trade, supply=s,
                profit=float((own - wear).sum()) - s["cost"], saving=ref["cost"] - own,
                meter=np.array([a["same"] for a in take]) - (own - wear))      # THEORY.md, Lemma 1


def evaluate(mkt, p, pol, ref, extra=None):
    return settle(mkt, p, pol, ref, answers(mkt, p, pol, extra))


def marginal(mkt, slope, wide=1):
    """[T, W, Z] average cost of one more kWh in each public state. Neighbouring steps are averaged,
    because rare states have few samples."""
    W, Z = mkt.pw.size, mkt.pz.size
    total, count = np.zeros((T, W, Z)), np.zeros((T, W, Z))
    w = np.repeat(mkt.ws[:, None], T, 1)
    t = np.repeat(np.arange(T)[None], mkt.ws.size, 0)
    np.add.at(total, (t, w, mkt.zs), slope)
    np.add.at(count, (t, w, mkt.zs), 1.0)
    pool = lambda x: sum(np.roll(x, k, 0) for k in range(-wide, wide + 1))
    total, count = pool(total), pool(count)
    rough = total.sum(1, keepdims=True) / np.maximum(count.sum(1, keepdims=True), 1)
    return np.where(count > 0, total / np.maximum(count, 1), rough)


def smooth_slope(mkt, trade, plan, h):
    """[D, T] cost of one more kWh, averaged over needs within +-h (share of the peak). h = 0 gives
    the jumps between 0, the reserve cost and the cost of unserved energy."""
    need = trade + mkt.base[:, mkt.ws].T + SHOCK[mkt.zs] * mkt.peak - plan[:, mkt.ws].T
    width = max(h, 1e-9) * mkt.peak
    above = lambda edge: np.clip((need - edge) / (2 * width) + 0.5, 0.0, 1.0)
    return RESERVE * above(0.0) + (VOLL - RESERVE) * above(0.1 * mkt.peak)


def marginal_prices(mkt, p, c, h=0.0, scale=1.0, rounds=12, start=None):
    """Price = the ISO's own (smoothed) marginal cost at the average load of all rounds so far, where
    every prosumer answers the price with curvature c. scale < 1 pulls prices towards their mean."""
    load = sum(respond(mkt, p, i)["trade"] for i in range(p.n)) if start is None else start
    for k in range(rounds):
        lam = marginal(mkt, smooth_slope(mkt, load, supply(mkt, load)["plan"], h))
        lam = lam.mean() + scale * (lam - lam.mean())
        answer = sum(respond(mkt, p, i, lam, lam, c, rounds=2)["trade"] for i in range(p.n))
        load = load + (answer - load) * 2 / (k + 3)
    return lam, load


def tracking_prices(mkt, p, c, target, rounds=25, step=0.7, start=None, who=None):
    """Prices under which the group uses the energy ``target`` [T, W, Z] on average in every public
    state: where it takes more than the target, the price rises. c [N]: curvature of each prosumer.
    One unit of price moves a prosumer by about 1/c, so the step is scaled with sum(1/c)."""
    c = np.broadcast_to(np.asarray(c, float), (p.n,))
    who = np.flatnonzero((p.cap > 0) | (p.ev > 0)) if who is None else who
    pull = (1.0 / np.maximum(c[who], 0.05)).sum()           # c = 0: move prices as for c = 0.05
    lam = np.zeros(target.shape) - target / pull if start is None else start
    best, keep, miss, last = np.inf, lam, [], {}
    for k in range(rounds):
        last = {i: respond(mkt, p, i, lam, lam, c[i], rounds=1, warm=last.get(i), path=False) for i in who}
        use = sum(last[i]["use"] for i in who)
        err = use - target
        miss.append(float((np.abs(err) * mkt.pw[:, None] * mkt.pz).sum()))
        if miss[-1] < best:
            best, keep = miss[-1], lam
        lam = lam + step * err / pull
    return keep, miss


def best_menu(mkt, p, pol, ref, ans=None, objective=None, fees=True, sweeps=3):
    """The flat discounts with the highest profit. One discount after the other is improved, over all
    values at which some prosumer changes its mind. Raising one fee alone only sends people to the
    next tariff, so the search starts several times: from the given discounts, and from each tariff
    alone with the others closed (a very high fee)."""
    ans = answers(mkt, p, pol) if ans is None else ans
    score = objective or (lambda r: r["profit"])
    m = np.array([x[1] for x in pol.menu], float)
    build = lambda m: replace(pol, menu=tuple((c, float(v)) for (c, _), v in zip(pol.menu, m)))
    gain = ref["cost"][:, None] - np.array([[a["cost"] for a in row] for row in ans])   # without m
    if m.size > 1:
        starts = [m] + [np.where(np.arange(m.size) == k, 0.0, -CLOSED) for k in range(m.size)]
    else:
        starts = [m]
    found = [_improve(mkt, p, build, score, ref, ans, gain, x, fees, sweeps) for x in starts]
    return build(max(found, key=lambda x: x[0])[1]), ans


CLOSED = 1e3


def _improve(mkt, p, build, score, ref, ans, gain, m, fees, sweeps):
    best = score(settle(mkt, p, build(m), ref, ans))
    for _ in range(sweeps):
        before = best
        for k in range(m.size):
            # only the values at which one prosumer changes its mind matter
            others = np.delete(gain + m, k, 1).max(1, initial=0.0) if m.size > 1 else np.zeros(p.n)
            for v in np.maximum(others, 0.0) - gain[:, k] + 1e-6:
                if v < 0 and not fees:
                    v = 0.0
                trial = m.copy()
                trial[k] = v
                got = score(settle(mkt, p, build(trial), ref, ans))
                if got > best + 1e-9:
                    best, m = got, trial
        if best <= before + 1e-9:
            break
    return best, m


SIZES = np.array([5.0, 10.0, 13.5])


def typical(p, seed=0):
    """What the ISO believes: consumption, panels and first estimates are known, batteries are not.
    It gives 80% of the prosumers a battery, each size equally often, in random order. A car shows
    only as more consumption, so the ISO does not see it either."""
    n = p.n
    some = round(0.8 * n)
    cap = np.concatenate([np.zeros(n - some), SIZES[np.arange(some) % 3]])
    more = 1 + p.ev / p.load.sum(1)
    return replace(p, cap=np.random.default_rng([seed, 41]).permutation(cap),
                   ev=np.zeros(n, np.int64), load=p.load * more[:, None])


def caution(mkt, trade, limit, top=300.0):
    """The smallest caution of the generation plan for which at most ``limit`` kWh per day are not
    served. Returns ``top`` if even that is not enough."""
    if supply(mkt, trade)["eue"] <= limit:
        return VOLL
    lo, hi = VOLL, top
    if supply(mkt, trade, hi)["eue"] > limit:
        return top
    while hi / lo > 1.02:
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if supply(mkt, trade, mid)["eue"] <= limit else (mid, hi)
    return hi


MARGIN = 0.9                            # unserved energy on the ISO's own days, as a share of today's


def secured(mkt, p, pol, ref=None, ans=None, record=None):
    """``pol`` with a generation plan that keeps unserved energy below today's (reliability limit).
    record: today's unserved energy per day as the ISO knows it from its own past. Without it, the ISO
    would compare with what it believes, and with wrong batteries this can be twice the real number."""
    ref = today(mkt, p) if ref is None else ref
    ans = answers(mkt, p, pol) if ans is None else ans
    trade = settle(mkt, p, pol, ref, ans)["trade"]
    return replace(pol, guard=caution(mkt, trade, MARGIN * (ref["supply"]["eue"] if record is None else record)))


def design(short, long, p, cs=(0.2,), steps=2, rounds=25, option=True, fees=True, spread=0.0, scale=1.0,
           start=None, safe=True, record=None):
    """Prices, menu and caution for the population p, without RL: follow the planner with those
    prosumers who take part, plan enough generation (``safe``), choose the flat discounts, and repeat
    for the new set of participants."""
    ref, near = today(long, p), today(short, p)
    c = np.full(p.n, cs[len(cs) // 2], float)
    able = (p.cap > 0) | (p.ev > 0)
    join, lam, best = able.copy(), start, None
    for k in range(steps):
        plan = planner(short, p, {i: near["out"][i] for i in np.flatnonzero(able & ~join)})
        lam, _ = tracking_prices(short, p, c, scale * plan["use"], rounds=rounds if k == 0 else 12,
                                 start=lam, who=np.flatnonzero(able & join))
        pol = Policy(lam + P0, lam + P0 - spread, tuple((x, 0.0) for x in cs), forced=not option)
        ans = answers(long, p, pol)
        if safe:                                            # as if everybody took part
            pol = replace(secured(long, p, replace(pol, forced=True), ref, ans, record),
                          forced=pol.forced)
        if not option:
            return pol
        pol, _ = best_menu(long, p, pol, ref, ans, fees=fees)
        if safe:
            pol = secured(long, p, pol, ref, ans, record)
        r = settle(long, p, pol, ref, ans)
        if best is None or r["profit"] > best[0]:
            best = r["profit"], pol
        join = r["pick"] >= 0
        if not (join & able).any():
            break
        c = np.where(join, np.asarray(cs)[np.maximum(r["pick"], 0)], c)
    return best[1]


HOUR = (7 + np.arange(T) / 2) % 24


def price_changes(pol, x, m=None):
    """``pol`` with changed prices. x [13]: change of scale, 6 waves over the day for all weathers, 2 that
    grow with sunshine, and 4 grid states against the normal one. m: new discount of a single tariff."""
    waves = np.stack([f(2 * np.pi * k * HOUR / 24) for k in (1, 2, 3) for f in (np.sin, np.cos)])
    mean = pol.lam.mean()
    lam = mean + (pol.lam - mean) * (1 + 2 * x[0]) + np.einsum("k,kt->t", x[1:7], waves)[:, None, None]
    lam = lam + (x[7] * waves[0] + x[8] * waves[1])[:, None, None] * np.array([-1, 0, 1.0])[None, :, None]
    lam = lam + np.concatenate([x[9:10], [0.0], x[10:13]])[None, None]
    menu = pol.menu if m is None else ((pol.menu[0][0], float(m)),)
    return replace(pol, lam=lam, mu=lam - (pol.lam - pol.mu), menu=menu)


def search(mkt, p, pol, evals=160, seed=0, size=0.06, record=None):
    """Direct search for a higher profit against best responses, starting from ``pol``: random changes
    of the prices, smooth over the day, by weather and by grid state (cross-entropy method).
    The flat discounts are chosen again at the end."""
    rng, ref = np.random.default_rng([seed, 3]), today(mkt, p)
    warm = [answers(mkt, p, pol)]

    def score(x):
        new = price_changes(pol, x)
        ans = [[respond(mkt, p, i, new.lam, new.mu, c, rounds=1, warm=warm[0][i][k])
                for k, (c, _) in enumerate(pol.menu)] for i in range(p.n)]
        return settle(mkt, p, new, ref, ans)["profit"]

    mean, sd, group = np.zeros(13), np.full(13, size), 16
    best, top = score(mean), mean
    for _ in range(max(evals // group, 1)):
        x = mean + sd * rng.standard_normal((group, 13))
        f = np.array([score(v) for v in x])
        if f.max() > best:
            best, top = f.max(), x[f.argmax()]
        elite = x[np.argsort(-f)[:4]]
        mean, sd = elite.mean(0), 0.5 * sd + 0.5 * elite.std(0)
    out, ans = best_menu(mkt, p, price_changes(pol, top), ref)
    old_ans = answers(mkt, p, pol)                          # never return something worse
    out = secured(mkt, p, out, ref, ans, record)
    return out if settle(mkt, p, out, ref, ans)["profit"] > settle(mkt, p, pol, ref, old_ans)["profit"] \
        else pol


def together(mkt, p, c=0.2, rounds=60, step=0.02, cap=2.0):
    """Both sides learn at once, without foresight: the ISO raises each price in the direction that
    would raise its bills if nobody reacted, and prosumers answer the prices of the last round."""
    ref = today(mkt, p)
    lam = np.full((T, mkt.pw.size, mkt.pz.size), P0)
    warm = [None] * p.n
    for k in range(rounds):
        pol = Policy(lam, lam, ((c, 0.0),))
        ans = [[respond(mkt, p, i, lam, lam, c, rounds=2 if k == 0 else 1, warm=warm[i])]
               for i in range(p.n)]
        warm = [a[0] for a in ans]
        pick = settle(mkt, p, pol, ref, ans)["pick"]
        up = sum((net_load(mkt, p, i) - warm[i]["nhat"])[:, :, None] + warm[i]["use"]
                 for i in range(p.n) if pick[i] >= 0) if (pick >= 0).any() else 0.0
        lam = np.clip(lam + step * up, P0 - cap, P0 + cap)
    return pol


def report(mkt, p, r, ref, S=None):
    """Numbers per prosumer and day. S = cheapest possible supply plus wear (certificate.py)."""
    n = p.n
    out = dict(profit=(r["profit"] - ref["profit"]) / n, saving=r["saving"].mean(),
               supply=(ref["supply"]["cost"] - r["supply"]["cost"]) / n,
               eue=r["supply"]["eue"] / n, eue_today=ref["supply"]["eue"] / n,
               worse=float((r["saving"] < -1e-6).mean()), joined=float((r["pick"] >= 0).mean()))
    if S is not None:
        waste = (r["supply"]["cost"] + r["wear"].sum() - S) / n
        out.update(waste=waste, certificate=r["saving"].mean() + waste,
                   gain=(ref["supply"]["cost"] + sum(o["wear"] for o in ref["out"]) - S) / n)
    return out
