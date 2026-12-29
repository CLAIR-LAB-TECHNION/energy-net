"""
The ISO: evaluating a policy, and ways to find one (README.md).

``answers`` holds the exact best response of every prosumer to every tariff on the menu. The flat
discounts m do not change what a prosumer does under a tariff, only which tariff it takes, so they
can be optimized without solving the responses again.
"""

from dataclasses import replace

import numpy as np

from research.s1_price_game.game import P0, T, VOLL, Policy, respond, supply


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
    """Every prosumer takes its cheapest tariff. Money per day. ``pick`` = -1: today's tariff."""
    m = np.array([x[1] for x in pol.menu])
    cost = np.array([[a["cost"] for a in row] for row in ans]) - m              # [N, K]
    pick = cost.argmin(1)
    best = cost[np.arange(p.n), pick]
    if not pol.forced:
        pick = np.where(best < ref["cost"] - 1e-9, pick, -1)
    take = [ref["out"][i] if k < 0 else ans[i][k] for i, k in enumerate(pick)]
    own = np.where(pick < 0, ref["cost"], best)
    trade = sum(a["trade"] for a in take)
    s = supply(mkt, trade)
    wear = np.array([a["wear"] for a in take])
    return dict(pick=pick, cost=own, wear=wear, trade=trade, supply=s,
                profit=float((own - wear).sum()) - s["cost"], saving=ref["cost"] - own)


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


def marginal_prices(mkt, p, menu, rounds=12, start=None, trade=None, spread=0.0):
    """Price = the ISO's own marginal cost at the load that this price causes. Found by averaging:
    price k+1 = price k + step (marginal cost - price k). Everyone takes the first tariff here."""
    ref = trade if trade is not None else sum(respond(mkt, p, i)["trade"] for i in range(p.n))
    lam = marginal(mkt, supply(mkt, ref)["slope"]) if start is None else start
    gap = []
    for k in range(rounds):
        out = [respond(mkt, p, i, lam, lam - spread, menu[0][0], rounds=2) for i in range(p.n)]
        mc = marginal(mkt, supply(mkt, sum(o["trade"] for o in out))["slope"])
        gap.append(float(np.abs(mc - lam).mean()))
        lam = lam + (mc - lam) * 2 / (k + 3)
    return np.clip(lam, 0, VOLL), gap


def best_menu(mkt, p, pol, ref, ans=None, objective=None, fees=True, sweeps=3):
    """The flat discounts with the highest profit, one tariff after the other, on a grid that is
    refined around the best value."""
    ans = answers(mkt, p, pol) if ans is None else ans
    score = objective or (lambda r: r["profit"])
    m = np.array([x[1] for x in pol.menu], float)
    build = lambda m: replace(pol, menu=tuple((c, float(v)) for (c, _), v in zip(pol.menu, m)))
    gain = ref["cost"][:, None] - np.array([[a["cost"] for a in row] for row in ans])   # without m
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
    return build(m), ans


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
