"""
Secret measuring days (README.md). Symbols as in h5_strategic/core.py. Extra ones:

    L        days in a block, one measuring day per prosumer and block
    J[i, k]  measuring day of prosumer i in block k (counted from the start of the program)
    R[k]     [T] surprise on that day: reading minus first estimate (kWh per hour)
    design.w is the trust rho, design.window the number of readings in a baseline
"""

import numpy as np

from research.h5_strategic.core import P0, T, Design, World, prices  # noqa: F401
from research.n0_prosumer_model.qp import QP


def draw(world, L):
    """[N, blocks] secret measuring days."""
    blocks = world.days // L
    assert blocks * L == world.days
    rng = np.random.default_rng([world.seed, 23])
    return rng.integers(0, L, (world.n, blocks)) + L * np.arange(blocks)


def used(k, window):
    """Blocks whose readings are in the baseline of block k."""
    return range(max(k - window, 0), k)


def correction(R, k, design):
    """[T] baseline minus first estimate in block k."""
    return design.w / design.window * sum((R[j] for j in used(k, design.window)), np.zeros(T))


def plan(world, design, i, v, R, k0, s_now, plan, L, days_known=None):
    """Battery schedule [days, T] of prosumer i from block k0 on, and the optimal value (cu).

    plan = "day":   only block k0, every day on its own, the battery ends each day at s0.
    plan = "whole": all blocks from k0, minimizing the expected cost over the secret days.
                    With ``days_known`` ([blocks] measuring days) it knows them instead.
    R: surprises of the finished blocks. The value leaves out P0 times the net load."""
    blocks, bat = world.days // L, world.bat
    k1 = blocks if plan == "whole" else k0 + 1
    first, D = k0 * L, (k1 - k0) * L
    H, a, c = D * T, design.power, design.c
    v = v[first:first + D]
    u = (world.net[i] - world.frozen[i])[first:first + D]
    qp = QP()
    ch, dis = qp.var(H, 0, bat.rate_c[i]), qp.var(H, 0, bat.rate_d[i])
    s = qp.var(H, 0, bat.cap[i])
    head = np.zeros(H)
    head[0] = 1.0
    qp.eq([(s, 1.0), (np.roll(s, 1), head - 1.0), (ch, -bat.eta_c[i]), (dis, 1 / bat.eta_d[i])],
          head * s_now)
    if plan == "whole":
        qp.le([(s[-1:], -1.0)], -world.s0[i])
    else:
        qp.eq([(s[T - 1::T], 1.0)], world.s0[i])
    qp.linear(ch, bat.wear[i] + P0)
    qp.linear(dis, bat.wear[i] - P0)
    ch, dis, z = ch.reshape(D, T), dis.reshape(D, T), qp.var(H).reshape(D, T)
    share, mean = design.w / design.window, {}
    if plan == "whole" and design.w > 0:
        for k in range(k0, blocks - 1):                     # expected surprise of block k
            mean[k] = qp.var(T)
            if days_known is not None:
                j = days_known[k] - first
                qp.eq([(mean[k], 1.0), (ch[j], -1.0), (dis[j], 1.0)], u[j])
                continue
            js = range(k * L - first, (k + 1) * L - first)
            qp.eq([(mean[k], 1.0)] + [(ch[j], -1 / L) for j in js] + [(dis[j], 1 / L) for j in js],
                  u[js].mean(0))
            # its variance costs a c/2 (rho/window)^2 on every later day that uses the block
            dev = qp.var(L * T)
            qp.eq([(dev, 1.0), (ch[js].ravel(), -1.0), (dis[js].ravel(), 1.0),
                   (np.tile(mean[k], L), 1.0)], u[js].ravel())
            uses = L * min(design.window, blocks - 1 - k)
            qp.square(dev, a * c * share ** 2 * uses / L)
    for k in range(k0, k1):
        js = slice(k * L - first, (k + 1) * L - first)
        past = sum((R[j] for j in used(k, design.window) if j < k0), np.zeros(T))
        qp.eq([(z[js].ravel(), 1.0), (ch[js].ravel(), -1.0), (dis[js].ravel(), 1.0)]
              + [(np.tile(mean[j], L), share) for j in used(k, design.window) if j in mean],
              (u[js] - share * past).ravel())
    qp.linear(z.ravel(), a * v.ravel())
    qp.square(z.ravel(), a * c)
    sol = qp.solve(1e-7)
    x = sol.x
    return x[ch] - x[dis], (x[ch] + x[dis]).sum(1) * bat.wear[i], x[s].reshape(D, T)[:, -1], \
        sol.objective


def follow(world, design, i, v, J, behaviour, L, replan=True):
    """One prosumer through the program: (b [days, T], wear [days], R [blocks, T])."""
    blocks, kind = world.days // L, "day" if behaviour == "day" else "whole"
    told = J if behaviour == "told" else None
    u = world.net[i] - world.frozen[i]
    b, wear = np.zeros((world.days, T)), np.zeros(world.days)
    R, s = np.zeros((blocks, T)), world.s0[i]
    if kind == "whole" and not replan:                      # one plan, good enough to set prices
        b, wear, _, _ = plan(world, design, i, v, R, 0, s, kind, L, told)
        return b, wear, (u + b)[J]
    for k in range(blocks):
        x, y, level, _ = plan(world, design, i, v, R, k, s, kind, L, told)
        now = slice(k * L, (k + 1) * L)
        b[now], wear[now], s = x[:L], y[:L], level[L - 1]
        R[k] = u[J[k]] + b[J[k]]
    return b, wear, R


def baselines(world, design, R, L):
    """[N, days, T] from the surprises [N, blocks, T]."""
    shift = np.stack([[correction(r, k, design) for k in range(world.days // L)] for r in R])
    return world.frozen + np.repeat(shift, L, axis=1)


def play(world, design, behaviour, L, rounds=3, true_load=False):
    """Everyone responds, the ISO reprices, repeat (as h5_strategic.core.play).

    behaviour: "day", "secret" or "told". true_load: the ISO knows the total net load when it
    sets prices, instead of adding up the baselines. A diagnostic, not a feasible rule."""
    J = draw(world, L)
    u = world.net - world.frozen
    honest = np.stack([u[i][J[i]] for i in range(world.n)])
    R, v, gap = honest, None, 0.0
    if true_load:                                           # prices do not depend on readings
        rounds, v = 1, prices(world, design, world.net.sum(0))
    for r in range(rounds):
        if not true_load:
            new = prices(world, design, baselines(world, design, R, L).sum(0))
            gap = 0.0 if v is None else float(np.abs(new - v).mean())
            v = new if v is None else 0.5 * (v + new)
        out = [follow(world, design, i, v, J[i], behaviour, L, r == rounds - 1)
               for i in range(world.n)]
        R = np.stack([o[2] for o in out])
    b, wear = np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
    return score(world, design, v, b, wear, baselines(world, design, R, L),
                 baselines(world, design, honest, L), gap)


def score(world, design, v, b, wear, nhat, honest, gap):
    """The totals of h5_strategic.core.score, when every day is billed at the new tariff."""
    z = world.net + b - nhat
    bills = P0 * b.sum(2) + design.power * ((z * v).sum(2) + 0.5 * design.c * (z ** 2).sum(2))
    load = world.net.sum(0) + b.sum(0)
    cost = np.array([g.cost(x) for g, x in zip(world.grids, load)])
    eue = np.array([g.eue(x) for g, x in zip(world.grids, load)])
    n, days = world.n, world.days
    return dict(extra=(bills + wear).sum(1) / days,
                profit=float((bills.sum() - (cost - world.old_cost).sum()) / (n * days)),
                gain=float((world.old_cost - cost).sum() - wear.sum()) / (n * days),
                eue=float((eue - world.old_eue).mean()), old_eue=float(world.old_eue.mean()),
                moved=float(np.abs(nhat - honest).sum() / (n * days)),
                error=float(np.abs(nhat - world.net).sum() / (n * days)),
                used=float(np.abs(b).sum() / (n * days)),   # battery throughput, kWh per day
                gap=gap, b=b, v=v, nhat=nhat, wear=wear)
