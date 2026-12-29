"""
The best plan of a prosumer with patience gamma (weight of tomorrow's costs against today's).

Discounting a year in one problem fails numerically, because the last days get the weight 0. With
this kind of discounting, a plan made today is still best tomorrow. So ``patient`` plans a window
of days, keeps the first part, and plans again. The window ends when a day weighs less than CUT.
"""

import numpy as np

from research.h5_strategic.core import T
from research.h7_checked_days.model import _battery, _bill, realized, whole
from research.n0_prosumer_model.qp import QP

CUT = 1e-3


def window(world, rule, ck, i, v, b, first, last, level, gamma, daily=False, rest=False, end=None):
    """Battery use (charge, discharge) [days, T] of days first..last-1, given b before them.
    daily: the battery ends every day where it started. rest: it is idle on announced days.
    end: lowest energy after the last day, default ``level`` = the energy at the start."""
    assert not (rule.fine or rule.raw or rule.split or rule.source == "regression")
    assert ck.rate == 1 or not (rule.level or rule.source == "secret")
    days, L = np.arange(first, last), ck.L
    n, block = days.size, days // L
    past = np.where(np.arange(world.days)[:, None] < first, b, 0.0)
    known = realized(world, rule, ck, i, past, v)[0][days]  # baseline if the battery rests from now on
    w = np.repeat(gamma ** np.arange(n, dtype=float), T)
    qp = QP()
    ch, dis = _battery(qp, world, i, n, level, daily, w, end)
    if rest:
        for x in (ch, dis):
            qp.eq([(x[~ck.on[i, days]].ravel(), 1.0)], 0.0)
    al, be, sun = world.alpha[i], world.beta[i], world.sun[days]
    blocks = np.arange(block[0], block[-1] + 1)
    row = [(ch.ravel(), -1.0), (dis.ravel(), 1.0)]
    th = shift = None
    if rule.level:                                          # change of the two levels, per block
        G = ck.level_map(world, rule, i, ck.on[i] * ck.rate)
        tot, th = qp.var(n), qp.var(2 * (blocks.size + 1)).reshape(-1, 2)
        qp.eq([(tot, 1.0)] + [(ch[:, t], -1.0) for t in range(T)] + [(dis[:, t], 1.0) for t in range(T)], 0.0)
        for a, m in enumerate([*blocks, blocks[-1] + 1]):
            used = np.flatnonzero((block < m) & ck.on[i, days])
            qp.eq([(th[a], 1.0)] + [(np.full(2, tot[d]), -G[m][:, days[d]]) for d in used], 0.0)
    if rule.source != "none" and rule.trust and blocks.size > 1:
        gap, shift = qp.var((blocks.size - 1) * T).reshape(-1, T), qp.var(blocks.size * T).reshape(-1, T)
        for a, k in enumerate(blocks[:-1]):
            if rule.source == "announced":
                all_days = np.array([ck.announced[i, k]])
            else:
                all_days = k * L + np.flatnonzero(ck.checked[i, k * L:(k + 1) * L])
            use = np.flatnonzero(np.isin(days, all_days))
            eq = [(gap[a], 1.0)] + [x for d in use for x in ((ch[d], -1.0 / all_days.size),
                                                            (dis[d], 1.0 / all_days.size))]
            if rule.level:
                eq += [(np.full(T, th[a + 1, 0]), al), (np.full(T, th[a + 1, 1]), be * world.sun[all_days].mean())]
            qp.eq(eq, 0.0)
        for a, m in enumerate(blocks):
            qp.eq([(shift[a], 1.0)] + [(gap[c], -ck.W[m, k]) for c, k in enumerate(blocks[:a])], 0.0)
    on, a = np.flatnonzero(ck.on[i, days]), block - blocks[0]
    z = qp.var(on.size * T).reshape(-1, T)
    row = [(z.ravel(), 1.0), (ch[on].ravel(), -1.0), (dis[on].ravel(), 1.0)]
    if shift is not None:
        row += [(shift[a[on]].ravel(), 1.0)]
    if th is not None:
        row += [(np.repeat(th[a[on], 0], T), np.tile(al, on.size)),
                (np.repeat(th[a[on], 1], T), (sun[on][:, None] * be).ravel())]
    qp.eq(row, (world.net[i, days] - known)[on].ravel())
    _bill(qp, rule, z, v[days[on]], w.reshape(n, T)[on].ravel())
    x = qp.solve(1e-7).x
    return x[ch], x[dis]


def patient(world, rule, ck, i, v, gamma, cut=CUT, daily=False, rest=False):
    """(b [days, T], wear [days]) of the best plan with patience gamma per day."""
    D, bat = world.days, world.bat
    if gamma ** D > cut:                                    # weights stay in a safe range
        if not (daily or rest):
            return whole(world, rule, ck, i, v, gamma)[:2]
        ch, dis = window(world, rule, ck, i, v, np.zeros((D, T)), 0, D, world.s0[i], gamma, daily, rest)
        return ch - dis, (ch + dis).sum(1) * bat.wear[i]
    ahead = max(int(np.ceil(np.log(cut) / np.log(gamma))), 2) if gamma > 0 else 1
    keep = max(ahead // 3, 1)
    b, wear, level, first = np.zeros((D, T)), np.zeros(D), world.s0[i], 0
    while first < D:
        last = min(first + ahead + keep, D)
        ch, dis = window(world, rule, ck, i, v, b, first, last, level, gamma, daily, rest)
        n = last - first if last == D else keep
        b[first:first + n] = (ch - dis)[:n]
        wear[first:first + n] = (ch + dis)[:n].sum(1) * bat.wear[i]
        level += (ch[:n] * bat.eta_c[i] - dis[:n] / bat.eta_d[i]).sum()
        level, first = float(np.clip(level, 0, bat.cap[i])), first + n
    return b, wear
