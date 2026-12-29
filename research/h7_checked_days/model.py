"""
Announced measuring days that are checked against ordinary days, with a fine (README.md).

Symbols as in h5_strategic/core.py. The program is cut into blocks of L days. In block k:
    a_k      the announced measuring day (old tariff). The other L - 1 days are program days
    Q_k      the days that are checked: N secret program days, or all of them
    R_k      [T] surprise of a reading: usage minus first estimate (kWh per hour)
The baseline of block m uses blocks before m only:
    nhat = first + level part + trust_m * sum_k weight_k gap_k ,   weight_k ~ decay^(m-1-k), sum 1
    level part  drift that shows in the DAILY TOTAL of the checked days. A battery moves energy
                between hours but creates none, so it can hardly change this number
    gap_k       what the reading shows beyond first + level part
    fine        on a checked day, (value of the gap part of nhat on that day - tol)+ / (N/(L-1))
    split       the gap part counts only in the linear payment v'(q - nhat). The quadratic charge
                and the ISO's forecast use nhat without it, so no announced reading can move them
"""

from dataclasses import dataclass
from functools import partial

import numpy as np

from energy_net.market import make_synthetic_market
from research.h5_strategic.core import P0, T, Design, World, prices
from research.n0_prosumer_model.batteries import hourly
from research.n0_prosumer_model.qp import QP


@dataclass(frozen=True)
class Rule:
    """source: whose hourly readings correct the baseline, "announced", "secret" or "none".
    checks: secret days per block, 0 = all program days. trust < 1 is constant, grow = g makes
    it trust * k/(k + g) after k readings. level: use daily totals. raw: expected fine per kWh
    of distance from the baseline (cu). fine: charge the value of the gap part above ``tol``
    (cu per day). split: keep the gap part out of the quadratic charge and the forecast.
    rest: one announced day per block is billed at the old tariff. Only "announced" needs it.
    source "regression": the method of Muthirayan and Khargonekar (arXiv 2303.15617, Eq. 4), for
    every hour on its own. Least squares of the usage on 1, sunshine and the price difference v of
    that hour, over ALL past days with equal weight. The baseline is the prediction for v = 0."""

    source: str = "announced"
    trust: float = 1.0
    grow: float = 0.0
    decay: float = 0.65
    checks: int = 4
    level: bool = False
    level_decay: float = 0.3
    raw: float = 0.0
    fine: float = 0.0
    tol: float = 0.2
    split: bool = False
    rest: bool = True
    c: float = 0.1

    def __post_init__(self):
        assert not self.split or (self.source == "announced" and not self.raw)
        assert self.rest or self.source != "announced"
        assert self.source != "regression" or not (self.level or self.fine or self.rest or self.checks)


class CheckedWorld(World):
    """h5 World, plus the two parts of the first estimate (load ``alpha`` and solar ``beta`` x sun)
    and, if ``profile`` > 0, a gradual change of the daily profile: the load of every hour is
    multiplied by exp(g1 cos + g2 sin), with g1 and g2 daily random walks that give each hour a
    standard deviation of ``profile`` after one year."""

    def __init__(self, seed, days=360, share=0.3, profile=0.0, new=False, n=20, history=28):
        super().__init__(seed, n=n, days=days, share=share, history=history)
        m = make_synthetic_market(n_prosumers=n, days=history + days, seed=seed,
                                  units_per_class=2, prosumer_energy_share=share)
        clear = np.array([m.population.day(k)[1].sum() for k in range(history + days)])
        self.sun = (clear / clear.max())[history:]
        before = np.stack([np.ones(history), (clear / clear.max())[:history]], 1)
        self.known = before.T @ before + np.diag([1e-6, 0.05])  # what the first estimate is worth
        x = np.stack([np.ones(days), self.sun], 1)
        coef = np.linalg.lstsq(x, self.frozen.transpose(1, 0, 2).reshape(days, -1), rcond=None)[0]
        self.alpha, self.beta = coef.reshape(2, n, T)
        if profile:
            pv = np.stack([hourly(m.day_inputs(k)[1]) for k in range(history, history + days)], 1)
            rng = np.random.default_rng([seed, 77])
            g = np.cumsum(rng.standard_normal((2, n, days)), 2) * profile / np.sqrt(365)
            t = 2 * np.pi * (np.arange(T) + 0.5) / T
            self.net = self.net + (self.net + pv) * (
                np.exp(g[0][:, :, None] * np.cos(t) + g[1][:, :, None] * np.sin(t)) - 1)
            old = self.net.sum(0)
            self.old_cost = np.array([z.cost(y) for z, y in zip(self.grids, old)])
            self.old_eue = np.array([z.eue(y) for z, y in zip(self.grids, old)])
        self.new = new
        if new:                                             # no history: the class average
            self.alpha = np.repeat(self.alpha.mean(0)[None], n, 0)
            self.beta = np.repeat(self.beta.mean(0)[None], n, 0)
            self.known = np.diag([1.0, np.mean(self.sun ** 2)])  # counts like one day
            self.frozen = self.alpha[:, None] + self.beta[:, None] * self.sun[None, :, None]


class Checks:
    """Announced and checked days, and the linear maps from readings to baselines."""

    def __init__(self, world, rule, L):
        self.L, self.blocks, n = L, world.days // L, world.n
        assert self.blocks * L == world.days
        rng = np.random.default_rng([world.seed, 31])
        start = L * np.arange(self.blocks)
        self.announced = start + rng.integers(0, L, (n, 1))                     # [N, blocks]
        self.on = np.ones((n, world.days), bool)                                # program days
        if rule.rest:
            np.put_along_axis(self.on, self.announced, False, 1)
        program = L - rule.rest                             # program days per block
        self.checked = np.zeros((n, world.days), bool)
        for i in range(n):
            for k in range(self.blocks):
                days = start[k] + np.flatnonzero(self.on[i, start[k]:start[k] + L])
                self.checked[i, rng.permutation(days)[:rule.checks or L]] = True
        self.rate = (rule.checks or program) / program      # chance that a program day is checked
        self.W = np.zeros((self.blocks, self.blocks))       # W[m, k]: weight of block k in block m
        for m in range(1, self.blocks):
            w = rule.decay ** (m - 1 - np.arange(m, dtype=float))
            self.W[m, :m] = rule.trust * (m / (m + rule.grow)) * w / w.sum()

    def level_map(self, world, rule, i, use):
        """G[m, 2, days]: (load level - 1, solar level - 1) known at the start of block m, as a
        linear map of the surprises in the daily totals. use [days]: weight of each day."""
        A, B = world.alpha[i].sum(), world.beta[i].sum()
        x = np.stack([np.full(world.days, A), B * world.sun])
        prior = np.diag([A * A, B * B * np.mean(world.sun ** 2) * (1.0 if world.new else 1e6)]) \
            + 1e-6 * np.eye(2)                              # each counts like one day, or is known
        G = np.zeros((self.blocks + 1, 2, world.days))
        if rule.level:
            block = np.arange(world.days) // self.L
            for m in range(1, self.blocks + 1):
                w = use * (block < m) * rule.level_decay ** np.maximum(m - 1 - block, 0.0)
                G[m] = np.linalg.solve(prior + (x * w) @ x.T, x * w)
        return G


def regression_map(world, ck, v):
    """(X [days, T, 3], K [blocks, T, 2, 3]): X = (1, sunshine, v). In block m the correction of
    the first estimate is K[m, t] @ sum of X[d, t] * surprise[d, t] over all days d before m:
    (constant, times sunshine). The readings before the program enter through world.known."""
    X = np.stack([np.ones_like(v), np.repeat(world.sun[:, None], T, 1), v], 2)
    A = np.zeros((ck.blocks, T, 3, 3))
    A[:, :, :2, :2], A[:, :, 2, 2] = world.known, 1e-9
    for m in range(1, ck.blocks):
        A[m] += np.einsum("dtr,dts->trs", X[:m * ck.L], X[:m * ck.L])
    return X, np.linalg.inv(A)[:, :, :2]


def realized(world, rule, ck, i, b, v):
    """([days, T] baseline, [days, T] gap part) that the schedule b [days, T] leads to."""
    u = world.net[i] - world.frozen[i] + b
    if rule.source == "regression":
        X, K = regression_map(world, ck, v)
        past = np.cumsum((X * u[:, :, None]).reshape(ck.blocks, ck.L, T, 3).sum(1), 0)
        th = np.zeros((ck.blocks, T, 2))
        th[1:] = np.einsum("mtcr,mtr->mtc", K[1:], past[:-1])
        th = np.repeat(th, ck.L, 0)
        return world.frozen[i] + th[:, :, 0] + th[:, :, 1] * world.sun[:, None], 0 * b
    G = ck.level_map(world, rule, i, ck.checked[i].astype(float))
    theta = G @ u.sum(1)                                    # [blocks + 1, 2]
    part = lambda th, d: th[0] * world.alpha[i] + th[1] * world.beta[i] * world.sun[d]
    gap = np.zeros((ck.blocks, T))
    for k in range(ck.blocks):
        if rule.source == "announced":
            d = ck.announced[i, k]
            gap[k] = u[d] - part(theta[k + 1], d)
        elif rule.source == "secret":
            days = k * ck.L + np.flatnonzero(ck.checked[i, k * ck.L:(k + 1) * ck.L])
            gap[k] = np.mean([u[d] - part(theta[k + 1], d) for d in days], 0)
    shift = np.repeat(ck.W @ gap, ck.L, 0)
    level = np.stack([part(theta[d // ck.L], d) for d in range(world.days)])
    return world.frozen[i] + level + shift, shift


def _battery(qp, world, i, D, s0, daily, w=1.0, end=None):
    """w: weight of the costs of each hour, for prosumers that discount later days.
    end: lowest energy after the last hour, default s0 = the energy at the start."""
    bat, H = world.bat, D * T
    ch, dis = qp.var(H, 0, bat.rate_c[i]), qp.var(H, 0, bat.rate_d[i])
    s, head = qp.var(H, 0, bat.cap[i]), np.zeros(H)
    head[0] = 1.0
    qp.eq([(s, 1.0), (np.roll(s, 1), head - 1.0), (ch, -bat.eta_c[i]), (dis, 1 / bat.eta_d[i])],
          head * s0)
    if daily:
        qp.eq([(s[T - 1::T], 1.0)], s0)
    else:
        qp.le([(s[-1:], -1.0)], -(s0 if end is None else end))
    qp.linear(ch, w * (bat.wear[i] + P0))
    qp.linear(dis, w * (bat.wear[i] - P0))
    return ch.reshape(D, T), dis.reshape(D, T)


def _bill(qp, rule, z, v, w=1.0):
    """New tariff on the deviations z (variables), and the raw fine on their size."""
    z = z.ravel()
    qp.linear(z, w * v.ravel())
    qp.square(z, rule.c * w)
    if rule.raw:
        y = qp.var(z.size, 0.0)
        qp.le([(z, 1.0), (y, -1.0)], 0.0)
        qp.le([(z, -1.0), (y, -1.0)], 0.0)
        qp.linear(y, rule.raw)


def one_day(world, rule, ck, i, v):
    """Every day on its own: ignores all effects on later baselines."""
    b, wear = np.zeros((world.days, T)), np.zeros(world.days)
    bat, L = world.bat, ck.L
    moves = rule.source in ("secret", "regression") or rule.level   # later baselines see program days
    for k in range(ck.blocks if moves else 1):
        now = np.arange(k * L, (k + 1) * L) if moves else np.arange(world.days)
        now = now[ck.on[i, now]]                            # at rest on announced days
        nhat, shift = realized(world, rule, ck, i, b, v)
        base = (nhat - shift if rule.split else nhat)[now]  # then v'shift is a constant
        qp = QP()
        ch, dis = _battery(qp, world, i, now.size, world.s0[i], True)
        z = qp.var(now.size * T).reshape(now.size, T)
        qp.eq([(z.ravel(), 1.0), (ch.ravel(), -1.0), (dis.ravel(), 1.0)],
              (world.net[i, now] - base).ravel())
        _bill(qp, rule, z, v[now])
        x = qp.solve(1e-7).x
        b[now], wear[now] = x[ch] - x[dis], (x[ch] + x[dis]).sum(1) * bat.wear[i]
    return b, wear


def whole(world, rule, ck, i, v, gamma=1.0):
    """The whole program at once: (b, wear, expected cost without P0 times the net load).

    gamma: patience, the weight of tomorrow's costs against today's. 1 = a planner.

    Knows prices, net loads, announced days and the rule. Exact expected cost over the secret
    days, except that daily totals enter with their mean over the program days (exact if all
    days are checked)."""
    D, L, B, on = world.days, ck.L, ck.blocks, ck.on[i]
    u = world.net[i] - world.frozen[i]
    qp = QP()
    assert gamma == 1 or not (rule.fine or rule.raw or rule.split or (ck.rate < 1 and rule.level))
    w = gamma ** np.arange(D, dtype=float)                  # weight of each day's costs
    ch, dis = _battery(qp, world, i, D, world.s0[i], False, np.repeat(w, T))
    terms = lambda d, a=1.0: [(ch[d], -a), (dis[d], a)]
    al, be = world.alpha[i], world.beta[i]
    th = None
    if rule.level:                                          # daily totals and what they say
        G = ck.level_map(world, rule, i, on * ck.rate)
        tot = qp.var(D)
        qp.eq([(tot, 1.0)] + [(ch[:, t], -1.0) for t in range(T)]
              + [(dis[:, t], 1.0) for t in range(T)], u.sum(1))
        th = qp.var(2 * (B + 1)).reshape(B + 1, 2)
        used = np.flatnonzero(on)
        qp.eq([(th.ravel(), 1.0)] + [(np.full(2 * (B + 1), tot[d]), -G[:, :, d].ravel())
                                     for d in used], 0.0)
    shift = qp.var(B * T).reshape(B, T)
    if rule.source in ("none", "regression") or rule.trust == 0:
        qp.eq([(shift.ravel(), 1.0)], 0.0)
    else:
        gap = qp.var(B * T).reshape(B, T)
        for k in range(B):
            if rule.source == "announced":
                d = ck.announced[i, k]
                row, rhs, sun = [(gap[k], 1.0)] + terms(d), u[d], world.sun[d]
            else:                                           # mean over the program days
                ds = k * L + np.flatnonzero(on[k * L:(k + 1) * L])
                row = [(gap[k], 1.0)] + [t for d in ds for t in terms(d, 1 / ds.size)]
                rhs, sun = u[ds].mean(0), world.sun[ds].mean()
                extra = (1 - ck.rate) / (rule.checks or ds.size) / (ds.size - 1)
                later = (ck.W[:, k] ** 2).sum() * ds.size
                if extra > 0 and later > 0:                 # variance of the mean of N random days
                    assert gamma == 1
                    assert not rule.level                   # then gap[k] is that mean
                    dev = qp.var(ds.size * T)
                    qp.eq([(dev, 1.0), (ch[ds].ravel(), -1.0), (dis[ds].ravel(), 1.0),
                           (np.tile(gap[k], ds.size), 1.0)], u[ds].ravel())
                    qp.square(dev, rule.c * later * extra)
            if rule.level:
                row += [(np.full(T, th[k + 1, 0]), al), (np.full(T, th[k + 1, 1]), be * sun)]
            qp.eq(row, rhs)
        for m in range(B):
            qp.eq([(shift[m], 1.0)] + [(gap[k], -ck.W[m, k]) for k in range(m)], 0.0)
    fit = None
    if rule.source == "regression":
        X, K = regression_map(world, ck, v)
        # running sums up to each block, divided by their number of days, so that all are of size 1
        past, fit = qp.var(B * T * 3).reshape(B, T, 3), qp.var(B * T * 2).reshape(B, T, 2)
        for k in range(B):                                  # sum of X * surprise up to block k
            d = np.arange(k * L, (k + 1) * L)
            a = 1.0 / ((k + 1) * L)
            before = [(past[k - 1].ravel(), -k / (k + 1))] if k else []
            qp.eq([(past[k].ravel(), 1.0)] + before
                  + [t for j in d for t in ((np.repeat(ch[j], 3), -a * X[j].ravel()),
                                            (np.repeat(dis[j], 3), a * X[j].ravel()))],
                  a * (X[d] * u[d][:, :, None]).sum(0).ravel())
        for m in range(B):
            qp.eq([(fit[m].ravel(), 1.0)] + [(np.repeat(past[m - 1, :, r], 2),
                                              -m * L * K[m, :, :, r].ravel())
                                             for r in range(3) if m], 0.0)
    ds = np.flatnonzero(on)
    m = ds // L
    z = qp.var(ds.size * T).reshape(ds.size, T)
    row = [(z.ravel(), 1.0), (ch[ds].ravel(), -1.0), (dis[ds].ravel(), 1.0)]
    if rule.split:                                          # z is q - (nhat - shift)
        for k in range(B):
            qp.linear(shift[k], -v[ds[m == k]].sum(0))
    else:
        row += [(shift[m].ravel(), 1.0)]
    if rule.level:
        row += [(np.repeat(th[m, 0], T), np.tile(al, ds.size)),
                (np.repeat(th[m, 1], T), (world.sun[ds][:, None] * be).ravel())]
    if fit is not None:
        row += [(fit[m, :, 0].ravel(), 1.0), (fit[m, :, 1].ravel(), np.repeat(world.sun[ds], T))]
    qp.eq(row, u[ds].ravel())
    _bill(qp, rule, z, v[ds], np.repeat(w[ds], T))
    if rule.fine:
        f = qp.var(ds.size, 0.0)
        qp.le([(shift[m, t], v[ds, t]) for t in range(T)] + [(f, -1.0)], rule.tol)
        qp.linear(f, rule.fine)
    for tol in (1e-7, 1e-6, 1e-5):                          # the regression rule can need a looser one
        try:
            sol = qp.solve(tol)
            break
        except RuntimeError:
            if tol == 1e-5:
                raise
    x = sol.x
    return x[ch] - x[dis], (x[ch] + x[dis]).sum(1) * world.bat.wear[i], sol.objective


def play(world, rule, behaviour, L, rounds=3, gamma=1.0):
    """Everyone responds, the ISO reprices, repeat. behaviour: "day" or "whole". gamma: patience."""
    ck, n, design = Checks(world, rule, L), world.n, Design(c=rule.c)
    idle = lambda v: np.stack([realized(world, rule, ck, i, 0 * v, v)[0] for i in range(n)])
    rest = idle(np.zeros((world.days, T)))
    base, v, gap, last = rest, None, 0.0, None              # base: what the ISO forecasts with
    follow = one_day if behaviour == "day" else partial(whole, gamma=gamma)
    for _ in range(rounds):
        if last is not None and np.abs(base - last).max() < 1e-9:
            break                                           # nobody moved a baseline
        last = base
        new = prices(world, design, base.sum(0))
        gap = 0.0 if v is None else float(np.abs(new - v).mean())
        v = new if v is None else 0.5 * (v + new)
        out = [follow(world, rule, ck, i, v)[:2] for i in range(n)]
        b, wear = np.stack([o[0] for o in out]), np.stack([o[1] for o in out])
        both = [realized(world, rule, ck, i, b[i], v) for i in range(n)]
        nhat, shift = np.stack([x[0] for x in both]), np.stack([x[1] for x in both])
        base = nhat - shift if rule.split else nhat
    return score(world, rule, ck, v, b, wear, nhat, shift, idle(v), gap)


def fines(world, rule, ck, v, b, nhat, shift):
    """[N, days] fines that are really charged, on the checked days."""
    z = world.net + b - nhat
    size = rule.raw * np.abs(z).sum(2) + rule.fine * np.maximum((shift * v).sum(2) - rule.tol, 0)
    return size * ck.checked / ck.rate


def score(world, rule, ck, v, b, wear, nhat, shift, rest, gap):
    z, on = world.net + b - nhat, ck.on
    fine = fines(world, rule, ck, v, b, nhat, shift)
    square = ((z + shift if rule.split else z) ** 2).sum(2)
    bills = P0 * b.sum(2) + ((z * v).sum(2) + 0.5 * rule.c * square) * on + fine
    load = world.net.sum(0) + b.sum(0)
    cost = np.array([g.cost(x) for g, x in zip(world.grids, load)])
    eue = np.array([g.eue(x) for g, x in zip(world.grids, load)])
    n, days = world.n, world.days
    mean = lambda x: float((np.abs(x) * on[:, :, None]).sum() / on.sum())
    return dict(extra=(bills + wear).sum(1) / days,
                profit=float((bills.sum() - (cost - world.old_cost).sum()) / (n * days)),
                gain=float((world.old_cost - cost).sum() - wear.sum()) / (n * days),
                eue=float((eue - world.old_eue).mean()), old_eue=float(world.old_eue.mean()),
                moved=mean(nhat - rest), error=mean(nhat - world.net),
                used=float(np.abs(b).sum() / (n * days)), fine=float(fine.sum() / (n * days)),
                fined=np.round(fine.sum(1) / days, 5), gap=gap, b=b, v=v, nhat=nhat, wear=wear)
