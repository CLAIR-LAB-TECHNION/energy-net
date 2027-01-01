"""
Two reference points for every tariff (README.md):

``cheapest``  a lower bound of the cost of supply and wear: one linear program in which all batteries are one
              battery, all cars are one car, and the future is known. No policy can be cheaper.
``planner``   a controller of all batteries and cars that does not know the future. It is what prices try to
              reach. The generation plan comes from the linear program, the use of the pooled battery and car
              from the same solver as for prosumers.

Panels produce their mean here: the noise of single panels averages out over many prosumers.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from research.s2_continuous_game.game import (COSTS, PU, PW, PZ, RESERVE, SPARE, U, VOLL, X, expected_supply,
                                              hats, locate, net_mean)
from research.s2_continuous_game.prosumers import ETA, EV_MAX, HOME, S, T, average, play, solve


def cheapest(mkt, p, apart=0.0):
    """(lowest cost of supply and wear per day on the path of mkt, its generation plan [T, X]).
    apart [D, T]: trade of prosumers whose batteries cannot be used, beyond their net load."""
    D, W, H = mkt.xs.size, X.size, mkt.xs.size * T
    near = hats(mkt.xs, X)
    need = (near @ net_mean(p).T + apart + mkt.need).ravel()
    B, cap, rate = COSTS.size, p.cap.sum(), np.minimum(p.cap / 2, 5.0).sum() / 2
    # columns: charge, discharge, level, car, reserve, unserved [H each], used blocks [H, B], plan [T, W]
    at = lambda k: slice(k * H, (k + 1) * H)
    n = 6 * H + H * B + T * W
    c, ub, lb = np.zeros(n), np.full(n, np.inf), np.zeros(n)
    c[at(0)] = c[at(1)] = mkt.wear / D
    c[at(4)], c[at(5)] = RESERVE / D, VOLL / D
    c[6 * H:6 * H + H * B] = np.tile(COSTS, H) / D
    ub[at(0)] = ub[at(1)] = rate
    ub[at(2)], ub[at(4)] = cap, SPARE * mkt.fleet
    ub[6 * H:6 * H + H * B] = np.tile(mkt.sizes, H)
    ub[at(3)] = np.tile(np.arange(T) >= HOME, D) * EV_MAX * (p.ev > 0).sum()
    I, Z = sparse.identity(H, format="csr"), sparse.csr_matrix((H, H))
    blocks = sparse.csr_matrix((np.ones(H * B), (np.repeat(np.arange(H), B), np.arange(H * B))), (H, H * B))
    d, k = np.nonzero(near)
    rows = (d[:, None] * T + np.arange(T)).ravel()
    cols = (np.arange(T) * W + k[:, None]).ravel()
    plan = sparse.csr_matrix((np.repeat(near[d, k], T), (rows, cols)), (H, T * W))
    N, M = sparse.csr_matrix((H, H * B)), sparse.csr_matrix((H, T * W))
    cover = sparse.hstack([I, -I, Z, I, -I, -I, -blocks, M], format="csr")
    back = sparse.diags([np.ones(H - 1)], [-1], format="csr")
    level = sparse.hstack([-ETA * I, I / ETA, I - back, Z, Z, Z, N, M], format="csr")
    fixed = sparse.hstack([Z, Z, Z, Z, Z, Z, blocks, -plan], format="csr")      # used blocks = the plan
    day = sparse.csr_matrix((np.ones(H), (np.repeat(np.arange(D), T), np.arange(H))), (D, H))
    pad = sparse.csr_matrix((D, H))
    full = sparse.hstack([pad, pad, pad, day, pad, pad, sparse.csr_matrix((D, H * B + T * W))], format="csr")
    first = np.zeros(H)
    first[0] = cap / 2
    res = linprog(c, A_ub=cover, b_ub=-need, A_eq=sparse.vstack([level, fixed, full]),
                  b_eq=np.concatenate([first, np.zeros(H), np.full(D, float(p.ev.sum()))]),
                  bounds=np.stack([lb, ub], 1), method="highs-ipm")
    if res.status != 0:
        raise RuntimeError(res.message)
    return float(res.fun), res.x[6 * H + H * B:].reshape(T, W)


def planner(mkt, p, plan, apart=None):
    """The controller for a given generation plan [T, X]. apart [T, X, U]: mean use of batteries that it does
    not control (p must then leave them out). dict: use [T, X, U], and ``control(path)`` = (trade beyond the
    net load [D, T], wear per day) on any path."""
    cap, rate, ev = float(p.cap.sum()), float(np.minimum(p.cap / 2, 5.0).sum() / 2), float(p.ev.sum())
    unit = max(cap / 10.0, 1.0)                             # scale to the size of one battery
    fast = EV_MAX * (p.ev > 0).sum() / unit
    gap = (net_mean(p) + mkt.others[:, None] - mkt.utility[:, None] * X - plan)[:, :, None] + mkt.shock(U)
    gap = (gap if apart is None else gap + apart) / unit
    one = np.ones_like(gap)
    args = (RESERVE * one, VOLL * one, gap, SPARE * mkt.fleet / unit * one)
    after, act, _ = solve(1, *args, np.zeros(X.size), 0.0, mkt.wear, cap / unit, rate / unit, ev / unit, fast, PZ, PW,
                          np.zeros((U.size, S)), 40, 1e-5)
    use = average(act, gap, mkt.wear, cap / unit, ev / unit, fast, PZ, PU, PW)[0]

    def control(path):
        near = hats(path.xs, X)
        net = near @ (net_mean(p) + mkt.others[:, None] - mkt.utility[:, None] * X - plan).T \
            + mkt.shock(path.us)
        o = np.ones_like(net)
        g, wear = play(1, RESERVE * o, VOLL * o, net / unit, SPARE * mkt.fleet / unit * o, np.zeros(path.xs.size),
                       0.0, mkt.wear, cap / unit, rate / unit, ev / unit, fast, after, *locate(path.xs, X),
                       hats(path.us, U).reshape(*path.us.shape, U.size))
        return g * unit, float(wear.mean() * unit)

    return dict(use=use * unit, control=control)


def best_plan(mkt, p, short, rounds=2):
    """Generation plan and controller together: start from the linear program on ``short``, then choose the
    plan for the controller's own use of energy, and the controller for this plan, as long as this helps."""
    bound, plan = cheapest(short, p)
    best = None
    for _ in range(rounds):
        q = planner(mkt, p, plan)
        s = expected_supply(mkt, net_mean(p)[:, :, None] + q["use"])
        if best is not None and s["cost"] >= best[0]:
            break
        best = s["cost"], q, s
        plan = s["plan"]
    return dict(best[1], plan=best[2]["plan"], bound=bound, supply=best[2])
