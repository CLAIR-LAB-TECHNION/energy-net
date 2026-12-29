"""
The certificate (THEORY.md): how far the ISO's profit can be from the best profit.

    best profit - profit  <=  (what prosumers save against today)  +  (supply cost and wear above S)

S is the lowest cost of supply plus battery wear that anybody could reach on this path of public
states. ``cheapest`` computes a lower bound of S as one linear program: all batteries are pooled into
one, all cars into one, and the pool knows the whole path. The generation plan does not know it, as in
the game. Pooling and knowing the future can only lower the cost, so the certificate stays valid.
"""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from research.s1_price_game.game import RESERVE, SHOCK, VOLL, net_load
from research.s1_price_game.prosumers import ETA, EV_MAX, HOME, WEAR, T


def cheapest(mkt, p, fixed=None, with_plan=False, voll=VOLL):
    """S per day, and with ``with_plan`` also the generation plan [T, W]. fixed [D, T]: inflexible trade, default the net loads of all prosumers."""
    D, W = mkt.ws.size, mkt.pw.size
    H = D * T
    if fixed is None:
        net = sum(net_load(mkt, p, i) for i in range(p.n))
        fixed = net[:, mkt.ws].T
    need = (fixed + mkt.base[:, mkt.ws].T + SHOCK[mkt.zs] * mkt.peak).ravel()
    sizes, costs = mkt.blocks
    B = sizes.size
    cap, rate = p.cap.sum(), np.minimum(p.cap / 2, 5.0).sum() / 2
    cars = np.flatnonzero(p.ev)
    share = np.bincount(mkt.ws, minlength=W) / D            # share of the days with weather w
    # columns: charge, discharge, level, car, reserve, unserved [H each], plan blocks [T, W, B]
    at = lambda k: slice(k * H, (k + 1) * H)
    n = 6 * H + T * W * B
    c, ub = np.zeros(n), np.full(n, np.inf)
    c[at(0)] = c[at(1)] = WEAR / D
    c[at(4)], c[at(5)] = RESERVE / D, voll / D
    c[6 * H:] = (share[None, :, None] * costs * np.ones((T, W, B))).ravel()
    ub[at(0)] = ub[at(1)] = rate
    ub[at(2)], ub[at(4)] = cap, 0.1 * mkt.peak
    ub[6 * H:] = np.broadcast_to(sizes, (T, W, B)).ravel()
    home = np.tile(np.arange(T) >= HOME, D)
    ub[at(3)] = home * EV_MAX * cars.size
    I = sparse.identity(H, format="csr")
    t, w = np.tile(np.arange(T), D), np.repeat(mkt.ws, T)
    col = ((t * W + w)[:, None] * B + np.arange(B)).ravel()
    plan = sparse.csr_matrix((np.ones(H * B), (np.repeat(np.arange(H), B), col)), (H, T * W * B))
    Z = sparse.csr_matrix((H, H))
    A = sparse.hstack([I, -I, Z, I, -I, -I, -plan], format="csr")               # demand is covered
    back = sparse.diags([np.ones(H - 1)], [-1], format="csr")
    level = sparse.hstack([-ETA * I, I / ETA, I - back, Z, Z, Z,
                           sparse.csr_matrix((H, T * W * B))], format="csr")
    first = np.zeros(H)
    first[0] = cap / 2
    day = sparse.csr_matrix((np.ones(H), (np.repeat(np.arange(D), T), np.arange(H))), (D, H))
    pad = sparse.csr_matrix((D, H))
    full = sparse.hstack([pad, pad, pad, day, pad, pad, sparse.csr_matrix((D, T * W * B))], format="csr")
    res = linprog(c, A_ub=A, b_ub=-need, A_eq=sparse.vstack([level, full]),
                  b_eq=np.concatenate([first, np.full(D, float(p.ev.sum()))]),
                  bounds=np.stack([np.zeros(n), ub], 1), method="highs-ipm")
    if res.status != 0:
        raise RuntimeError(res.message)
    if with_plan:
        return float(res.fun), res.x[6 * H:].reshape(T, W, B).sum(2)
    return float(res.fun)
