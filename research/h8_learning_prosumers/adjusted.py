"""
The adjusted price of Theorem 1 (THEORY.md), for every baseline rule of h7_checked_days.

    adjusted price of day j = p0 + y_j - sum over later days d of gamma^(d-j) B_jd' y_d
    y_d = v_d + c (q_d - nhat_d) on program days, 0 on days at the old tariff

``later`` computes the sum exactly, by running the linear map readings -> baselines backwards.
"""

import numpy as np

from research.h5_strategic.core import P0, T
from research.h7_checked_days.model import _battery, realized, regression_map
from research.n0_prosumer_model.qp import QP


def later(world, rule, ck, i, v, y, gamma=1.0):
    """[days, T]: what one more kWh in each reading earns on later days (cu per kWh)."""
    D, L, B = world.days, ck.L, ck.blocks
    w = gamma ** np.arange(D, dtype=float)
    block = np.arange(D) // L
    wy = w[:, None] * y
    out = np.zeros((D, T))
    if rule.source == "regression":
        X, K = regression_map(world, ck, v)
        f = np.stack([wy, wy * world.sun[:, None]], 2).reshape(B, L, T, 2).sum(1)   # [B, T, 2]
        back = np.einsum("mtcr,mtc->mtr", K, f)
        back = np.concatenate([np.cumsum(back[::-1], 0)[::-1][1:], np.zeros((1, T, 3))])
        out = np.einsum("dtr,dtr->dt", X, back[block])
    else:
        al, be = world.alpha[i], world.beta[i]
        th = np.zeros((B + 1, 2))                           # value of the two levels per block
        np.add.at(th, block, np.stack([wy @ al, (wy @ be) * world.sun], 1))
        if rule.source != "none":
            g = ck.W.T @ wy.reshape(B, L, T).sum(1)         # [B, T] value of the hourly surprise
            for k in range(B):
                if rule.source == "announced":
                    d = np.array([ck.announced[i, k]])
                else:
                    d = k * L + np.flatnonzero(ck.checked[i, k * L:(k + 1) * L])
                out[d] += g[k] / d.size
                th[k + 1] -= [g[k] @ al, (g[k] @ be) * world.sun[d].mean()]
        if rule.level:
            G = ck.level_map(world, rule, i, ck.checked[i].astype(float))
            out += np.einsum("mcd,mc->d", G, th)[:, None]   # the same for every hour of a day
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w[:, None] > 0, out / w[:, None], 0.0)


def adjusted(world, rule, ck, i, v, b, gamma=1.0):
    """([days, T] adjusted price, [days, T] part from later days) for the schedule b."""
    z = world.net[i] + b - realized(world, rule, ck, i, b, v)[0]
    y = (v + rule.c * z) * ck.on[i][:, None]
    back = later(world, rule, ck, i, v, y, gamma)
    return P0 + y - back, back


def fixed_price_cost(world, i, price, b, wear, gamma=1.0):
    """(cost of b, lowest possible cost) of one battery that faces the hourly prices as given."""
    D = world.days
    w = gamma ** np.arange(D, dtype=float)
    qp = QP()
    ch, dis = _battery(qp, world, i, D, world.s0[i], False, np.repeat(w, T))
    extra = (np.repeat(w, T) * (price - P0).ravel()).reshape(D, T)
    qp.linear(ch, extra)
    qp.linear(dis, -extra)
    return float(w @ ((price * b).sum(1) + wear)), qp.solve(1e-9).objective


def full_days(rule, ck, i, gamma=1.0):
    """[days] number of full days for which the hours of each reading count (kappa_j)."""
    D, L, B = ck.on.shape[1], ck.L, ck.blocks
    out, block = np.zeros(D), np.arange(D) // L
    for j in range(D):
        k = block[j]
        used = ck.announced[i, k] == j if rule.source == "announced" else rule.source == "secret"
        if used:
            share = 1.0 if rule.source == "announced" else 1.0 / L
            d = np.arange((k + 1) * L, D)
            d = d[ck.on[i, d]]
            out[j] = share * (gamma ** (d - j) * ck.W[block[d], k]).sum()
    return out
