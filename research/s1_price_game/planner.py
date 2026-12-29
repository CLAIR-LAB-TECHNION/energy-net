"""
A planner that controls every battery and car itself but does not know the future (README.md).

It is the target that prices try to reach, and a check of the lower bound in certificate.py: the best
real controller lies between the two. The generation plan comes from the linear program, the use of the
pooled battery and car from dynamic programming on (step, weather, grid state, energy levels).
"""

from dataclasses import replace

import numpy as np
from numba import njit

from research.s1_price_game.certificate import cheapest
from research.s1_price_game.game import RESERVE, SHOCK, VOLL, net_load, supply
from research.s1_price_game.prosumers import ETA, EV_MAX, HOME, WEAR, T, average, play

NEED = 10                   # units of energy that the pooled car needs per day


@njit(cache=True)
def _solve(gap, cap, down, up, unit, Pz, pw, reserve, voll, cap_r, sweeps=12, tol=1e-6):
    """gap [T, W, Z]: demand without batteries and cars minus the plan. Same order of events and
    same tables as prosumers.solve. unit: kWh of one unit of the car's need (0 = no car)."""
    W, Z, S = pw.size, Pz.shape[0], 41
    E = NEED if unit > 0 else 0
    d = cap / (S - 1)
    move, car = np.zeros((T, W, Z, S, E + 1), np.int8), np.zeros((T, W, Z, S, E + 1), np.int8)
    end = np.zeros((Z, S))
    for sweep in range(sweeps):
        start = np.zeros((Z, S))
        for w in range(W):
            nxt = np.full((Z, S, E + 1), 1e12)
            nxt[:, :, 0] = Pz @ end
            for t in range(T - 1, -1, -1):
                home = E > 0 and t >= HOME
                now = np.full((Z, S, E + 1), 1e12)
                for z in range(Z):
                    cost = np.empty((down + up + 1, EV_MAX + 1))
                    for a in range(-down, up + 1):
                        b = a * d / ETA if a > 0 else a * d * ETA
                        for e in range(EV_MAX + 1):
                            x = gap[t, w, z] + b + e * unit
                            cost[a + down, e] = WEAR * abs(b) + (reserve * min(x, cap_r)
                                                + voll * max(x - cap_r, 0.0) if x > 0 else 0.0)
                    for s in range(S):
                        for r in range(E + 1 if home else 1):
                            best, ba, be = 1e12, 0, 0
                            for e in range((min(EV_MAX, r) if home else 0) + 1):
                                for a in range(-min(down, s), min(up, S - 1 - s) + 1):
                                    v = cost[a + down, e] + nxt[z, s + a, r - e]
                                    if v < best - 1e-12:
                                        best, ba, be = v, a, e
                            now[z, s, r] = best
                            move[t, w, z, s, r], car[t, w, z, s, r] = ba, be
                if t > 0:
                    nxt = np.full((Z, S, E + 1), 1e12)
                    arrive = E > 0 and t == HOME
                    for r in range(E + 1 if (home and not arrive) else 1):
                        for s in range(S):
                            for z in range(Z):
                                v = 0.0
                                for y in range(Z):
                                    v += Pz[z, y] * now[y, s, E if arrive else r]
                                nxt[z, s, r] = v
            start += pw[w] * now[:, :, 0]
        diff = start - end
        end = start - start[0, 0]
        if diff.max() - diff.min() < tol:
            break
    return move, car


def planner(mkt, p, apart=None, voll=VOLL):
    """dict: ``use`` [T, W, Z] mean energy that batteries and cars take, ``cost`` of supply and wear
    per day on the path of mkt, ``bound`` the lower bound S, ``trade`` [D, T].
    apart: {i: answer to today's tariff} of prosumers whose batteries the planner cannot use. Their
    trade counts as fixed demand (cost then leaves out their wear).
    voll: weight of unserved energy in the planner's decisions. ``cost`` always uses the true one."""
    apart = apart or {}
    net = sum(net_load(mkt, p, i) for i in range(p.n))
    fixed = net[:, mkt.ws].T + sum(a["trade"] - net_load(mkt, p, i)[:, mkt.ws].T for i, a in apart.items())
    extra = sum(a["use"] for a in apart.values()) if apart else np.zeros((T, mkt.pw.size, mkt.pz.size))
    out = np.isin(np.arange(p.n), list(apart))
    p = replace(p, cap=np.where(out, 0.0, p.cap), ev=np.where(out, 0, p.ev))
    if not (p.cap.sum() or p.ev.sum()):
        return None
    S, plan = cheapest(mkt, p, fixed, with_plan=True, voll=voll)
    cap, rate = max(float(p.cap.sum()), 1e-3), float(np.minimum(p.cap / 2, 5.0).sum() / 2)
    d, unit = cap / 40, float(p.ev.sum()) / NEED
    gap = (net + mkt.base - plan)[:, :, None] + SHOCK * mkt.peak + extra
    move, car = _solve(gap, cap, int(rate / ETA / d), int(rate * ETA / d), unit, mkt.Pz, mkt.pw,
                       RESERVE, voll, 0.1 * mkt.peak)
    # the tables count units of the car, average() and play() count kWh: rescale the energy unit
    k = unit if unit > 0 else 1.0
    g1, _, _, pr, _, _ = average(move, car, net / k, cap / k, NEED if unit > 0 else 0, mkt.Pz, mkt.pz,
                                 mkt.pw)
    trade, wear = play(move, car, net / k, cap / k, NEED if unit > 0 else 0, mkt.ws, mkt.zs)
    trade = trade * k + fixed - net[:, mkt.ws].T
    s = supply(mkt, trade)

    def control(other):
        """(trade [D, T], wear per day) of the same controller on another path (without ``apart``)."""
        out, worn = play(move, car, net / k, cap / k, NEED if unit > 0 else 0, other.ws, other.zs)
        return out * k, worn.mean() * k

    return dict(use=g1 / pr * k - net[:, :, None], cost=s["cost"] + wear.mean() * k, bound=S,
                trade=trade, eue=s["eue"], plan=plan, control=control)
