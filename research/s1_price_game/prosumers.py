"""
Exact best responses of single prosumers in the price game (README.md).

A prosumer has inflexible consumption, maybe solar panels, a battery and an electric car. It sees
the public state (step t, weather w of the day, grid state z) and its own energy levels, knows the
distribution of the future, and minimizes its average cost per day. The game is finite, so dynamic
programming gives the exact best response of the game on the grid of battery levels.

Order within a step: the grid state z is seen, the prosumer acts, then z moves with P[z, z'].
A day starts at 07:00, when cars leave and the weather of the day becomes known.

Per step, the program tariff charges (kWh per step, NIS)
    old(nhat) + new(g) - new(nhat) + c/2 (g - nhat)^2 - m/T,   new(x) = lam x+ - mu x-,
and the prosumer also counts phi for each extra kWh, because its average consumption sets the later
baselines (THEORY.md, adjusted price).
"""

import numpy as np
from numba import njit

T = 48                      # steps of 30 minutes, the first one starts at 07:00
LEVELS = 41                 # battery levels
ETA, WEAR = 0.95, 0.01      # one-way efficiency, NIS per kWh charged or discharged
HOME = 22                   # first step at home for the car: 18:00
EV_MAX = 3                  # kWh per step (6 kW), the car charges whole kWh
BIG = 1e9


def moves(cap, rate):
    """(largest step down, largest step up) in levels, for a battery of ``cap`` kWh and a limit of
    ``rate`` kWh per step at the meter side."""
    if cap <= 0:
        return 0, 0
    d = cap / (LEVELS - 1)
    return int(rate / ETA / d + 1e-9), int(rate * ETA / d + 1e-9)


@njit(cache=True)
def _new(g, lam, mu):
    return lam * g if g > 0 else mu * g


@njit(cache=True)
def _meter(ds, d):
    """Energy at the meter (kWh) that changes the battery by ds levels of d kWh."""
    return ds * d / ETA if ds > 0 else ds * d * ETA


@njit(cache=True)
def solve(lam, mu, net, nhat, phi, c, cap, down, up, ev, Pz, pw, end, sweeps=40, tol=1e-6):
    """Best policy for prices lam, mu [T, W, Z]. ev: kWh the car needs per day (whole number).
    end [Z, S]: first guess of the values at 07:00 (any numbers, a good guess saves time).
    Returns (battery move, car kWh) [T, W, Z, S, E+1], the average cost per day of the part that
    depends on the actions (with phi, without the constants of the bill), and the values."""
    W, Z = pw.size, Pz.shape[0]
    S = LEVELS if cap > 0 else 1
    d = cap / (LEVELS - 1) if cap > 0 else 0.0
    move = np.zeros((T, W, Z, S, ev + 1), np.int8)
    car = np.zeros((T, W, Z, S, ev + 1), np.int8)
    gain = 0.0
    cost = np.empty((down + up + 1, EV_MAX + 1))
    for sweep in range(sweeps):
        start = np.zeros((Z, S))
        for w in range(W):
            nxt = np.full((Z, S, ev + 1), BIG)              # already averaged over the next z
            for z in range(Z):
                for s in range(S):
                    v = 0.0
                    for y in range(Z):
                        v += Pz[z, y] * end[y, s]
                    nxt[z, s, 0] = v                        # the car must be full at 07:00
            for t in range(T - 1, -1, -1):
                now = np.full((Z, S, ev + 1), BIG)
                home = ev > 0 and t >= HOME
                emax = EV_MAX if home else 0
                for z in range(Z):
                    for a in range(-down, up + 1):
                        b = _meter(a, d)
                        for e in range(emax + 1):
                            g = net[t, w] + b + e
                            cost[a + down, e] = _new(g, lam[t, w, z], mu[t, w, z]) \
                                + 0.5 * c * (g - nhat[t, w]) ** 2 + phi * (b + e) + WEAR * abs(b)
                    for s in range(S):
                        for r in range(ev + 1 if home else 1):
                            best, ba, be = BIG, 0, 0
                            for e in range(min(emax, r) + 1):
                                for a in range(-min(down, s), min(up, S - 1 - s) + 1):
                                    v = cost[a + down, e] + nxt[z, s + a, r - e]
                                    if v < best - 1e-12:
                                        best, ba, be = v, a, e
                            now[z, s, r] = best
                            move[t, w, z, s, r], car[t, w, z, s, r] = ba, be
                if t > 0:
                    nxt = np.full((Z, S, ev + 1), BIG)
                    arrive = ev > 0 and t == HOME           # before t = HOME the car is away
                    for z in range(Z):
                        for s in range(S):
                            for r in range(ev + 1 if (home and not arrive) else 1):
                                v = 0.0
                                for y in range(Z):
                                    v += Pz[z, y] * now[y, s, ev if arrive else r]
                                nxt[z, s, r] = v
            for z in range(Z):
                for s in range(S):
                    start[z, s] += pw[w] * now[z, s, 0]
        diff = start - end
        lo, hi = diff.min(), diff.max()
        gain = 0.5 * (lo + hi)
        end = start - start[0, 0]
        if hi - lo < tol:
            break
    return move, car, gain, end


@njit(cache=True)
def average(move, car, net, cap, ev, Pz, pz, pw, days=6):
    """Long-run average of a policy, exactly: (E[g | t, w, z], E[g^2 | t, w, z], E[g+ | ...],
    P[t, w, z], E[wear per day], E[extra kWh per day | w]). The battery starts half full and the
    first days are only used to reach the long run."""
    W, Z = pw.size, Pz.shape[0]
    S = move.shape[3]
    d = cap / (LEVELS - 1) if cap > 0 else 0.0
    q0 = np.zeros((Z, S))
    for z in range(Z):
        q0[z, S // 2] = pz[z]
    g1, g2 = np.zeros((T, W, Z)), np.zeros((T, W, Z))
    gp, pr = np.zeros((T, W, Z)), np.zeros((T, W, Z))
    wear, extra = 0.0, np.zeros(W)
    for day in range(days):
        last = day == days - 1
        q1 = np.zeros((Z, S))
        for w in range(W):
            q = np.zeros((Z, S, ev + 1))
            q[:, :, 0] = q0
            for t in range(T):
                if ev > 0 and t == HOME:
                    q[:, :, ev] = q[:, :, 0].copy()
                    q[:, :, 0] = 0.0
                n = np.zeros((Z, S, ev + 1))
                for z in range(Z):
                    for s in range(S):
                        for r in range(ev + 1):
                            p = q[z, s, r]
                            if p == 0.0:
                                continue
                            a, e = move[t, w, z, s, r], car[t, w, z, s, r]
                            if last:
                                b = _meter(a, d)
                                g = net[t, w] + b + e
                                pr[t, w, z] += p
                                g1[t, w, z] += p * g
                                g2[t, w, z] += p * g * g
                                gp[t, w, z] += p * max(g, 0.0)
                                wear += pw[w] * p * WEAR * abs(b)
                                extra[w] += p * (b + e)
                            for y in range(Z):
                                n[y, s + a, r - e] += p * Pz[z, y]
                q = n
            for z in range(Z):
                for s in range(S):
                    q1[z, s] += pw[w] * q[z, s, 0]
        q0 = q1
    return g1, g2, gp, pr, wear, extra


@njit(cache=True)
def play(move, car, net, cap, ev, ws, zs):
    """Net trade [days, T] and wear [days] on one path of public states ws [days], zs [days, T]."""
    D = ws.size
    S = move.shape[3]
    d = cap / (LEVELS - 1) if cap > 0 else 0.0
    out, wear = np.empty((D, T)), np.zeros(D)
    s = S // 2
    for k in range(D):
        r, w = 0, ws[k]
        for t in range(T):
            if ev > 0 and t == HOME:
                r = ev
            a, e = move[t, w, zs[k, t], s, r], car[t, w, zs[k, t], s, r]
            b = _meter(a, d)
            out[k, t] = net[t, w] + b + e
            wear[k] += WEAR * abs(b)
            s, r = s + a, r - e
    return out, wear
