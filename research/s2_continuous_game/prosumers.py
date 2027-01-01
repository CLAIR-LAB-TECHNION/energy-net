"""
Best responses in the continuous price game (README.md).

States and decisions are continuous: the weather x of the day, the posted prices, the energy in the battery and the
energy that the car still needs, how much to charge or discharge, and how fast to charge
the car. Only time has steps (half an hour).

The solver keeps the value function at a grid of points and interpolates linearly between them. The grid
belongs to the solver, not to the game: on every path, the prosumer chooses any amount of energy, by
minimizing its bill of the step plus the interpolated value of what is left. README.md reports the error.

A prosumer never sees the shortage signal u. It sees prices. ``play`` gets only what the posted prices so far say about
u (``belief``, from game.believed), and weighs the value of each possible u with its probability. Planning (``solve``)
assumes that the prices of the next step will show u. This is an approximation where a price fits several u.
``check_solver.py --prices`` measures what it costs.

The same solver serves the planner (planner.py), which belongs to the ISO and sees u. ``mode`` selects the cost of a step:
    0  tariff:   lam g+ - mu g-  + c/2 (g - ref)^2          (g = energy at the meter, kWh)
    1  reserves: lam min(g+, ref) + mu max(g - ref, 0)      (g = energy missing in the plan)
plus phi(x) for every kWh that battery and car take on a day with weather x, plus wear. phi is what one
more kWh changes in later bills through the baseline (THEORY.md, adjusted price).
"""

import numpy as np
from numba import njit

T = 48                      # steps of 30 minutes, the first one starts at 07:00
S = 21                      # solver: points for the battery level
K = 5                       # solver: intervals for the energy that the car still needs
ETA = 0.95                  # one-way efficiency
HOME = 22                   # first step at home for the car: 18:00
EV_MAX = 3.5                # kWh per step (7 kW)
GOLD = 0.6180339887498949


@njit(cache=True, inline="always")
def _stage(mode, g, lam, mu, ref, c):
    if mode == 0:
        return (lam * g if g > 0 else mu * g) + 0.5 * c * (g - ref) ** 2
    if g <= 0:
        return 0.0
    return lam * g if g <= ref else lam * ref + mu * (g - ref)


@njit(cache=True)
def _value(b, e, mode, lam, mu, net, ref, c, phi, wear, cap, s, r, left, row):
    """Cost of the step plus the value of what is left. row [S, K+1]: value after the step, for levels
    0..cap and needs 0..left."""
    v = _stage(mode, net + b + e, lam, mu, ref, c) + phi * (b + e) + wear * abs(b)
    if cap > 0:
        y = (s + (b * ETA if b > 0 else b / ETA)) / cap * (S - 1)
        i = min(max(int(y), 0), S - 2)
        f = y - i
    else:
        i, f = 0, 0.0
    if left > 0:
        q = (r - e) / left * K
        j = min(max(int(q), 0), K - 1)
        h = q - j
        return v + (1 - h) * ((1 - f) * row[i, j] + f * row[i + 1, j]) \
            + h * ((1 - f) * row[i, j + 1] + f * row[i + 1, j + 1])
    return v + (1 - f) * row[i, 0] + f * row[i + 1, 0]


@njit(cache=True)
def _best(mode, lam, mu, net, ref, c, phi, wear, cap, rate, s, r, home, left, row, emax):
    """(battery energy b, car energy e) with the lowest cost. The cost is convex, so golden section
    finds the best point of a line. With a car, the lines are b, e, and trading b against e, twice."""
    blo, bhi = max(-rate, -s * ETA), min(rate, (cap - s) / ETA)
    if cap <= 0:
        blo, bhi = 0.0, 0.0
    elo = max(r - left, 0.0) if home else 0.0
    ehi = min(emax, r) if home else 0.0
    ehi = max(ehi, elo)
    b, e = 0.0 if blo <= 0 <= bhi else blo, elo
    lines, steps = 1 if ehi <= elo else 6, 17               # fewer lines or steps cost up to 0.08 per step
    for k in range(lines):
        d = k % 3
        if d == 0:
            db, de, lo, hi = 1.0, 0.0, blo - b, bhi - b
        elif d == 1:
            db, de, lo, hi = 0.0, 1.0, elo - e, ehi - e
        else:
            db, de, lo, hi = 1.0, -1.0, max(blo - b, e - ehi), min(bhi - b, e - elo)
        if hi - lo < 1e-9:
            continue
        p, q = hi - GOLD * (hi - lo), lo + GOLD * (hi - lo)
        fp = _value(b + db * p, e + de * p, mode, lam, mu, net, ref, c, phi, wear, cap, s, r, left, row)
        fq = _value(b + db * q, e + de * q, mode, lam, mu, net, ref, c, phi, wear, cap, s, r, left, row)
        for _ in range(steps):
            if fp <= fq:
                hi, q, fq = q, p, fp
                p = hi - GOLD * (hi - lo)
                fp = _value(b + db * p, e + de * p, mode, lam, mu, net, ref, c, phi, wear, cap, s, r, left, row)
            else:
                lo, p, fp = p, q, fq
                q = lo + GOLD * (hi - lo)
                fq = _value(b + db * q, e + de * q, mode, lam, mu, net, ref, c, phi, wear, cap, s, r, left, row)
        m, fm = (p, fp) if fp <= fq else (q, fq)
        # the present point (often "do nothing", a corner of the cost) may be better
        if fm < _value(b, e, mode, lam, mu, net, ref, c, phi, wear, cap, s, r, left, row) - 1e-10:
            b, e = b + db * m, e + de * m
    return b, e


@njit(cache=True)
def _left(t, ev, emax):
    """Largest need at the start of step t from which the car can still be full at 07:00."""
    return min(ev, emax * (T - t)) if t >= HOME else 0.0


@njit(cache=True)
def solve(mode, lam, mu, net, ref, phi, c, wear, cap, rate, ev, emax, Pz, pw, end, sweeps=30, tol=1e-5):
    """Value function on the solver's grid. lam, mu, net, ref: [T, W, Z] at the points of the grid, phi [W].
    Returns (after [T, W, Z, S, K+1]: value after step t, averaged over the next shortage signal;
    act [T, W, Z, S, K+1, 2]: decisions at the points of the grid; end: values at 07:00)."""
    W, Z = pw.size, Pz.shape[0]
    n = S if cap > 0 else 2
    m = K + 1 if ev > 0 else 1
    after = np.zeros((T, W, Z, S, K + 1))
    act = np.zeros((T, W, Z, S, K + 1, 2))
    for sweep in range(sweeps):
        start = np.zeros((Z, S))
        for w in range(W):
            for t in range(T - 1, -1, -1):
                home = ev > 0 and t >= HOME
                have, left = _left(t, ev, emax), _left(t + 1, ev, emax) if t + 1 < T else 0.0
                if t == T - 1:
                    for z in range(Z):
                        for s in range(S):
                            v = 0.0
                            for y in range(Z):
                                v += Pz[z, y] * end[y, s]
                            after[t, w, z, s, :] = v
                now = np.zeros((Z, S, K + 1))
                for z in range(Z):
                    for s in range(n):
                        for r in range(m if home else 1):
                            lev, need = s * cap / (S - 1), (have * r / K if home else 0.0)
                            b, e = _best(mode, lam[t, w, z], mu[t, w, z], net[t, w, z], ref[t, w, z], c, phi[w], wear,
                                         cap, rate, lev, need, home, left, after[t, w, z], emax)
                            act[t, w, z, s, r, 0], act[t, w, z, s, r, 1] = b, e
                            now[z, s, r] = _value(b, e, mode, lam[t, w, z], mu[t, w, z], net[t, w, z],
                                                  ref[t, w, z], c, phi[w], wear, cap, lev, need, left, after[t, w, z])
                if t > 0:
                    arrive = ev > 0 and t == HOME           # the car comes home with its full need
                    for z in range(Z):
                        for s in range(n):
                            for r in range(K + 1 if (home and not arrive) else 1):
                                v = 0.0
                                for y in range(Z):
                                    v += Pz[z, y] * now[y, s, K if arrive else r]
                                after[t - 1, w, z, s, r] = v
                else:
                    start += pw[w] * now[:, :, 0]
        diff = start[:, :n] - end[:, :n]
        lo, hi = diff.min(), diff.max()
        end = start - start[0, 0]
        if hi - lo < tol:
            break
    return after, act, end


@njit(cache=True)
def average(act, net, wear, cap, ev, emax, Pz, pz, pw, days=6):
    """Long-run averages at the points of the grid, without random paths: (mean energy taken by battery and
    car [T, W, Z], extra kWh per day for each weather [W], mean of g^2 and of g+ for the trade g = net + this
    energy [T, W, Z], wear per day). A level between two points counts for both, by distance."""
    W, Z = pw.size, Pz.shape[0]
    use, prob, extra = np.zeros((T, W, Z)), np.zeros((T, W, Z)), np.zeros(W)
    square, plus, worn = np.zeros((T, W, Z)), np.zeros((T, W, Z)), 0.0
    q0 = np.zeros((Z, S))
    for z in range(Z):
        q0[z, (S - 1) // 2 if cap > 0 else 0] = pz[z]
    for day in range(days):
        q1 = np.zeros((Z, S))
        for w in range(W):
            q = np.zeros((Z, S, K + 1))
            q[:, :, 0] = q0
            for t in range(T):
                if ev > 0 and t == HOME:
                    q[:, :, K] = q[:, :, 0].copy()
                    q[:, :, 0] = 0.0
                home = ev > 0 and t >= HOME
                have, left = _left(t, ev, emax), _left(t + 1, ev, emax) if t + 1 < T else 0.0
                n = np.zeros((Z, S, K + 1))
                for z in range(Z):
                    for s in range(S):
                        for r in range(K + 1):
                            p = q[z, s, r]
                            if p < 1e-14:
                                continue
                            b, e = act[t, w, z, s, r, 0], act[t, w, z, s, r, 1]
                            if day == days - 1:
                                use[t, w, z] += p * (b + e)
                                prob[t, w, z] += p
                                extra[w] += p * (b + e)
                                g = net[t, w, z] + b + e
                                square[t, w, z] += p * g * g
                                plus[t, w, z] += p * max(g, 0.0)
                                worn += pw[w] * p * wear * abs(b)
                            i, f = 0, 0.0
                            if cap > 0:
                                y = min(max(s + (b * ETA if b > 0 else b / ETA) / cap * (S - 1), 0.0), S - 1.0)
                                i = min(int(y), S - 2)
                                f = y - i
                            j, h = 0, 0.0
                            if home and left > 0:
                                y = min(max((have * r / K - e) / left * K, 0.0), float(K))
                                j = min(int(y), K - 1)
                                h = y - j
                            for v in range(Z):
                                a = p * Pz[z, v]
                                n[v, i, j] += a * (1 - f) * (1 - h)
                                if f > 0:
                                    n[v, i + 1, j] += a * f * (1 - h)
                                if h > 0:
                                    n[v, i, j + 1] += a * (1 - f) * h
                                    if f > 0:
                                        n[v, i + 1, j + 1] += a * f * h
                q = n
            for z in range(Z):
                for s in range(S):
                    q1[z, s] += pw[w] * (q[z, s, 0] + q[z, s, 1:].sum())
        q0 = q1
    prob = np.maximum(prob, 1e-12)
    return use / prob, extra, square / prob, plus / prob, worn


@njit(cache=True)
def play(mode, lam, mu, net, ref, phi, c, wear, cap, rate, ev, emax, after, wi, wf, belief):
    """The game itself on one path of days. lam, mu, net, ref: [D, T] on the path, phi [D]. The position of the
    weather between the grid points wi, wi+1 is wf [D]. belief [D, T, Z]: probability of each grid point of the
    shortage signal, given everything that the decision maker has seen.
    Returns energy taken by battery and car [D, T] and wear [D]."""
    D, Z = wi.size, belief.shape[2]
    out, worn = np.empty((D, T)), np.zeros(D)
    s = 0.5 * cap
    row = np.empty((S, K + 1))
    for d in range(D):
        r = 0.0
        for t in range(T):
            if ev > 0 and t == HOME:
                r = ev
            home = ev > 0 and t >= HOME
            left = _left(t + 1, ev, emax) if t + 1 < T else 0.0
            w, a = wi[d], wf[d]
            row[:] = 0.0
            for z in range(Z):
                h = belief[d, t, z]
                if h > 0:
                    for i in range(S):
                        for j in range(K + 1 if left > 0 else 1):
                            row[i, j] += h * ((1 - a) * after[t, w, z, i, j] + a * after[t, w + 1, z, i, j])
            b, e = _best(mode, lam[d, t], mu[d, t], net[d, t], ref[d, t], c, phi[d], wear, cap, rate, s, r, home,
                         left, row, emax)
            out[d, t] = b + e
            worn[d] += wear * abs(b)
            s = min(max(s + (b * ETA if b > 0 else b / ETA), 0.0), cap)
            r = max(r - e, 0.0)
    return out, worn
