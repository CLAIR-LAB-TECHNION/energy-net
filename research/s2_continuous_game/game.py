"""
The continuous price game, for thousands of prosumers (README.md).

Everybody sees the half hour t and the weather x of the day (share of clear-sky production, any value from 0.05 to 1).
Only the ISO sees the shortage signal u (any number, changes smoothly). ``Market.shock`` turns u into the energy that is
needed beyond the usual. Future weather and future u are known only by their distribution. Prosumers see the posted
prices, and learn about u only through them (``believed``).

The ISO's prices are continuous functions of (x, u) for every t. They are given by their values at the
points X and U and are linear in between. The generation plan is a continuous function of x.

The ISO knows the weather and the meters. It does not know batteries, cars, or what panels really produce.
It fits the daily sums of the meter by (consumption - size * clear-sky production * x) and takes the fit as
the usual trade (``Memory.fit``). ``Market.panels`` says what it knows about panels:
    "owners"   who has panels, but not their size (the fit finds it)
    "nothing"  not even who has panels, so everybody gets the fit
    "size"     the size of all panels (for comparison: then a battery cannot imitate them)

Energy in kWh per step, money in a currency unit (cu) without a real counterpart.
"""

from dataclasses import dataclass, replace

import math

import numba
import numpy as np
from numba import njit, prange
from scipy.signal import lfilter

from energy_net.market.population import household_load_shape, solar_shape
from research.s2_continuous_game.prosumers import EV_MAX, K, S, T, average, play, solve

P0, M0 = 0.64, 0.48                     # base tariff: what the ISO charges and what it pays, per kWh
C0 = 0.2                                # curvature of the penalty in the base tariff
GAP_MIN, GAP_MAX = 0.02, P0 - M0        # the ISO always pays less than it charges. Limit: THEORY.md, Theorem 4
SHIFT = 14                              # the day starts at 07:00
SOL = np.roll(solar_shape(T), -SHIFT)   # kWh per kW of panels and step under a clear sky
VOLL, RESERVE = 40 * P0, 1.8            # cost of a kWh that is not served (40 home prices), and of a reserve kWh
WEAR = 0.06                             # battery wear per kWh charged and per kWh discharged
SPARE = 0.10                            # reserves, as a share of the size of the power plants
COSTS = np.array([0.12, 0.25, 0.32, 0.90])
SHARES = np.array([0.45, 0.22, 0.20, 0.13])
KEEP = 0.95                             # correlation of the shortage signal from step to step
SKEW = 0.25                             # large shortages are more likely than large surpluses
NOISE = 0.15                            # real production varies by about 15% in each half hour
UNSERVED = 2e-5                         # largest share of energy that may stay unserved (0.002%)
X = np.array([0.05, 0.45, 0.70, 0.85, 1.0])
U = np.array([-2.0, -0.5, 1.0, 2.0, 3.0, 4.0])
SQ2 = math.sqrt(2)


def locate(v, points):
    """Position of v between the points: (index of the left point, distance from 0 to 1)."""
    v = np.clip(v, points[0], points[-1])
    i = np.clip(np.searchsorted(points, v, side="right") - 1, 0, points.size - 2)
    return i, (v - points[i]) / (points[i + 1] - points[i])


def hats(v, points):
    """[len(v), len(points)] weights of linear interpolation."""
    i, f = locate(np.asarray(v, float).ravel(), points)
    out = np.zeros((i.size, points.size))
    out[np.arange(i.size), i] = 1 - f
    out[np.arange(i.size), i + 1] += f
    return out


def on_path(f, wi, wf, zi, zf):
    """[D, T] values of a function given at the points (t, X, U)."""
    t, w, a = np.arange(T)[None], wi[:, None], wf[:, None]
    return (1 - a) * ((1 - zf) * f[t, w, zi] + zf * f[t, w, zi + 1]) \
        + a * ((1 - zf) * f[t, w + 1, zi] + zf * f[t, w + 1, zi + 1])


@dataclass(frozen=True)
class People:
    """N prosumers. shape: hours of the first estimate (sums to 1), their own or the average."""

    load: np.ndarray                    # [N, T] inflexible consumption
    shape: np.ndarray                   # [N, T]
    kw: np.ndarray                      # [N] solar panels
    cap: np.ndarray                     # [N] battery, kWh
    ev: np.ndarray                      # [N] kWh per day for the car

    @property
    def n(self):
        return self.cap.size


def draw(rng, n, new_share=0.5):
    """Prosumers as in energy_net.market.population: 60% with panels, 80% with a battery. Battery sizes
    are products on the market, 5, 10 or 13.5 kWh."""
    scale = 12.0 / T * rng.lognormal(0.0, 0.35, n)
    shape = np.stack([np.roll(household_load_shape(T, rng.normal(7.5, 0.7), rng.normal(19.0, 1.0),
                                                   rng.uniform(0.3, 0.9)), -SHIFT) for _ in range(n)])
    load = scale[:, None] * shape
    mean = np.roll(household_load_shape(T), -SHIFT)
    fresh = rng.permutation(n) < round(new_share * n)
    known = np.where(fresh[:, None], mean / mean.sum(), load / load.sum(1, keepdims=True))
    kw = np.where(rng.random(n) < 0.6, rng.uniform(3.0, 8.0, n), 0.0)
    cap = np.where(rng.random(n) < 0.8, rng.choice([5.0, 10.0, 13.5], n), 0.0)
    return People(load, known, kw, cap, np.zeros(n))


@dataclass(frozen=True)
class Market:
    """The grid, and one random path of weather and shortages. The grid does not change when prosumers do."""

    others: np.ndarray                  # [T] demand of all others
    utility: np.ndarray                 # [T] production of large solar plants under a clear sky
    peak: float                         # highest usual demand at the start, the unit of the shortages
    n: int
    spread: float                       # size of the shortages, as a share of the peak (calibrated)
    xs: np.ndarray                      # [D] weather
    us: np.ndarray                      # [D, T] shortage signal
    seed: int = 0
    panels: str = "owners"
    fleet: float = 0.0                  # size of the power plants, grows with demand (``grow``)
    wear: float = WEAR

    def path(self, seed, days):
        rng = np.random.default_rng([seed, 11])
        xs = np.clip(rng.beta(5.0, 1.5, days), X[0], 1.0)
        e = rng.standard_normal(days * T)
        e[1:] *= np.sqrt(1 - KEEP ** 2)
        return replace(self, xs=xs, us=lfilter([1.0], [1.0, -KEEP], e).reshape(days, T), seed=seed)

    def shock(self, u):
        """Energy needed beyond the usual (kWh per step), from failures and other customers."""
        return self.peak * np.clip(self.spread * (np.exp(SKEW * np.asarray(u, float)) - 1) / SKEW, -0.5, 0.6)

    @property
    def sizes(self):
        return 1.1 * self.fleet * SHARES

    @property
    def need(self):
        """[D, T] energy needed without the prosumers."""
        return self.others - self.utility * self.xs[:, None] + self.shock(self.us)


def _chances():
    """Weights of the solver's points: weather (Beta(5, 1.5)), shortage signal (normal), and its change."""
    x = np.clip(np.random.default_rng(0).beta(5.0, 1.5, 400_000), X[0], 1.0)
    q = np.linspace(-6, 6, 4001)
    w = np.exp(-q ** 2 / 2)
    w /= w.sum()
    Pz = np.stack([w @ hats(KEEP * u + np.sqrt(1 - KEEP ** 2) * q, U) for u in U])
    xq = np.quantile(x, (np.arange(24) + 0.5) / 24)
    h = hats(x, X)
    return h.mean(0), Pz, w @ hats(q, U), xq, h.T @ x / x.size, np.array([x.mean(), (x ** 2).mean()])


PW, PZ, PU, XQ, PWX, EX = _chances()                        # PWX: mean of (weight of the point) * x
UQ = np.linspace(-4, 6, 251)                                # fine points for expected values over u
WQ = np.exp(-UQ ** 2 / 2) / np.exp(-UQ ** 2 / 2).sum()
HX, HU = hats(XQ, X), hats(UQ, U)


@njit(cache=True)
def believed(lam, wi, wf, posted):
    """[D, T, Z] What a prosumer that knows the price function lam [T, W, Z] can conclude about the shortage signal from
    the prices posted [D, T] up to now: probabilities of the points U. The signal moves as in ``Market.path``.

    For a given time and weather, the price is a chain of straight pieces in u. Each piece that reaches the posted price
    gives one possible value of u. Its weight is the density of u there, given the possible values of the step before,
    divided by the slope of the piece (a flat piece keeps its whole probability, and then only flat pieces count).
    Below U[0] and above U[-1] the price is constant, so these ranges count as flat pieces."""
    D, T_, Z = wi.size, lam.shape[0], U.size
    out, sd = np.zeros((D, T_, Z)), np.sqrt(1 - KEEP ** 2)
    old, weight, many = np.zeros(Z + 1), np.zeros(Z + 1), 0                 # possible values of the step before
    new, chance, flat, p = np.zeros(Z + 1), np.zeros(Z + 1), np.zeros(Z + 1, np.bool_), np.zeros(Z)
    for d in range(D):
        for t in range(T_):
            now = posted[d, t]
            for z in range(Z):
                p[z] = (1 - wf[d]) * lam[t, wi[d], z] + wf[d] * lam[t, wi[d] + 1, z]
            n, any_flat = 0, False
            for j in range(-1, Z):                          # piece between U[j] and U[j + 1]
                left, right = p[max(j, 0)], p[min(j + 1, Z - 1)]
                if now < min(left, right) - 1e-11 or now > max(left, right) + 1e-11:
                    continue
                level = abs(right - left) < 1e-9
                if level:
                    lo, hi = (U[j] if j >= 0 else -9.0), (U[j + 1] if j < Z - 1 else 9.0)
                    at = U[0] if j < 0 else (U[Z - 1] if j == Z - 1 else 0.5 * (lo + hi))
                else:
                    at = U[j] + (U[j + 1] - U[j]) * min(max((now - left) / (right - left), 0.0), 1.0)
                mass = 0.0
                for k in range(max(many, 1)):
                    m, s, w = (KEEP * old[k], sd, weight[k]) if many else (0.0, 1.0, 1.0)
                    if level:
                        mass += w * 0.5 * (math.erf((hi - m) / s / SQ2) - math.erf((lo - m) / s / SQ2))
                    else:
                        mass += w * np.exp(-0.5 * ((at - m) / s) ** 2) / s / abs(right - left) * (U[j + 1] - U[j])
                new[n], chance[n], flat[n] = at, mass + 1e-200, level
                any_flat |= level
                n += 1
            total = 0.0
            for k in range(n):
                if any_flat and not flat[k]:
                    chance[k] = 0.0
                total += chance[k]
            many = 0
            for k in range(n):
                if chance[k] > 1e-6 * total:
                    old[many], weight[many] = new[k], chance[k] / total
                    i = min(max(np.searchsorted(U, new[k], side="right") - 1, 0), Z - 2)
                    f = (new[k] - U[i]) / (U[i + 1] - U[i])
                    out[d, t, i] += weight[many] * (1 - f)
                    out[d, t, i + 1] += weight[many] * f
                    many += 1
    return out


# ------------------------------------------------------------------ supply

@njit(cache=True)
def _plans(need, weight, sizes, costs, reserve, voll, cap_r):
    """[T, W] cheapest plans for needs [T, W, Q] with probabilities weight [Q], where need rises with q.
    The cost is convex in the plan D. Its slope is the cost of the next generator minus
    reserve * P[need > D] minus (voll - reserve) * P[need > D + cap_r]."""
    n, W, Q = need.shape
    out = np.empty((n, W))
    edge = np.zeros(sizes.size + 1)
    edge[1:] = np.cumsum(sizes)
    for t in range(n):
        for w in range(W):
            order = np.argsort(need[t, w])
            v, p = need[t, w][order], weight[order]
            tail = np.zeros(Q + 1)                          # tail[i] = P[need >= v[i]]
            for q in range(Q - 1, -1, -1):
                tail[q] = tail[q + 1] + p[q]
            lo, hi = 0.0, edge[-1]
            for _ in range(50):
                D = 0.5 * (lo + hi)
                c = costs[min(np.searchsorted(edge, D, side="right") - 1, sizes.size - 1)]
                above = tail[np.searchsorted(v, D, side="right")]
                lost = tail[np.searchsorted(v, D + cap_r, side="right")]
                if c >= reserve * above + (voll - reserve) * lost:
                    hi = D
                else:
                    lo = D
            out[t, w] = hi
    return out


def fuel(plan, sizes):
    """Cost of a plan (any shape): the cheapest generators run first."""
    edge = np.concatenate([[0.0], np.cumsum(sizes)[:-1]])
    return sum(c * np.clip(plan - e, 0, s) for c, e, s in zip(COSTS, edge, sizes))


def _money(need, made, mkt):
    """(cost, unserved energy) for given needs and planned generation."""
    gap = np.maximum(need - made, 0.0)
    lost = np.maximum(gap - SPARE * mkt.fleet, 0.0)
    return fuel(made, mkt.sizes) + RESERVE * (gap - lost) + VOLL * lost, lost


def expected_supply(mkt, trade, guard=VOLL):
    """Supply without random paths. trade [T, X, U]: mean total trade of the prosumers for each
    time, weather and shortage. The ISO chooses the cheapest plan for each weather point, where guard is the weight of unserved
    energy (its caution). Returns expected cost (always with the true VOLL) and unserved energy per day,
    and the plan [T, X]. What is missing: batteries run empty in long shortages, so prosumers trade
    differently in the same situation. This hides unserved energy. Only ``measured_supply`` shows it."""
    full = np.einsum("twz,qz->twq", trade, HU) + mkt.shock(UQ)
    plan = _plans(full + (mkt.others[:, None] - mkt.utility[:, None] * X)[:, :, None], WQ, mkt.sizes, COSTS,
                  RESERVE, guard, SPARE * mkt.fleet)
    need = np.einsum("kw,twq->tkq", HX, full) + (mkt.others[:, None] - mkt.utility[:, None] * XQ)[:, :, None]
    cost, lost = _money(need, (plan @ HX.T)[:, :, None], mkt)
    return dict(cost=float((cost @ WQ).mean(1).sum()), eue=float((lost @ WQ).mean(1).sum()), plan=plan)


def measured_supply(mkt, trade, plan):
    """Cost and unserved energy per day on the path of mkt, for the total trade [D, T] and a plan [T, X]."""
    need = trade + mkt.need
    cost, lost = _money(need, hats(mkt.xs, X) @ plan.T, mkt)
    return dict(cost=float(cost.sum(1).mean()), eue=float(lost.sum(1).mean()), plan=plan,
                hours=float((lost > 1e-9).mean() * 8760))


# ------------------------------------------------------------------ all prosumers at once

@dataclass(frozen=True)
class Policy:
    """What the ISO decides: prices at the points (t, X, U), curvature c > 0 of the penalty, flat discount m
    (per day, a fee if negative), weight of unserved energy in the generation plan. The base tariff is
    always open, unless ``forced``."""

    lam: np.ndarray                     # [T, X, U] what the ISO charges
    mu: np.ndarray                      # [T, X, U] what the ISO pays, always less
    c: float = C0
    m: float = 0.0
    forced: bool = False
    guard: float = VOLL


    def __post_init__(self):
        assert self.c > 0, "every tariff carries the quadratic penalty"


# Fixed prices and the quadratic penalty. The choice that is always open to every prosumer.
BASE = Policy(np.full((T, X.size, U.size), P0), np.full((T, X.size, U.size), M0), C0, forced=True)


@dataclass
class Memory:
    """What is known about each prosumer from earlier rounds of the search for best responses.
    fit [N, 2]: kWh per day and kW of panels that its battery and car add to the ISO's fit.
    phi [N, 2]: value of one more kWh on a day with weather x is phi[0] + phi[1] x.
    end [N, U, S]: values at 07:00."""

    fit: np.ndarray
    phi: np.ndarray
    end: np.ndarray

    def copy(self):
        return Memory(self.fit.copy(), self.phi.copy(), self.end.copy())


def memory(p):
    fit = np.zeros((p.n, 2))
    fit[:, 0] = p.ev
    return Memory(fit, np.zeros((p.n, 2)), np.zeros((p.n, U.size, S)))


def _moments(mean, square):
    """2x2 matrix that turns (mean of e, mean of -G x e) into the least-squares fit of the daily sums e by
    a - b G x, where G is the daily clear-sky production per kW. mean, square: of the weather x and x^2."""
    G = SOL.sum()
    return np.linalg.inv(np.array([[1.0, -G * mean], [-G * mean, G ** 2 * square]]))


@njit(parallel=True, cache=True)
def _crowd(who, wear, lam, mu, c, load, shape, kw, cap, ev, frozen, sun_fit, fit, phi, end, rounds, damp, tol,
           pts, sol, Pz, pw, pwx, pz, M, wi, wf, belief, xs, lamp, mup, Mp, noise, bucket, nb, threads, seed):
    """Best responses of the prosumers ``who``. Changes fit, phi and end in place. Returns the energy that
    batteries and cars take at the points (one row per prosumer), and on the path: bill, energy sold
    and wear per day, the fit on this path, and the total trade per bucket.

    The best plan depends on the baseline that it causes. The search tries a baseline and a value of one more
    kWh, sees what the best plan for them implies, and moves both a part of the way, in smaller and smaller
    steps. It keeps the plan with the lowest cost, where the baseline is always the one that the plan causes.
    Each round starts from the values of the round before, so 6 repetitions of the dynamic program per round and
    15 for the last plan are enough. (With fixed prices a battery is hardly used, and the value of its last bit
    of energy would take hundreds of repetitions to settle. With 3 and 10, homes with a car were off by 0.04 per
    day.)"""
    N, W, Z, D, G = who.size, pw.size, pz.size, wi.size, sol.sum()
    use = np.zeros((N, T, W, Z))
    bill, sold, worn, seen = np.zeros(N), np.zeros(N), np.zeros(N), np.zeros((N, 2))
    trade = np.zeros((threads, nb, D, T))
    for k in prange(N):
        i = who[k]
        net, ref, slope = np.empty((T, W, Z)), np.zeros((T, W, Z)), np.zeros(W)
        rate, total = min(cap[i] / 2, 5.0) / 2, load[i].sum()
        for t in range(T):
            for w in range(W):
                net[t, w, :] = load[i, t] - kw[i] * sol[t] * pts[w]
        able = cap[i] > 0 or ev[i] > 0
        after = np.zeros((T, W, Z, S, K + 1))
        best, top = 1e18, np.zeros(4)
        free = not frozen[i]
        tries = rounds if (able and free) else 1
        again = free and able and rounds > 1                # one more pass: solve again for the best plan found
        for r in range(tries + again):
            if r == tries:
                fit[i, 0], fit[i, 1], phi[i, 0], phi[i, 1] = top[0], top[1], top[2], top[3]
            for t in range(T):
                for w in range(W):
                    ref[t, w, :] = (total + fit[i, 0]) * shape[i, t] - (kw[i] + fit[i, 1]) * sol[t] * pts[w]
            for w in range(W):
                slope[w] = phi[i, 0] + phi[i, 1] * pts[w]
            more, square, plus, wear1 = np.zeros(W), net * net, np.maximum(net, 0.0), 0.0
            if able:
                last = r == tries or tries == 1
                after, act, e = solve(0, lam, mu, net, ref, slope, c, wear, cap[i], rate, ev[i], EV_MAX, Pz, pw,
                                      end[i], 15 if last else 6, tol if last else 10 * tol)
                end[i] = e
                use[k], more, square, plus, wear1 = average(act, net, wear, cap[i], ev[i], EV_MAX, Pz, pz, pw)
            if not free or r == tries:
                break
            a, b = 0.0, 0.0
            for w in range(W):
                a += pw[w] * more[w]
                b -= G * pwx[w] * more[w]
            if sun_fit[i]:
                fa, fb = M[0, 0] * a + M[0, 1] * b, M[1, 0] * a + M[1, 1] * b
            else:
                fa, fb = a, 0.0
            va, vb, cost = 0.0, 0.0, wear1
            for t in range(T):
                for w in range(W):
                    y, own = 0.0, (total + fa) * shape[i, t] - (kw[i] + fb) * sol[t] * pts[w]
                    for z in range(Z):
                        g1 = net[t, w, z] + use[k, t, w, z]
                        side = P0 - lam[t, w, z] if own > 0 else M0 - mu[t, w, z]
                        y += pz[z] * (side - c * (g1 - own))
                        cost += pw[w] * pz[z] * (side * own + lam[t, w, z] * plus[t, w, z]
                                                 + mu[t, w, z] * (g1 - plus[t, w, z])
                                                 + 0.5 * c * (square[t, w, z] - 2 * own * g1 + own * own))
                    va += pw[w] * shape[i, t] * y
                    vb -= pwx[w] * sol[t] * y
            if cost < best:
                best = cost
                top[0], top[1], top[2], top[3] = fit[i, 0], fit[i, 1], phi[i, 0], phi[i, 1]
            if sun_fit[i]:
                pa, pb = va * M[0, 0] + vb * M[1, 0], -G * (va * M[0, 1] + vb * M[1, 1])
            else:
                pa, pb = va, 0.0
            d = damp if rounds == 1 else min(damp, 2.0 / (r + 2))
            fit[i, 0] += d * (fa - fit[i, 0])
            fit[i, 1] += d * (fb - fit[i, 1])
            phi[i, 0] += d * (pa - phi[i, 0])
            phi[i, 1] += d * (pb - phi[i, 1])
        if D == 0:
            continue
        np.random.seed(seed + i)                            # real production: noise only this prosumer sees
        netp, refp, late = np.empty((D, T)), np.zeros((D, T)), np.zeros(D)
        for d in range(D):
            late[d] = phi[i, 0] + phi[i, 1] * xs[d]
            for t in range(T):
                made = kw[i] * sol[t] * xs[d]
                if made > 0 and noise > 0:
                    made *= max(1.0 + noise * np.random.standard_normal(), 0.0)
                netp[d, t] = load[i, t] - made
                refp[d, t] = (total + fit[i, 0]) * shape[i, t] - (kw[i] + fit[i, 1]) * sol[t] * xs[d]
        g, w = netp, np.zeros(D)
        if able:
            more2, w = play(0, lamp, mup, netp, refp, late, c, wear, cap[i], rate, ev[i],
                            EV_MAX, after, wi, wf, belief)
            g = netp + more2
        if not frozen[i]:                                   # the bill uses the fit of this very path
            a, b = 0.0, 0.0
            for d in range(D):
                y = g[d].sum() - total + kw[i] * G * xs[d]
                a += y / D
                b -= y * G * xs[d] / D
            if sun_fit[i]:
                seen[k, 0], seen[k, 1] = Mp[0, 0] * a + Mp[0, 1] * b, Mp[1, 0] * a + Mp[1, 1] * b
            else:
                seen[k, 0] = a
            for d in range(D):
                for t in range(T):
                    refp[d, t] = (total + seen[k, 0]) * shape[i, t] - (kw[i] + seen[k, 1]) * sol[t] * xs[d]
        b, o = 0.0, 0.0
        for d in range(D):
            for t in range(T):
                a, n = g[d, t], refp[d, t]
                b += (P0 - lamp[d, t]) * n if n > 0 else (M0 - mup[d, t]) * n
                b += (lamp[d, t] * a if a > 0 else mup[d, t] * a) + 0.5 * c * (a - n) ** 2
                o += max(-a, 0.0)
        bill[k], sold[k], worn[k] = b / D, o / D, w.sum() / D
        trade[numba.get_thread_id(), bucket[k]] += g
    return use, bill, sold, worn, seen, trade.sum(0)


def crowd(mkt, p, pol=BASE, mem=None, rounds=12, damp=0.4, who=None, frozen=None, bucket=None, nb=1,
          path=True, tol=1e-4, noise=NOISE, told=False):
    """Best responses of many prosumers to one tariff, without its discount m. They see the posted prices, not the
    shortage signal. told: for comparison, prosumers that see the signal too.
    dict: use [len(who), T, X, U], and with ``path`` bill, sold, wear, cost, seen [len(who)] per day and
    trade [nb, D, T], added up over the prosumers of each bucket."""
    who = np.arange(p.n) if who is None else np.asarray(who, np.int64)
    mem = memory(p) if mem is None else mem
    lam, mu = np.ascontiguousarray(pol.lam), np.ascontiguousarray(pol.mu)
    xs, us = (mkt.xs, mkt.us) if path else (np.zeros(0), np.zeros((0, T)))
    wi, wf = locate(xs, X)
    zi, zf = locate(us, U)
    posted = on_path(lam, wi, wf, zi, zf)
    belief = hats(us, U).reshape(*us.shape, U.size) if told else believed(lam, wi, wf, posted)
    use, bill, sold, wear, seen, trade = _crowd(
        who, mkt.wear, lam, mu, pol.c, p.load, p.shape, p.kw, p.cap, p.ev.astype(float),
        np.zeros(p.n, bool) if frozen is None else frozen,
        {"owners": p.kw > 0, "nothing": np.ones(p.n, bool), "size": np.zeros(p.n, bool)}[mkt.panels], mem.fit, mem.phi, mem.end, rounds, damp, tol,
        X, SOL, PZ, PW, PWX, PU, _moments(*EX), wi, wf, belief, xs, posted,
        on_path(mu, wi, wf, zi, zf), _moments(xs.mean(), (xs ** 2).mean()) if path else np.eye(2),
        noise, np.zeros(who.size, np.int64) if bucket is None else np.asarray(bucket, np.int64), nb,
        numba.config.NUMBA_NUM_THREADS, 1000 * mkt.seed)
    return dict(use=use, bill=bill, sold=sold, wear=wear, cost=bill + wear, seen=seen, trade=trade)


def net_mean(p, who=None):
    """[T, X] total trade without batteries and cars."""
    who = slice(None) if who is None else who
    return p.load[who].sum(0)[:, None] - p.kw[who].sum() * SOL[:, None] * X


def demand(mkt, p):
    """Energy that all customers consume per day, kWh."""
    return mkt.others.sum() + p.load.sum() + p.ev.sum()


def _until(ok, lo, hi):
    """Smallest number between lo and hi (to 0.1%) for which ``ok`` holds, if it holds for all larger ones."""
    while hi / lo > 1.001:
        mid = (lo * hi) ** 0.5
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def make(seed, n=1000, share=0.3, panels="owners", wear=WEAR):
    """A market whose shortages are scaled so that UNSERVED of all energy is not served when everybody is on
    the base tariff. Returns (market without a path, people)."""
    rng = np.random.default_rng([seed, 5])
    p = draw(rng, n)
    others = p.load.sum() * (1 - share) / share * np.roll(household_load_shape(T), -SHIFT) / T
    net = others + p.load.sum(0) - p.kw.sum() * SOL * (X @ PW)
    peak = float(net.max())
    mkt = Market(others, 0.35 * peak * SOL / SOL.max(), peak, n, 0.0, np.zeros(0), np.zeros((0, T)), 0,
                 panels, peak, wear)
    trade = net_mean(p)[:, :, None] + crowd(mkt, p, path=False)["use"].sum(0)
    few = lambda x: expected_supply(replace(mkt, spread=1 / x), trade)["eue"] <= UNSERVED * demand(mkt, p)
    return replace(mkt, spread=1 / _until(few, 1 / 0.30, 1 / 0.005)), p


def grow(mkt, p, trade):
    """The same market with power plants large enough for the demand of today: at most UNSERVED of all energy
    is not served when everybody is on the base tariff, with the mean trade [T, X, U]. Plants never shrink."""
    few = lambda f: expected_supply(replace(mkt, fleet=f), trade)["eue"] <= UNSERVED * demand(mkt, p)
    return mkt if few(mkt.fleet) else replace(mkt, fleet=_until(few, mkt.fleet, 5 * mkt.fleet))
