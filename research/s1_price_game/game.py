"""
The price game (README.md): one ISO, many prosumers, half-hour steps.

Public state: weather w of the day (known at 07:00), grid state z (how much more must be supplied
than planned, because of failures and other customers). The ISO posts a buying price lam and a
selling price mu in every step, as a function of (t, w, z). Every prosumer also has a baseline and
chooses once a month from a menu of (c, m) or keeps today's tariff.

Energy in kWh per step, money in NIS.
"""

from dataclasses import dataclass, replace

import numpy as np
from numba import njit

from energy_net.market.population import household_load_shape, solar_shape
from research.s1_price_game.prosumers import LEVELS, T, average, moves, play, solve

P0, M0 = 0.64, 0.48                     # today's buying and selling price
SHIFT = 14                              # the day starts at 07:00
SOL = np.roll(solar_shape(T), -SHIFT)   # kWh per kW of panels and step under a clear sky
VOLL, RESERVE = 10.0, 1.8               # cost of a kWh that is not served, and of a reserve kWh
SHOCK = np.array([-0.06, 0.0, 0.06, 0.14, 0.25])        # grid states, as a share of the peak
STEADY = np.array([0.20, 0.45, 0.20, 0.10, 0.05])       # how often they occur
KEEP = 0.95                             # chance that the grid state stays for one more step


def old(x):
    return np.where(x > 0, P0 * x, M0 * x)


def new(x, lam, mu):
    return np.where(x > 0, lam * x, mu * x)


@dataclass(frozen=True)
class People:
    """N prosumers. shape: hours of the first estimate (sums to 1), their own or the average."""

    load: np.ndarray                    # [N, T] inflexible consumption
    shape: np.ndarray                   # [N, T]
    kw: np.ndarray                      # [N] solar panels
    cap: np.ndarray                     # [N] battery, kWh
    ev: np.ndarray                      # [N] kWh per day for the car
    payer: np.ndarray                   # [N] who pays the bill (coalitions come later)

    @property
    def n(self):
        return self.cap.size


def draw(rng, n, new_share=0.5):
    """Prosumers as in energy_net.market.population: 60% with panels, 80% with a battery."""
    scale = 12.0 / T * rng.lognormal(0.0, 0.35, n)
    shape = np.stack([np.roll(household_load_shape(T, rng.normal(7.5, 0.7), rng.normal(19.0, 1.0),
                                                   rng.uniform(0.3, 0.9)), -SHIFT) for _ in range(n)])
    load = scale[:, None] * shape
    mean = np.roll(household_load_shape(T), -SHIFT)
    fresh = rng.permutation(n) < round(new_share * n)
    known = np.where(fresh[:, None], mean / mean.sum(), load / load.sum(1, keepdims=True))
    kw = np.where(rng.random(n) < 0.6, rng.uniform(3.0, 8.0, n), 0.0)
    cap = np.where(rng.random(n) < 0.8, rng.choice([5.0, 10.0, 13.5], n), 0.0)
    return People(load, known, kw, cap, np.zeros(n, np.int64), np.arange(n))


@dataclass(frozen=True)
class Market:
    """The grid and the public state. It does not change when prosumers change."""

    base: np.ndarray                    # [T, W] demand of all others minus utility solar
    peak: float
    sun: np.ndarray                     # [W] share of clear-sky production
    pw: np.ndarray                      # [W]
    Pz: np.ndarray                      # [Z, Z]
    pz: np.ndarray                      # [Z]
    ws: np.ndarray                      # [D] one path of public states
    zs: np.ndarray                      # [D, T]
    n: int

    def path(self, seed, days):
        """The same market with another random path of public states."""
        rng = np.random.default_rng([seed, 11])
        ws = rng.choice(self.pw.size, days, p=self.pw)
        zs, z = np.empty((days, T), np.int64), rng.choice(self.pz.size, p=self.pz)
        for k in range(days):
            for t in range(T):
                zs[k, t] = z
                z = z if rng.random() < KEEP else rng.choice(self.pz.size, p=self.pz)
        return replace(self, ws=ws, zs=zs)

    @property
    def blocks(self):
        """(sizes, costs) of the generators that can be planned, cheapest first."""
        return 1.1 * self.peak * np.array([0.45, 0.22, 0.20, 0.13]), np.array([0.12, 0.25, 0.32, 0.90])


def make(seed, n=20, days=120, share=0.3):
    rng = np.random.default_rng([seed, 5])
    people = draw(rng, n)
    x = np.sort(np.clip(np.random.default_rng(0).beta(5.0, 1.5, 30000), 0.05, 1.0)).reshape(3, -1)
    sun, pw = x.mean(1), np.full(3, 1 / 3)
    others = people.load.sum() * (1 - share) / share * np.roll(household_load_shape(T), -SHIFT) / T
    net = others + people.load.sum(0) - people.kw.sum() * SOL * (sun @ pw)
    peak = float(net.max())
    base = others[:, None] - 0.35 * peak * SOL[:, None] / SOL.max() * sun
    Pz = KEEP * np.eye(5) + (1 - KEEP) * STEADY
    mkt = Market(base, peak, sun, pw, Pz, STEADY.copy(), np.zeros(0, np.int64),
                 np.zeros((0, T), np.int64), n)
    return mkt.path(seed, days), people


# ------------------------------------------------------------------ supply

@njit(cache=True)
def _plan(need, sizes, costs, reserve, voll, cap_r):
    """Cheapest plan D for the needs [n] of one step on n equally likely days, and its cost per day.
    The cost is convex and piecewise linear in D. Its slope just above D is the cost of the next
    generator minus reserve * P[need > D] minus (voll - reserve) * P[need > D + cap_r]. The first
    corner at which this slope is not negative is best."""
    x, n = np.sort(need), need.size
    edge = np.zeros(sizes.size + 1)
    edge[1:] = np.cumsum(sizes)
    top = edge[-1]
    corners = np.concatenate((edge, x, x - cap_r))
    corners = np.sort(corners[(corners >= 0) & (corners <= top)])

    def rising(D):
        if D >= top:
            return True
        c = costs[np.searchsorted(edge, D, side="right") - 1]
        above = n - np.searchsorted(x, D, side="right")
        lost = n - np.searchsorted(x, D + cap_r, side="right")
        return c - (reserve * above + (voll - reserve) * lost) / n >= 0

    lo, hi = 0, corners.size - 1                            # the last corner is top
    while lo < hi:
        mid = (lo + hi) // 2
        if rising(corners[mid]):
            hi = mid
        else:
            lo = mid + 1
    D = corners[lo]
    v = 0.0
    for k in range(sizes.size):
        v += costs[k] * min(max(D - edge[k], 0.0), sizes[k])
    y = np.maximum(x - D, 0.0)
    return D, v + (reserve * np.minimum(y, cap_r) + voll * np.maximum(y - cap_r, 0.0)).sum() / n


@njit(cache=True)
def _supply(total, shock, ws, W, sizes, costs, reserve, voll, cap_r):
    D, Tn = total.shape
    plan, cost = np.zeros((Tn, W)), 0.0
    lost, slope = np.zeros((D, Tn)), np.zeros((D, Tn))
    for w in range(W):
        idx = np.flatnonzero(ws == w)
        if idx.size == 0:
            continue
        for t in range(Tn):
            need = total[idx, t] + shock[idx, t]
            at, v = _plan(need, sizes, costs, reserve, voll, cap_r)
            plan[t, w] = at
            cost += v * idx.size
            for i in range(idx.size):
                y = need[i] - at
                lost[idx[i], t] = max(y - cap_r, 0.0)
                slope[idx[i], t] = voll if y > cap_r else (reserve if y > 0 else 0.0)
    return cost / D, plan, lost, slope


def supply(mkt, trade, guard=VOLL):
    """Cost of supply for the total trade of the prosumers [D, T]: dict with cost and unserved
    energy per day and the plan [T, W]. guard: how much the plan fears a kWh that is not served. A value
    above VOLL plans more generation. The cost always counts VOLL."""
    sizes, costs = mkt.blocks
    cost, plan, lost, _ = _supply(trade + mkt.base[:, mkt.ws].T, SHOCK[mkt.zs] * mkt.peak, mkt.ws,
                                  mkt.pw.size, sizes, costs, RESERVE, guard, 0.1 * mkt.peak)
    eue = lost.sum(1).mean()
    return dict(cost=cost - (guard - VOLL) * eue, plan=plan, eue=eue)


# ------------------------------------------------------------------ baselines and responses

def net_load(mkt, p, i):
    """[T, W] trade of prosumer i without battery and car."""
    return p.load[i][:, None] - p.kw[i] * SOL[:, None] * mkt.sun


def baseline(mkt, p, i, extra):
    """[T, W]: the average consumption per day comes from the meter, its hours from the first
    estimate. Production is known, because panels must be registered before they may sell.
    extra: kWh per day that the battery losses and the car add to the consumption.

    (A first version also learned the size of the panels from the meter, by a regression of the
    daily totals on sunshine. A battery can fake it: it charges on cloudy days and discharges on
    sunny ones. See README.md.)"""
    return (p.load[i].sum() + extra) * p.shape[i][:, None] - p.kw[i] * SOL[:, None] * mkt.sun


@dataclass(frozen=True)
class Policy:
    """What the ISO decides. menu: (c, m) pairs, m in NIS per day, a fee if negative. Today's tariff
    is always open, unless ``forced``."""

    lam: np.ndarray                     # [T, W, Z]
    mu: np.ndarray                      # [T, W, Z]
    menu: tuple = ((0.1, 0.0),)
    forced: bool = False
    guard: float = VOLL                 # caution of the generation plan (supply)


def respond(mkt, p, i, lam=None, mu=None, c=0.0, extra=None, rounds=3, warm=None, path=True):
    """Best response of prosumer i to one tariff (today's if lam is None), without the discount m.
    Returns the policy tables and exact averages per day: cost, bill, wear, the mean energy
    that battery and car take in each public state (use), and the trade on the path. warm: the
    answer to a similar tariff, from which the search starts."""
    net, W, Z = net_load(mkt, p, i), mkt.pw.size, mkt.pz.size
    cap, ev = float(p.cap[i]), int(p.ev[i])
    down, up = moves(cap, min(cap / 2, 5.0) / 2)
    today = lam is None
    if today:
        lam, mu, rounds = np.full((T, W, Z), P0), np.full((T, W, Z), M0), 1
    phi, frozen = 0.0, extra is not None                    # frozen: the baseline cannot move
    extra = float(ev) if extra is None else float(extra)
    end = np.zeros((Z, down + up and LEVELS or 1))
    if warm is not None and not today:
        phi, extra, end = warm["phi"], (extra if frozen else warm["extra"]), warm["end"]
    prob = mkt.pw[:, None] * mkt.pz
    for k in range(1 if frozen or not (cap or ev) else rounds):
        nhat = baseline(mkt, p, i, extra)
        move, car, _, end = solve(lam, mu, net, nhat, phi, 0.0 if today else c, cap, down, up, ev,
                                  mkt.Pz, mkt.pw, end)
        g1, g2, gp, pr, wear, add = average(move, car, net, cap, ev, mkt.Pz, mkt.pz, mkt.pw)
        if today or frozen:
            break
        # value of one more kWh: it raises the average consumption, and with it later baselines
        g = g1 / pr
        y = np.where(nhat > 0, P0, M0)[:, :, None] - np.where(nhat[:, :, None] > 0, lam, mu) \
            - c * (g - nhat[:, :, None])
        y = (y * mkt.pz).sum(2)                             # [T, W]
        phi, extra = float((y * p.shape[i][:, None]).sum(0) @ mkt.pw), float(add @ mkt.pw)
    same = float(((P0 * gp + M0 * (g1 - gp)) * mkt.pw[:, None]).sum())      # today's bill, same readings
    if today:
        bill = same
    else:
        nh = nhat[:, :, None]
        usual = (old(nh) - new(nh, lam, mu)) * pr
        bill = float(((usual + lam * gp + mu * (g1 - gp) + 0.5 * c * (g2 - 2 * nh * g1 + nh ** 2 * pr))
                      * mkt.pw[:, None]).sum())
    trade = play(move, car, net, cap, ev, mkt.ws, mkt.zs)[0] if path else None
    return dict(cost=bill + wear, bill=bill, same=same, wear=wear, trade=trade, extra=float(add @ mkt.pw),
                use=g1 / pr - net[:, :, None],
                nhat=None if today else nhat, tables=(move, car), phi=phi, end=end)
