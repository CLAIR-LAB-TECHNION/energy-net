"""
The practice market: many prosumers, played by one network, meet random tariffs (README.md).

Several markets run side by side. Each has 60 prosumers, 48 of them with a battery. Only these 48 decide something, so
each of them is one environment for the learning algorithm. One episode is 112 days of 48 steps. Every episode brings a
new tariff, a new population, and new weather and shortages.

The rules are those of research/s2_continuous_game (bills, batteries, weather, shortages, production), with two changes:
    baseline   the fit of the daily sums of the 28 days before, updated every night (there: a fit over many years)
    prices     a random tariff of stage 1, plus a random reaction to the total demand of the last 3 and 24 hours,
               compared with what is usual for this time, weather and shortage
What is usual is a linear function of weather and shortage for each time of day, fitted to the 28 days before. The
reaction starts on day 29, when this fit contains only days of this episode.

A prosumer sees: time, weather, its own load, battery and baseline, the present price, the prices of the last 3 hours,
and the answers of the ISO to 2,304 questions "what would you charge if it were time t, with weather x, shortage u and
recent demand D?". It never sees the shortage or the total demand. ``Market.look`` puts the answers in the order in which
they matter now: the next 24 hours, for today's weather and, for tomorrow, the average weather.

Reward of a step: what the prosumer saves against a twin with an idle battery, which meets the same prices and has its
own baseline. The twin does not depend on the decisions. It only removes noise.

For the learning algorithms, the reward also counts the energy in the battery: STORED times (discount * energy after the
step - energy before it). Without this, selling stored energy pays at once and its later value has to be discovered, and
TD3 first learned to keep the battery empty. Such a term, the discounted change of a function of the state, leaves the
best policy unchanged (Ng, Harada and Russell 1999). Tests and costs never contain it.
"""

from dataclasses import dataclass
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3.common.vec_env import VecEnv

from research.s2_continuous_game.game import (EX, GAP_MIN, KEEP, M0, NOISE, P0, SOL, U, WEAR, X, XQ, Policy, draw,
                                              hats)
from research.s2_continuous_game.learn import SIZE, tariff
from research.s2_continuous_game.prosumers import ETA, T

DAYS, PAST, N, OWNERS = 112, 28, 60, 48
XA, UA = np.array([0.45, 0.70, 0.85, 1.0]), np.array([-2.0, -0.5, 1.0, 2.0])     # weather and shortage in the questions
DA = np.array([-0.03, 0.0, 0.03])               # recent demand in the questions, above usual, as a share of the peak
STRONG, STEP = 0.20, 0.03                       # the price rises by up to 0.20 if demand is 3% of the peak above usual
MOST = 0.40                                     # no reaction to demand moves the price by more than this
SCALE = 10.0                                    # rewards are multiplied by this for the learning algorithm
STORED = 0.55                                   # value of a stored kWh in the reward: about the usual price minus losses
G = SOL.sum()
WEIGHT = hats(XQ, XA).mean(0)                   # how often each weather of the questions counts for tomorrow


@dataclass
class Case:
    """One market for one episode. Arrays over days start PAST days before the first day that is played."""

    lam: np.ndarray                     # [T, X, U] prices of stage 1
    gap: float                          # what the ISO pays less than it charges
    c: float                            # curvature of the penalty
    react: np.ndarray                   # [2] price change if the demand of the last 3, 24 hours is 3% above usual
    load: np.ndarray                    # [OWNERS, T] consumption
    shape: np.ndarray                   # [OWNERS, T]
    kw: np.ndarray                      # [OWNERS]
    cap: np.ndarray                     # [OWNERS]
    xs: np.ndarray                      # [PAST + days + 1]
    us: np.ndarray                      # [PAST + days + 1, T]
    net: np.ndarray                     # [OWNERS, PAST + days + 1, T] consumption minus production
    rest: np.ndarray                    # [PAST + days + 1, T] trade of the prosumers without a battery
    peak: float                         # kWh per step

    @property
    def days(self):
        return self.xs.size - PAST - 1


def designed(k):
    """Designed tariff k of 5, from experiment 1 of research/s2_continuous_game with 1,000 prosumers."""
    z = np.load(Path(__file__).parent / "data" / "tariffs.npz")
    lam = z["lam"][k].astype(float)
    return Policy(lam, lam - max(float(z["gap"][k]), GAP_MIN), float(z["c"][k]))


def people(rng):
    """60 prosumers, exactly 48 with a battery. As in stage 1, all batteries of a market are 0.5 to 2 times as large."""
    p = draw(rng, N, rng.uniform(0, 1))
    cap = np.where(np.arange(N) < OWNERS, rng.choice([5.0, 10.0, 13.5], N), 0.0) * rng.uniform(0.5, 2.0)
    return p, cap


def weather(rng, days):
    e = rng.standard_normal(days * T)
    e[1:] *= np.sqrt(1 - KEEP ** 2)
    for k in range(1, e.size):
        e[k] += KEEP * e[k - 1]
    return np.clip(rng.beta(5.0, 1.5, days), X[0], 1.0), e.reshape(days, T)


def case(rng, peak, days=DAYS, who=None, reaction=True, change=None):
    """A random case. who: (prosumers, batteries) of ``people``, default new ones. change: size of the random changes of
    the designed tariff (standard deviation of the 25 numbers), default random between 0 and 1. So some tariffs are close
    to a designed one, and others are far away."""
    base, change = designed(rng.integers(5)), rng.uniform(0, 1) if change is None else change
    pol = tariff(base, np.clip(change * rng.standard_normal(SIZE), -2.5, 2.5))
    both = rng.uniform(0, STRONG) * (rng.random() > 1 / 3) * reaction               # a third of the tariffs: none
    part = rng.random()
    p, cap = people(rng) if who is None else who
    xs, us = weather(rng, PAST + days + 1)
    made = p.kw[:, None, None] * SOL * xs[:, None]
    made = made * np.maximum(1 + NOISE * rng.standard_normal(made.shape), 0)
    net = p.load[:, None, :] - made
    o = slice(OWNERS)
    return Case(pol.lam, float((pol.lam - pol.mu).mean()), pol.c, both * np.array([part, 1 - part]), p.load[o], p.shape[o],
                p.kw[o], cap[o], xs, us, net[o], net[OWNERS:].sum(0), peak)


def fit(sums, xs, sun):
    """Least squares of daily sums [E, 28] on the weather [E, 28]: usual consumption, and size of the panels for those
    who have some (sun)."""
    mx, my = xs.mean(1), sums.mean(1)
    dx = xs - mx[:, None]
    slope = np.where(sun, (dx * sums).sum(1) / np.maximum((dx ** 2).sum(1), 1e-9), 0.0)
    return my - slope * mx, -slope / G


def price(x, lam, mu):
    """Cost of the trade x at the prices lam and mu."""
    return np.where(x > 0, lam * x, mu * x)


class Market(VecEnv):
    """markets x 48 prosumers side by side. cases: fixed list (for tests), default random ones, new in every episode.
    gamma: discount factor of the learning algorithm, for the value of stored energy in its reward. None: without it."""

    def __init__(self, seed, peak, markets=8, cases=None, days=DAYS, spread=True, gamma=None):
        self.gamma = gamma
        self.rng, self.peak, self.days = np.random.default_rng([seed, 31]), peak, days if cases is None else cases[0].days
        self.fixed, self.M = cases, markets if cases is None else len(cases)
        self.E, self.of = self.M * OWNERS, np.repeat(np.arange(self.M), OWNERS)
        M, E, D = self.M, self.E, PAST + self.days + 1
        self.lam, self.xs, self.us = np.zeros((M, T, X.size, U.size)), np.zeros((M, D)), np.zeros((M, D, T))
        self.gap, self.c, self.react, self.rest = np.zeros(M), np.zeros(M), np.zeros((M, 2)), np.zeros((M, D, T))
        self.load, self.shape = np.zeros((E, T)), np.zeros((E, T))
        self.kw, self.cap, self.rate, self.s = (np.zeros(E) for _ in range(4))
        self.net, self.sums, self.idle = np.zeros((E, D, T)), np.zeros((E, D)), np.zeros((E, D))
        self.total = np.zeros((M, D, T))                # trade of all 60 prosumers, as a share of the peak
        self.ring, self.recent, self.past = np.zeros((M, T)), np.zeros((M, 6)), np.zeros((M, 6))
        self.day, self.t = np.zeros(M, int), 0
        self.ask = np.zeros((M, T, XA.size, UA.size))   # answers of the ISO at the usual demand
        self.cost, self.bill, self.saved = np.zeros(E), np.zeros(E), np.zeros(E)        # from day 29 on
        for m in range(M):
            self._begin(m)
            if cases is None and spread:                # the markets do not all end on the same day
                self.day[m] = self.rng.integers(self.days)
        self.still = np.full(M, PAST) + self.day        # the reaction starts after 28 played days
        self._night()
        size = self.look().shape[1]
        super().__init__(E, gym.spaces.Box(-np.inf, np.inf, (size,), np.float32), gym.spaces.Box(-1, 1, (1,), np.float32))
        self.nothing = [{} for _ in range(E)]

    # ---------------------------------------------------------------- an episode

    def _quiet(self, m):
        e = slice(m * OWNERS, (m + 1) * OWNERS)
        return (self.net[e].sum(0) + self.rest[m]) / self.peak

    def _begin(self, m):
        k = self.fixed[m] if self.fixed is not None else case(self.rng, self.peak, self.days)
        e = slice(m * OWNERS, (m + 1) * OWNERS)
        self.lam[m], self.gap[m], self.c[m], self.react[m] = k.lam, k.gap, k.c, k.react
        self.xs[m], self.us[m], self.rest[m] = k.xs, k.us, k.rest
        self.load[e], self.shape[e], self.kw[e], self.cap[e], self.net[e] = k.load, k.shape, k.kw, k.cap, k.net
        self.rate[e], self.s[e] = np.minimum(k.cap / 2, 5.0) / 2, 0.5 * k.cap
        self.idle[e] = k.net.sum(2)                     # daily sums with an idle battery
        self.sums[e] = self.idle[e]                     # the past of everybody: an idle battery
        self.total[m] = self._quiet(m)
        self.ring[m], self.recent[m], self.day[m] = 0.0, 0.0, 0
        h = hats(XA, X)
        u = hats(UA, U)
        self.ask[m] = np.einsum("tij,xi,uj->txu", k.lam, h, u)

    def _night(self):
        """Everything that is fixed for one day: baselines, prices for the weather of the day, what is usual."""
        M, of, now = self.M, self.of, PAST + self.day
        last = now[:, None] - PAST + np.arange(PAST)                                    # [M, 28] the days before
        xs, sun = self.xs[np.arange(M)[:, None], last], self.kw > 0
        x = self.xs[np.arange(M), now]
        rows = np.arange(self.E)[:, None]
        self.level, self.size = fit(self.sums[rows, last[of]], xs[of], sun)
        twin = fit(self.idle[rows, last[of]], xs[of], sun)
        day = lambda f, w: f[0][:, None] * self.shape - f[1][:, None] * SOL * w[of][:, None]
        mean = np.full(M, EX[0])
        self.ref, self.twin = day((self.level, self.size), x), day(twin, x)
        both = lambda a, b: np.cumsum(np.concatenate([np.zeros((a.shape[0], 1) + a.shape[2:]), a, b], 1), 1)
        sunny = lambda w: self.load - self.kw[:, None] * SOL * w[of][:, None]
        self.far_ref = both(self.ref, day((self.level, self.size), mean))               # sums over [E, 97]
        self.far_net = both(sunny(x), sunny(mean))
        h = hats(x, XA)
        today = np.einsum("mx,mtxu->mtu", h, self.ask)
        self.answers, self.far = today, both(today, np.einsum("x,mtxu->mtu", WEIGHT, self.ask))
        self.lamx = np.einsum("mx,mtxu->mtu", hats(x, X), self.lam)
        # what is usual: for each time of day, a + b x + c u, fitted to the 28 days before
        A = np.stack([np.ones((M, PAST, T)), np.repeat(xs[:, :, None], T, 2), self.us[np.arange(M)[:, None], last]], 3)
        y = self.total[np.arange(M)[:, None], last]
        S = np.einsum("mdti,mdtj->mtij", A, A) + 1e-3 * np.eye(3)
        b = np.linalg.solve(S, np.einsum("mdti,mdt->mti", A, y)[..., None])[..., 0]
        self.usual = b[:, :, 0] + b[:, :, 1] * x[:, None] + b[:, :, 2] * self.us[np.arange(M), now]
        self.on = now >= self.still + PAST
        self.sofar = np.zeros(self.E)
        self._post()

    def _post(self):
        """The price of this step."""
        u = self.us[np.arange(self.M), PAST + self.day, self.t]
        at = np.einsum("mu,mu->m", hats(u, U), self.lamx[:, self.t])
        d = np.stack([self.recent.mean(1), self.ring.mean(1)], 1)
        move = np.clip((self.react * d).sum(1) / STEP, -MOST, MOST) * self.on
        self.now = at + move

    def look(self):
        """What the prosumers see [E, size]."""
        t, of = self.t, self.of
        k = t + 2 * np.arange(25)
        hours = lambda f: (f[:, k[1:]] - f[:, k[:-1]]) / 2                              # means of the next 24 hours
        prices = ((hours(self.far) - P0) / 0.3).reshape(self.M, -1)
        reaction = self.react.sum(1, keepdims=True) / STRONG                           # from the answers for three demands
        angle = 2 * np.pi * t / T
        public = np.concatenate([
            np.tile([np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)], (self.M, 1)),
            self.xs[np.arange(self.M), PAST + self.day][:, None], (self.now[:, None] - P0) / 0.3,
            (self.answers[:, t] - P0) / 0.3, self.past,
            self.gap[:, None] / 0.1, np.log(self.c / 0.2)[:, None], reaction, prices], 1)
        net = self.net[np.arange(self.E), PAST + self.day[of], t]
        own = np.stack([net, self.ref[:, t], self.s / self.cap, self.cap / 10, self.rate,
                        (self.level - self.load.sum(1)) / 5, (self.size - self.kw) / 3, self.sofar / 5], 1)
        ahead = hours(self.far_net)
        return np.concatenate([public[of], own, ahead, hours(self.far_ref) - ahead], 1).astype(np.float32)

    def play(self, a):
        """One step. a [E]: share of the largest possible charge (1) or discharge (-1). Returns the savings [E]."""
        of, t, d = self.of, self.t, PAST + self.day
        b = np.clip(a, -1, 1) * self.rate
        b = np.clip(b, -np.minimum(self.rate, self.s * ETA), np.minimum(self.rate, (self.cap - self.s) / ETA))
        lam, c = self.now[of], self.c[of]
        mu, net = lam - self.gap[of], self.net[np.arange(self.E), d[of], t]
        g, ref, twin = net + b, self.ref[:, t], self.twin[:, t]
        bill = price(ref, P0, M0) + price(g, lam, mu) - price(ref, lam, mu) + 0.5 * c * (g - ref) ** 2
        other = price(twin, P0, M0) + price(net, lam, mu) - price(twin, lam, mu) + 0.5 * c * (net - twin) ** 2
        cost, count = bill + WEAR * np.abs(b), self.day[of] >= PAST
        self.cost += cost * count
        self.bill += bill * count
        self.saved += (other - cost) * count
        self.last, self.trade = b, g
        self.s = np.clip(self.s + np.where(b > 0, b * ETA, b / ETA), 0, self.cap)
        self.sofar += b
        rows = np.arange(self.E)
        self.sums[rows, d[of]] += b                     # the day started with the sum of an idle battery
        now = (np.bincount(of, g, self.M) + self.rest[np.arange(self.M), d, t]) / self.peak
        self.total[np.arange(self.M), d, t] = now
        miss = (now - self.usual[:, t]) * self.on
        self.ring[:, t] = miss
        self.recent = np.concatenate([self.recent[:, 1:], miss[:, None]], 1)
        self.past = np.concatenate([self.past[:, 1:], (self.now[:, None] - P0) / 0.3], 1)
        self.t += 1
        if self.t == T:
            self.t = 0
            self.day += 1
            self._night()
        else:
            self._post()
        return other - cost

    # ---------------------------------------------------------------- for the learning algorithms

    def reset(self):
        return self.look()

    def step_async(self, actions):
        self.actions = np.asarray(actions, float).reshape(-1)

    def step_wait(self):
        before = self.s
        r = self.play(self.actions)
        if self.gamma is not None:
            r = r + STORED * (self.gamma * self.s - before)
        r = (r * SCALE).astype(np.float32)
        obs, done, infos = self.look(), np.zeros(self.E, bool), self.nothing
        ended = np.flatnonzero((self.day >= self.days) & (self.t == 0))
        if ended.size and self.fixed is None:
            done = np.isin(self.of, ended)              # the time is over, but life goes on: no real end
            infos = [dict(terminal_observation=obs[e], **{"TimeLimit.truncated": True}) if done[e] else {}
                     for e in range(self.E)]
            for m in ended:
                self._begin(m)
                self.still[m], self.past[m] = PAST, 0.0
            self._night()
            obs = self.look()
        return obs, r, done, infos

    def close(self):
        pass

    def get_attr(self, name, indices=None):
        return [getattr(self, name, None) for _ in self._get_indices(indices)]

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        return [getattr(self, name)(*args, **kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper, indices=None):
        return [False for _ in self._get_indices(indices)]


assert XA.size * UA.size * DA.size * T == 2304
