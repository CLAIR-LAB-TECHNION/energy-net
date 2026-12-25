"""
Exact expected dispatch cost under forced outages (no sampled scenarios).

A unit is up or down for a whole day. Units with equal marginal cost and capacity profile
are interchangeable, so the outage state is the number of units that are up in each class.
With a few classes of a few units all states can be enumerated with their probabilities.

For each interval t the expected cost G_t(q_t) = E[generation cost + VoLL * unserved energy]
is then a known convex piecewise-linear function of the aggregate load q_t (kWh), with slope 0
for q_t < 0 (excess supply is spilled at no cost). ``ExactOutages`` evaluates G, its one-sided
slopes and the expected unserved energy exactly, and adds G to a QP exactly.

``OutageChain`` makes outages persist over days: a unit that is down stays down with
probability 1 - 1/repair_days, and the up -> down probability keeps the unit's long-run
outage rate. Given yesterday's state, today's distribution is exact and differs by day.
"""

from dataclasses import dataclass, field
from itertools import product
from typing import Optional

import numpy as np

from energy_net.market.generation import GenerationFleet


def _count_distribution(p_up) -> np.ndarray:
    """[m + 1, T] distribution of the number of units up, for independent units with
    probabilities ``p_up`` [m, T] (Poisson-binomial)."""
    dist = np.ones((1, p_up.shape[1]))
    for p in p_up:
        none = np.zeros((1, p_up.shape[1]))
        dist = np.vstack([dist * (1.0 - p), none]) + np.vstack([none, dist * p])
    return dist


@dataclass
class ExactOutages:
    """G_t(q) = E[merit-order cost + voll * unserved] for one day.

    Args:
        fleet: the units; ``day`` and ``steps`` select their availability profiles.
        p_down: [U] probability that each unit is down today (default: its outage rate), or
            [U, T] when it differs by interval (forecasts further ahead are less certain).
        base: [T] inflexible load outside the prosumers (kWh); every method takes the
            prosumers' total and adds ``base``.
        nominal: [U, T] capacity of each unit when it is up (default: the fleet's profile of
            ``day``), for windows that do not start at midnight.
    """

    fleet: GenerationFleet
    day: int
    steps: int
    base: np.ndarray
    p_down: Optional[np.ndarray] = None
    nominal: Optional[np.ndarray] = None
    weights: np.ndarray = field(init=False)     # [S, T] state probabilities
    capacity: np.ndarray = field(init=False)    # [S, C, T] class capacity, cheapest first
    costs: np.ndarray = field(init=False)       # [C]

    def __post_init__(self):
        units = self.fleet.units
        self.base = np.asarray(self.base, float)
        self.voll = float(self.fleet.voll)
        nominal = (self.fleet.nominal_capacity(self.day, self.steps) if self.nominal is None
                   else np.asarray(self.nominal, float))
        down = (np.array([u.outage_rate for u in units]) if self.p_down is None
                else np.asarray(self.p_down, float))
        if down.ndim == 1:
            down = np.repeat(down[:, None], self.steps, axis=1)
        classes = {}
        for j, u in enumerate(units):
            classes.setdefault((float(u.marginal_cost), nominal[j].tobytes()), []).append(j)
        keys = sorted(classes, key=lambda k: k[0])
        self.costs = np.array([k[0] for k in keys])
        dists = [_count_distribution(1.0 - down[classes[k]]) for k in keys]    # [m + 1, T]
        unit_cap = [nominal[classes[k][0]] for k in keys]
        states = list(product(*(range(len(d)) for d in dists)))
        w = np.array([np.prod([d[m] for d, m in zip(dists, s)], axis=0) for s in states])
        keep = w.max(axis=1) > 0
        self.weights = w[keep]
        self.capacity = np.array([[m * cap for m, cap in zip(s, unit_cap)]
                                  for s, k in zip(states, keep) if k])
        self.cum = np.cumsum(self.capacity, axis=1)                      # [S, C, T]

    # ---------------------------------------------------------------- evaluation
    def _parts(self, total):
        q = self.base + np.asarray(total, float)
        pos = np.maximum(q, 0.0)
        prev = np.concatenate([np.zeros_like(self.cum[:, :1]), self.cum[:, :-1]], axis=1)
        out = np.clip(pos[None, None, :] - prev, 0.0, self.capacity)     # merit order
        shed = np.maximum(pos[None, :] - self.cum[:, -1], 0.0)
        return q, out, shed

    def cost_t(self, total) -> np.ndarray:
        """[T] G_t at base + total."""
        _, out, shed = self._parts(total)
        return (self.weights * (np.einsum("sct,c->st", out, self.costs) + self.voll * shed)).sum(0)

    def cost(self, total) -> float:
        return float(self.cost_t(total).sum())

    def slopes(self, total, tol: float = 1e-7):
        """([T] left, [T] right) slope of G_t: every value in between is a subgradient."""
        q = self.base + np.asarray(total, float)

        def slope(x):          # cost of the unit serving the kWh just above x
            idx = (self.cum <= x[None, None, :]).sum(axis=1)             # units fully used
            price = np.append(self.costs, self.voll)[idx]
            return np.where(x < 0, 0.0, (self.weights * price).sum(0))
        return slope(q - tol), slope(q + tol)

    def price(self, total) -> np.ndarray:
        return self.slopes(total)[1]

    def eue(self, total) -> float:
        """Expected unserved energy (kWh per day)."""
        return float((self.weights * self._parts(total)[2]).sum())

    # ---------------------------------------------------------------- inside a QP
    def segments(self):
        """Per interval: (lengths, slopes) of the pieces of G_t on [0, inf), slopes increasing."""
        out = []
        for t in range(self.steps):
            pts = np.unique(np.concatenate([[0.0], self.cum[:, :, t].ravel()]))
            pts = pts[np.concatenate([[True], np.diff(pts) > 1e-9])]
            mids = np.append(0.5 * (pts[:-1] + pts[1:]), pts[-1] + 1.0)
            idx = (self.cum[:, :, t][:, :, None] <= mids[None, None, :]).sum(axis=1)
            slope = self.weights[:, t] @ np.append(self.costs, self.voll)[idx]
            length = np.append(np.diff(pts), np.inf)
            new = np.concatenate([[True], np.diff(slope) > 1e-12])       # merge equal slopes
            out.append((np.bincount(np.cumsum(new) - 1, weights=length), slope[new]))
        return out

    def add(self, qp, total_terms) -> None:
        """Add G(base + sum of terms) to an ``n0_prosumer_model`` QP; rows named 'balance'."""
        segs = self.segments()
        spill = qp.var(self.steps, 0.0)
        terms = [(spill, -1.0)] + [(idx, -1.0) for idx in total_terms]
        for j in range(max(len(s) for _, s in segs)):
            length = np.array([l[j] if j < len(l) else 0.0 for l, _ in segs])
            slope = np.array([s[j] if j < len(s) else 0.0 for _, s in segs])
            z = qp.var(self.steps, 0.0, length)
            qp.linear(z, slope)
            terms.append((z, 1.0))
        qp.eq(terms, self.base, name="balance")


class OutageChain:
    """Unit states over days: a two-state Markov chain per unit with its long-run outage rate."""

    def __init__(self, fleet: GenerationFleet, days: int, seed: int = 0, repair_days: float = 3.0,
                 outage_scale: float = 1.0):
        rate = np.clip(outage_scale * np.array([u.outage_rate for u in fleet.units]), 0.0, 0.95)
        rng = np.random.default_rng([seed, 23])
        stay = np.where(rate > 0, 1.0 - 1.0 / repair_days, 0.0)
        fail = np.minimum(rate * (1.0 - stay) / np.maximum(1.0 - rate, 1e-12), 1.0)
        down = rng.random(rate.size) < rate                     # state on the day before day 0
        self.p_down, self.down = [], []
        for _ in range(days):
            p = np.where(down, stay, fail)
            self.p_down.append(p)                               # known when day k is priced
            down = rng.random(rate.size) < p
            self.down.append(down)                              # revealed after day k
        self.p_down, self.down = np.array(self.p_down), np.array(self.down)
