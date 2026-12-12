"""
Black-box equilibrium prices from non-binding bids (THEORY.md, section 3, Remark).

In round k each prosumer's controller answers price queries: for a price lambda [T]
it reports the usage it would choose under the round-k tariff,

    q_i(lambda) = argmin_q  lambda . q + c/2 ||q - q_i^{k-1}||^2 + f_i(q).

The ISO never sees f_i. The equilibrium price maximizes the concave dual function

    D(lambda) = sum_i phi_i(lambda) + lambda . B - G*(lambda),

whose smooth part has gradient B + sum_i q_i(lambda) and is (N/c)-Lipschitz. We run
FISTA (Beck & Teboulle 2009) on it with the exact proximal map of G*: G is a sum over
intervals of one-dimensional piecewise-linear convex functions (merit order over
outage scenarios, VoLL beyond capacity, free spill below zero), so prox of G* follows
from the Moreau identity and an exact one-dimensional prox of each G_t. No
approximation is involved.

Stopping test. A posted price lambda is an equilibrium price iff, for the aggregate
Q = B + sum_i q_i(lambda) it produces, the Fenchel-Young gap
    eps(lambda) = G(Q) + G*(lambda) - lambda . Q
is zero. eps is the primal-dual gap of the round, it is continuous, and THEORY.md
Proposition C2.4 turns it into guarantees: the ISO's profit falls short of (b) by at most
eps, and the responses are within sqrt(eps / c) of the exact proximal step. (The distance
of lambda to [G_t'^-(Q_t), G_t'^+(Q_t)] is reported too, but it jumps at the kinks of
the merit order, so it is not used to stop.) FISTA queries the prosumers at its
extrapolated points; we keep the queried price with the smallest eps and stop once it is
below a tolerance or a query budget runs out.
"""

from dataclasses import dataclass

import numpy as np

from energy_net.market.generation import economic_dispatch


@dataclass
class PiecewiseCost:
    """G(Q) = sum_t G_t(Q_t), each G_t piecewise linear and convex (expected dispatch cost).

    For interval t: breakpoints bp[t] (sorted, the first is 0), values G_t(bp) and the
    slope of every segment: slope[t][0] below bp[0] (zero: free spill), slope[t][j]
    between bp[j-1] and bp[j], slope[t][-1] beyond the last breakpoint (VoLL).
    """

    bp: list
    val: list
    slope: list
    voll: float

    @classmethod
    def from_fleet(cls, capacity, costs, voll):
        capacity = np.asarray(capacity, float)            # [S, U, T]
        costs = np.asarray(costs, float)
        order = np.argsort(costs, kind="stable")
        cum = np.cumsum(capacity[:, order, :], axis=1)    # [S, U, T]
        s_count, _, t_steps = capacity.shape
        bps, vals, slopes = [], [], []
        for t in range(t_steps):
            # Every scenario's cost is linear between its cumulative capacities, so the
            # expected cost is linear between the union of them (and 0 below zero demand).
            bp = np.unique(np.concatenate([[0.0], cum[:, :, t].ravel()]))
            # Evaluate G_t at every breakpoint: treat the breakpoints as columns of one dispatch.
            d = economic_dispatch(bp, capacity[:, :, t:t + 1].repeat(bp.size, axis=2), costs, voll)
            val = (d.generation_cost + voll * d.shed).mean(axis=0)          # [J]
            inner = np.diff(val) / np.diff(bp) if bp.size > 1 else np.zeros(0)
            bps.append(bp)
            vals.append(val)
            slopes.append(np.concatenate([[0.0], inner, [voll]]))
        return cls(bps, vals, slopes, float(voll))

    def value(self, x):
        out = np.empty(len(self.bp))
        for t, (bp, val, sl) in enumerate(zip(self.bp, self.val, self.slope)):
            xt = float(x[t])
            if xt <= bp[0]:
                out[t] = val[0] + sl[0] * (xt - bp[0])
            elif xt >= bp[-1]:
                out[t] = val[-1] + sl[-1] * (xt - bp[-1])
            else:
                out[t] = np.interp(xt, bp, val)
        return out

    def slopes_at(self, x):
        """(left, right) one-sided derivatives of every G_t at x_t."""
        left, right = np.empty(len(self.bp)), np.empty(len(self.bp))
        for t, (bp, sl) in enumerate(zip(self.bp, self.slope)):
            j = np.searchsorted(bp, x[t], side="left")    # first bp >= x
            if j < bp.size and np.isclose(bp[j], x[t], rtol=0.0, atol=1e-9):
                left[t], right[t] = sl[j], sl[j + 1]
            else:
                left[t] = right[t] = sl[j]
        return left, right

    def prox(self, v, sigma):
        """argmin_x G_t(x) + (x - v_t)^2 / (2 sigma_t), interval by interval (exact)."""
        v = np.asarray(v, float)
        sigma = np.broadcast_to(np.asarray(sigma, float), v.shape)
        out = np.empty_like(v)
        for t, (bp, sl) in enumerate(zip(self.bp, self.slope)):
            # v maps to the breakpoint bp[j] iff v in [bp[j] + s sl[j], bp[j] + s sl[j+1]];
            # between such ranges it maps into a segment, x = v - s * slope.
            s = sigma[t]
            lo = bp + s * sl[:-1]
            hi = bp + s * sl[1:]
            j = np.searchsorted(lo, v[t], side="right") - 1   # last breakpoint with lo <= v
            if j >= 0 and v[t] <= hi[j]:
                out[t] = bp[j]
            else:
                out[t] = v[t] - s * sl[j + 1]                 # segment after bp[j] (or before 0)
        return out

    def prox_conjugate(self, y, sigma):
        """prox of sigma G*: y - sigma prox_{G / sigma}(y / sigma) (Moreau identity)."""
        y = np.asarray(y, float)
        return y - sigma * self.prox(y / sigma, 1.0 / sigma)

    def conjugate(self, y):
        """G_t*(y_t) = sup_x y_t x - G_t(x), interval by interval (exact).

        G_t is constant below 0 and has slope VoLL beyond its last breakpoint, so G_t* is
        finite exactly on [0, VoLL]; there the supremum sits at a breakpoint.
        """
        y = np.asarray(y, float)
        out = np.empty(len(self.bp))
        for t, (bp, val) in enumerate(zip(self.bp, self.val)):
            if -1e-12 <= y[t] <= self.voll + 1e-12:
                out[t] = float(np.max(y[t] * bp - val))
            else:
                out[t] = np.inf
        return out

    def fy_gap(self, price, demand):
        """Per-interval Fenchel-Young gap G_t(Q_t) + G_t*(lambda_t) - lambda_t Q_t >= 0.

        Its sum is the smallest eps with lambda in the eps-subdifferential of G at Q
        (THEORY.md 4.1): zero iff lambda is an exact equilibrium price for the aggregate Q.
        Unlike the distance to [left, right], it is continuous in (lambda, Q).
        """
        price, demand = np.asarray(price, float), np.asarray(demand, float)
        return np.maximum(self.value(demand) + self.conjugate(price) - price * demand, 0.0)

    def price_error(self, price, demand):
        """Per-interval distance of the price to the subdifferential [left, right] at demand."""
        left, right = self.slopes_at(demand)
        return np.maximum(left - price, 0.0) + np.maximum(price - right, 0.0)


def bid_price(respond, base, n_prosumers, curvature, cost: PiecewiseCost, start,
              tol=1e-4, max_queries=400):
    """FISTA on the dual with bid queries. ``respond(price) -> usage [N, T]``.

    Stops when the Fenchel-Young gap eps of a queried price (money per day) is <= tol: that
    price is then an eps-equilibrium price, and THEORY.md Proposition C2.4 bounds what the
    round loses. Returns (price, usage at that price, eps, number of queries, eps history).
    """
    step = curvature / n_prosumers                # 1 / L with L = N / c
    lam = np.clip(np.asarray(start, float), 0.0, cost.voll)
    lam_prev, t_prev = lam.copy(), 1.0
    best, history = None, []
    for query in range(1, max_queries + 1):
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t_prev ** 2))
        y = lam + ((t_prev - 1.0) / t_next) * (lam - lam_prev)
        q = respond(y)
        demand = base + q.sum(axis=0)
        err = float(cost.fy_gap(y, demand).sum())
        history.append(err)
        if best is None or err < best[2]:
            best = (y.copy(), q, err)
        if err <= tol:
            break
        lam_prev, lam = lam, cost.prox_conjugate(y + step * demand, step)
        t_prev = t_next
    return best[0], best[1], best[2], query, history
