"""
Revealed-preference identified sets of prosumer responses (THEORY.md, C3).

A prosumer minimizes bill(q) + h(q - n) over its usage q, with h an unknown
convex cost of its device schedule b = q - n (n = its net load). Each logged
day k gives a pair (b_k, pi_k), where pi_k = grad bill_k(q_k) is the effective
marginal price, and -pi_k is a subgradient of h at b_k. A convex h with these
subgradients exists iff the Afriat inequalities hold:

    phi_l >= phi_k - pi_k' (b_l - b_k)     for all k, l.

For a new tariff with marginal price pi'(b) = a + c' b (c' > 0, a = buy' + c' n'),
the responses consistent with SOME such h form the convex set

    R = { b : exists phi, phi_new with the Afriat inequalities for the logged pairs
              plus (b, pi'(b)) }.

The new point's inequalities as the supporting point contain -c'||b||^2, which is
handled exactly with one epigraph variable w >= ||b||^2 (a second-order cone).
Everything is solved with Clarabel.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def effective_prices(buy: np.ndarray, quadratic: np.ndarray, usage: np.ndarray) -> np.ndarray:
    """pi = grad bill(q) for bill = buy . q + quadratic/2 ||q||^2 (+ fixed), buy = sell."""
    return np.asarray(buy, dtype=float) + np.asarray(quadratic, dtype=float)[..., None] * usage


def afriat_slack(b: np.ndarray, pi: np.ndarray) -> float:
    """Smallest s >= 0 such that phi_l - phi_k + pi_k'(b_l - b_k) >= -s for all k != l.

    0 (up to solver precision) iff the pairs are rationalized by a convex cost.
    """
    k_count = b.shape[0]
    if k_count < 2:
        return 0.0
    pairs = [(k, l) for k in range(k_count) for l in range(k_count) if k != l]
    n_var = k_count + 1  # phi, s
    rows, cols, vals, rhs = [], [], [], []
    for r, (k, l) in enumerate(pairs):
        # -(phi_l - phi_k) - s <= pi_k'(b_l - b_k)
        rows += [r, r, r]; cols += [l, k, k_count]; vals += [-1.0, 1.0, -1.0]
        rhs.append(float(pi[k] @ (b[l] - b[k])))
    a_ub = sparse.csr_matrix((vals, (rows, cols)), shape=(len(pairs), n_var))
    cost = np.zeros(n_var); cost[-1] = 1.0
    bounds = [(0.0, 0.0)] + [(None, None)] * (k_count - 1) + [(0.0, None)]
    res = linprog(cost, A_ub=a_ub, b_ub=np.asarray(rhs), bounds=bounds, method="highs")
    if res.status != 0:
        raise RuntimeError(f"Afriat slack LP failed: {res.message}")
    return float(res.x[-1])


@dataclass
class IdentifiedSet:
    """Responses to a new tariff consistent with the logged pairs (b [K, T], pi [K, T])."""

    b: np.ndarray
    pi: np.ndarray
    slack: float = 1e-7
    # Optional storage structure (assumptions, not revealed preference): the device's
    # power limit is the largest |b_t| seen in the logs, and it is lossy storage, so it
    # cannot create energy over the day (sum_t b_t >= 0).
    rate: Optional[float] = None
    storage: bool = False

    def _problem(self, a: np.ndarray, curvature: float):
        b_hist, pi_hist = np.asarray(self.b, float), np.asarray(self.pi, float)
        k_count, t_steps = b_hist.shape
        eps = float(self.slack)
        # Variables: b [T], phi [K], phi_new, w.
        i_b, i_phi, i_new, i_w = 0, t_steps, t_steps + k_count, t_steps + k_count + 1
        n_var = i_w + 1
        rows, cols, vals, rhs = [], [], [], []
        r = 0

        def add(coef: dict, const: float):
            # coef . x + const >= -eps   <=>   -coef . x + s = const + eps, s >= 0
            nonlocal r
            for col, val in coef.items():
                if np.ndim(val):
                    idx = np.arange(col, col + len(val))
                    rows.extend([r] * len(val)); cols.extend(idx); vals.extend(-np.asarray(val))
                else:
                    rows.append(r); cols.append(col); vals.append(-float(val))
            rhs.append(const + eps)
            r += 1

        for k in range(k_count):
            for l in range(k_count):
                if k != l:
                    add({i_phi + l: 1.0, i_phi + k: -1.0}, float(pi_hist[k] @ (b_hist[l] - b_hist[k])))
            # new point supported by logged pair k
            add({i_new: 1.0, i_phi + k: -1.0, i_b: pi_hist[k]}, float(-pi_hist[k] @ b_hist[k]))
            # logged point l supported by the new point (pi'(b) = a + c' b)
            add({i_phi + k: 1.0, i_new: -1.0, i_b: -a + curvature * b_hist[k],
                 i_w: -curvature}, float(a @ b_hist[k]))
        if self.rate is not None:
            for t in range(t_steps):
                add({i_b + t: -1.0}, float(self.rate))   # b_t <= rate
                add({i_b + t: 1.0}, float(self.rate))    # -b_t <= rate
        if self.storage:
            add({i_b: np.ones(t_steps)}, 0.0)            # sum_t b_t >= 0
        n_lin = r
        a_lin = sparse.csc_matrix((vals, (rows, cols)), shape=(n_lin, n_var))
        # phi_0 = 0 (Afriat values are defined up to a constant)
        a_zero = sparse.csc_matrix(([1.0], ([0], [i_phi])), shape=(1, n_var))
        # SOC: (w + 1, 2 b, w - 1) in Q  <=>  w >= ||b||^2;   s = rhs - A x
        soc_rows = [0] + list(range(1, t_steps + 1)) + [t_steps + 1]
        soc_cols = [i_w] + list(range(i_b, i_b + t_steps)) + [i_w]
        soc_vals = [-1.0] + [-2.0] * t_steps + [-1.0]
        a_soc = sparse.csc_matrix((soc_vals, (soc_rows, soc_cols)), shape=(t_steps + 2, n_var))
        b_soc = np.zeros(t_steps + 2); b_soc[0] = 1.0; b_soc[-1] = -1.0
        a_mat = sparse.vstack([a_zero, a_lin, a_soc], format="csc")
        b_vec = np.concatenate([[0.0], np.asarray(rhs), b_soc])
        return a_mat, b_vec, n_lin, t_steps, n_var

    def ball_box(self, a: np.ndarray, curvature: float):
        """Outer box of the set from pairwise monotonicity alone (always valid, cheap).

        Afriat for the pair (logged k, new) implies (pi'(b) - pi_k)'(b - b_k) <= 2 eps, i.e.
        b lies in the ball with centre b_k - u_k / (2c') and radius
        sqrt(||u_k||^2 / (4 c'^2) + 2 eps / c'), where u_k = pi'(b_k) - pi_k.
        """
        b_hist, pi_hist = np.asarray(self.b, float), np.asarray(self.pi, float)
        u = (np.asarray(a, float) + curvature * b_hist) - pi_hist
        centre = b_hist - u / (2.0 * curvature)
        radius = np.sqrt((u ** 2).sum(axis=1) / (4.0 * curvature ** 2)
                         + 2.0 * self.slack / curvature)
        lo = (centre - radius[:, None]).max(axis=0)
        hi = (centre + radius[:, None]).min(axis=0)
        if self.rate is not None:
            lo, hi = np.maximum(lo, -self.rate), np.minimum(hi, self.rate)
        return lo, hi

    def bounds(self, a: np.ndarray, curvature: float):
        """(lo [T], hi [T]): the range of each b_t over the identified set.

        Exact (second-order cone programs). If the solver fails on an interval, that
        interval falls back to the monotonicity ball box, which contains the set, so
        the bounds stay valid (only looser). ``self.fallbacks`` counts such intervals.
        """
        import clarabel

        if curvature <= 0:
            raise ValueError("the new tariff needs a positive curvature (bounded, unique responses)")
        a = np.asarray(a, float)
        a_mat, b_vec, n_lin, t_steps, n_var = self._problem(a, float(curvature))
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(n_lin),
                 clarabel.SecondOrderConeT(t_steps + 2)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        p_mat = sparse.csc_matrix((n_var, n_var))
        box_lo, box_hi = self.ball_box(a, curvature)
        lo, hi = box_lo.copy(), box_hi.copy()
        self.fallbacks = 0
        for t in range(t_steps):
            for sign, out in ((1.0, lo), (-1.0, hi)):
                q = np.zeros(n_var); q[t] = sign
                sol = clarabel.DefaultSolver(p_mat, q, a_mat, b_vec, cones, settings).solve()
                if str(sol.status) in ("Solved", "AlmostSolved"):
                    value = sign * sol.obj_val
                    # Never report a range narrower than the solver can certify: keep the
                    # optimum, but inside the valid outer box.
                    out[t] = (max(value, box_lo[t]) if sign > 0 else min(value, box_hi[t]))
                else:
                    self.fallbacks += 1
        return lo, hi

    def contains(self, b_new: np.ndarray, a: np.ndarray, curvature: float, tol: float = 1e-6) -> bool:
        """Whether b_new is in the set (feasibility of the Afriat system with b fixed)."""
        b_hist, pi_hist = np.asarray(self.b, float), np.asarray(self.pi, float)
        pi_new = np.asarray(a, float) + curvature * b_new
        slack = afriat_slack(np.vstack([b_hist, b_new]), np.vstack([pi_hist, pi_new]))
        inside = slack <= self.slack + tol
        if self.rate is not None:
            inside &= bool(np.all(np.abs(b_new) <= self.rate + tol))
        if self.storage:
            inside &= bool(b_new.sum() >= -tol)
        return inside
