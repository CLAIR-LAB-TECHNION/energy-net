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

Slacks. Every Afriat row "j supported by k" may hold up to a slack:
  * ``slack``: a numerical tolerance on every row (solver precision);
  * ``support_slack[k]``: extra slack on every row supported by logged pair k
    (THEORY.md, Proposition C3.5: 2 delta ||pi_k||_1 under net-load errors <= delta);
  * ``new_slack``: extra slack on every row supported by the new pair (an argument
    of the methods, because it depends on the new tariff).
Device structure (optional, an assumption, not revealed preference):
  * ``lower <= b_t <= upper``: the battery's nameplate power ratings;
  * ``sum_t b_t >= energy``: no energy creation over the day (energy = 0).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import linprog


def effective_prices(buy: np.ndarray, quadratic: np.ndarray, usage: np.ndarray) -> np.ndarray:
    """pi = grad bill(q) for bill = buy . q + quadratic/2 ||q||^2 (+ fixed), buy = sell."""
    return np.asarray(buy, dtype=float) + np.asarray(quadratic, dtype=float)[..., None] * usage


def afriat_slack(b: np.ndarray, pi: np.ndarray, extra: Optional[np.ndarray] = None) -> float:
    """Smallest s >= 0 with phi_l - phi_k + pi_k'(b_l - b_k) + extra[k, l] >= -s for all k != l.

    ``extra`` [K, K] holds per-row slacks that are allowed for free (default 0). The result
    is 0 (up to solver precision) iff the pairs are rationalized by a convex cost with those
    row slacks.
    """
    k_count = b.shape[0]
    if k_count < 2:
        return 0.0
    extra = np.zeros((k_count, k_count)) if extra is None else np.asarray(extra, dtype=float)
    pairs = [(k, l) for k in range(k_count) for l in range(k_count) if k != l]
    n_var = k_count + 1  # phi, s
    rows, cols, vals, rhs = [], [], [], []
    for r, (k, l) in enumerate(pairs):
        # -(phi_l - phi_k) - s <= pi_k'(b_l - b_k) + extra[k, l]
        rows += [r, r, r]; cols += [l, k, k_count]; vals += [-1.0, 1.0, -1.0]
        rhs.append(float(pi[k] @ (b[l] - b[k])) + float(extra[k, l]))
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
    support_slack: Optional[np.ndarray] = None   # [K], money
    lower: Optional[np.ndarray] = None           # [T] or scalar, kWh per interval
    upper: Optional[np.ndarray] = None           # [T] or scalar, kWh per interval
    energy: Optional[float] = None               # kWh per day

    def __post_init__(self):
        self.b = np.atleast_2d(np.asarray(self.b, dtype=float))
        self.pi = np.atleast_2d(np.asarray(self.pi, dtype=float))
        k_count, t_steps = self.b.shape
        self.support = (np.zeros(k_count) if self.support_slack is None
                        else np.asarray(self.support_slack, dtype=float).reshape(k_count))
        self.lo_limit = (None if self.lower is None
                         else np.broadcast_to(np.asarray(self.lower, float), (t_steps,)).copy())
        self.hi_limit = (None if self.upper is None
                         else np.broadcast_to(np.asarray(self.upper, float), (t_steps,)).copy())
        self.fallbacks = 0

    def _problem(self, a: np.ndarray, curvature: float, new_slack: float):
        b_hist, pi_hist = self.b, self.pi
        k_count, t_steps = b_hist.shape
        eps, sup = float(self.slack), self.support
        # Variables: b [T], phi [K], phi_new, w.
        i_b, i_phi, i_new, i_w = 0, t_steps, t_steps + k_count, t_steps + k_count + 1
        n_var = i_w + 1
        rows, cols, vals, rhs = [], [], [], []
        r = 0

        def add(coef: dict, const: float, row_slack: float):
            # coef . x + const >= -row_slack   <=>   -coef . x + s = const + row_slack, s >= 0
            nonlocal r
            for col, val in coef.items():
                if np.ndim(val):
                    idx = np.arange(col, col + len(val))
                    rows.extend([r] * len(val)); cols.extend(idx); vals.extend(-np.asarray(val))
                else:
                    rows.append(r); cols.append(col); vals.append(-float(val))
            rhs.append(const + row_slack)
            r += 1

        for k in range(k_count):
            for l in range(k_count):
                if k != l:
                    add({i_phi + l: 1.0, i_phi + k: -1.0},
                        float(pi_hist[k] @ (b_hist[l] - b_hist[k])), eps + sup[k])
            # new point supported by logged pair k
            add({i_new: 1.0, i_phi + k: -1.0, i_b: pi_hist[k]}, float(-pi_hist[k] @ b_hist[k]),
                eps + sup[k])
            # logged point k supported by the new point (pi'(b) = a + c' b)
            add({i_phi + k: 1.0, i_new: -1.0, i_b: -a + curvature * b_hist[k],
                 i_w: -curvature}, float(a @ b_hist[k]), eps + new_slack)
        if self.hi_limit is not None:
            for t in range(t_steps):
                add({i_b + t: -1.0}, float(self.hi_limit[t]), 0.0)   # b_t <= upper_t
        if self.lo_limit is not None:
            for t in range(t_steps):
                add({i_b + t: 1.0}, float(-self.lo_limit[t]), 0.0)   # b_t >= lower_t
        if self.energy is not None:
            add({i_b: np.ones(t_steps)}, float(-self.energy), 0.0)   # sum_t b_t >= energy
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

    def ball_box(self, a: np.ndarray, curvature: float, new_slack: float = 0.0):
        """Outer box of the set from pairwise monotonicity alone (always valid, cheap).

        The two Afriat rows between logged pair k and the new point imply
        (pi'(b) - pi_k)'(b - b_k) <= S_k, with S_k the sum of the two rows' slacks, i.e. b
        lies in the ball with centre b_k - u_k / (2c') and radius
        sqrt(||u_k||^2 / (4 c'^2) + S_k / c'), where u_k = pi'(b_k) - pi_k.
        """
        b_hist, pi_hist = self.b, self.pi
        u = (np.asarray(a, float) + curvature * b_hist) - pi_hist
        centre = b_hist - u / (2.0 * curvature)
        pair_slack = 2.0 * self.slack + self.support + float(new_slack)
        radius = np.sqrt((u ** 2).sum(axis=1) / (4.0 * curvature ** 2) + pair_slack / curvature)
        lo = (centre - radius[:, None]).max(axis=0)
        hi = (centre + radius[:, None]).min(axis=0)
        if self.lo_limit is not None:
            lo = np.maximum(lo, self.lo_limit)
        if self.hi_limit is not None:
            hi = np.minimum(hi, self.hi_limit)
        return lo, hi

    def bounds(self, a: np.ndarray, curvature: float, new_slack: float = 0.0,
               intervals=None, sides=("lo", "hi")):
        """(lo [T], hi [T]): the range of each b_t over the identified set.

        Exact (second-order cone programs) on the requested ``intervals`` (default: all)
        and ``sides``; elsewhere the monotonicity ball box, which contains the set. If the
        solver fails on an interval, that interval also keeps the ball box, so the bounds
        stay valid (only looser). ``self.fallbacks`` counts such intervals.
        """
        import clarabel

        if curvature <= 0:
            raise ValueError("the new tariff needs a positive curvature (bounded, unique responses)")
        a = np.asarray(a, float)
        box_lo, box_hi = self.ball_box(a, curvature, new_slack)
        lo, hi = box_lo.copy(), box_hi.copy()
        self.fallbacks = 0
        t_steps = self.b.shape[1]
        intervals = range(t_steps) if intervals is None else list(intervals)
        jobs = [(t, sign, out) for t in intervals
                for side, sign, out in (("lo", 1.0, lo), ("hi", -1.0, hi)) if side in sides]
        if not jobs:
            return lo, hi
        a_mat, b_vec, n_lin, _, n_var = self._problem(a, float(curvature), float(new_slack))
        cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(n_lin),
                 clarabel.SecondOrderConeT(t_steps + 2)]
        settings = clarabel.DefaultSettings()
        settings.verbose = False
        settings.presolve_enable = False   # keep every row, so objective updates are allowed
        p_mat = sparse.csc_matrix((n_var, n_var))
        solver = None
        for t, sign, out in jobs:
            q = np.zeros(n_var); q[t] = sign
            if solver is None:
                solver = clarabel.DefaultSolver(p_mat, q, a_mat, b_vec, cones, settings)
            else:
                solver.update(q=q)
            sol = solver.solve()
            if str(sol.status) in ("Solved", "AlmostSolved"):
                value = sign * sol.obj_val
                # Never report a range narrower than the solver can certify: keep the
                # optimum, but inside the valid outer box.
                out[t] = (max(value, box_lo[t]) if sign > 0 else min(value, box_hi[t]))
            else:
                self.fallbacks += 1
                solver = None   # start afresh after a failure
        return lo, hi

    def contains(self, b_new: np.ndarray, a: np.ndarray, curvature: float,
                 new_slack: float = 0.0, tol: float = 1e-6) -> bool:
        """Whether b_new is in the set (feasibility of the Afriat system with b fixed)."""
        k_count = self.b.shape[0]
        pi_new = np.asarray(a, float) + curvature * b_new
        extra = np.zeros((k_count + 1, k_count + 1))
        extra[:k_count, :] = self.support[:, None]
        extra[k_count, :] = float(new_slack)
        slack = afriat_slack(np.vstack([self.b, b_new]), np.vstack([self.pi, pi_new]), extra)
        inside = slack <= self.slack + tol
        if self.hi_limit is not None:
            inside &= bool(np.all(b_new <= self.hi_limit + tol))
        if self.lo_limit is not None:
            inside &= bool(np.all(b_new >= self.lo_limit - tol))
        if self.energy is not None:
            inside &= bool(b_new.sum() >= self.energy - tol)
        return inside
