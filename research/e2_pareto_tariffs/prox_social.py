"""
The proximal social problem: what one round of the Pareto-improving tariff
sequence (THEORY.md, C2) implements.

    min_b   W(b) + c/2 * sum_i || b_i - r_i ||^2

over battery schedules b_i = charge_i - discharge_i (usage q_i = n_i + b_i),
where W = expected generation cost + VoLL * unserved energy + battery wear,
and r_i is the reference (last round's battery schedule). ``curvature=0``
is the planner itself. Solved exactly as a QP with Clarabel.

The dual of the energy balance, summed over scenarios, is the expected
marginal cost lambda (a subgradient of the expected dispatch cost G at the
optimal aggregate): the equilibrium price of the round.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from energy_net.market.generation import economic_dispatch
from energy_net.market.population import BatteryFleet


def merge_units(capacity: np.ndarray, costs: np.ndarray):
    """Sum the capacity of units with equal marginal cost ([S, U, T] -> [S, U', T])."""
    costs = np.asarray(costs, dtype=float)
    levels = np.unique(costs)
    merged = np.stack([capacity[:, costs == c, :].sum(axis=1) for c in levels], axis=1)
    return merged, levels


def expected_dispatch(demand: np.ndarray, capacity: np.ndarray, costs: np.ndarray, voll: float,
                      weights=None):
    """(G(Q), a subgradient of G at Q): expected cost and expected merit-order price."""
    dispatch = economic_dispatch(demand, capacity, costs, voll)
    s = dispatch.n_scenarios
    w = np.full(s, 1.0 / s) if weights is None else np.asarray(weights, dtype=float)
    cost = float(w @ (dispatch.generation_cost + voll * dispatch.shed).sum(axis=1))
    return cost, w @ dispatch.marginal_price


@dataclass(frozen=True)
class ProxSolution:
    charge: np.ndarray      # [N, T]
    discharge: np.ndarray   # [N, T]
    price: np.ndarray       # [T] expected marginal cost at the optimum (equilibrium price)
    social_cost: float      # W at the optimum (without the proximal term)
    wear: np.ndarray        # [N] battery wear cost per prosumer

    @property
    def battery(self) -> np.ndarray:
        return self.charge - self.discharge


def solve_prox(net_load: np.ndarray, base_load: np.ndarray, battery: BatteryFleet,
               capacity: np.ndarray, costs: np.ndarray, voll: float, degradation_cost: float,
               curvature: float, reference_battery: np.ndarray, weights=None) -> ProxSolution:
    """Solve the proximal social QP. ``capacity`` is [S, U, T] (merge units first for speed)."""
    import clarabel

    net_load = np.asarray(net_load, dtype=float)
    n, t_steps = net_load.shape
    s_count, u_count, _ = capacity.shape
    w = np.full(s_count, 1.0 / s_count) if weights is None else np.asarray(weights, dtype=float)
    active = np.flatnonzero((battery.capacity > 1e-12) &
                            ((battery.charge_rate > 1e-12) | (battery.discharge_rate > 1e-12)))
    a = active.size
    steps = np.arange(t_steps)
    ref = np.asarray(reference_battery, dtype=float)

    per_bat, per_scen = 3 * t_steps, (u_count + 2) * t_steps
    off_scen = per_bat * a
    n_var = off_scen + per_scen * s_count

    def c_idx(j): return per_bat * j + steps
    def d_idx(j): return c_idx(j) + t_steps
    def s_idx(j): return c_idx(j) + 2 * t_steps
    def g_idx(sc, u): return off_scen + per_scen * sc + u * t_steps + steps
    def shed_idx(sc): return off_scen + per_scen * sc + u_count * t_steps + steps
    def spill_idx(sc): return shed_idx(sc) + t_steps

    q = np.zeros(n_var)
    upper = np.full(n_var, np.inf)
    p_rows, p_cols, p_vals = [], [], []
    eq_r, eq_c, eq_v, b_eq = [], [], [], []
    row = 0
    for j, i in enumerate(active):
        q[c_idx(j)] = degradation_cost - curvature * ref[i]
        q[d_idx(j)] = degradation_cost + curvature * ref[i]
        upper[c_idx(j)] = battery.charge_rate[i]
        upper[d_idx(j)] = battery.discharge_rate[i]
        upper[s_idx(j)] = battery.capacity[i]
        if curvature > 0:  # c/2 (c - d)^2, upper triangle
            p_rows += [c_idx(j), c_idx(j), d_idx(j)]
            p_cols += [c_idx(j), d_idx(j), d_idx(j)]
            p_vals += [np.full(t_steps, curvature), np.full(t_steps, -curvature),
                       np.full(t_steps, curvature)]
        r = row + steps
        eq_r += [r, r[1:], r, r]
        eq_c += [s_idx(j), s_idx(j)[:-1], c_idx(j), d_idx(j)]
        eq_v += [np.ones(t_steps), -np.ones(t_steps - 1),
                 np.full(t_steps, -battery.charge_efficiency[i]),
                 np.full(t_steps, 1.0 / battery.discharge_efficiency[i])]
        rhs = np.zeros(t_steps)
        rhs[0] = battery.initial[i]
        b_eq.append(rhs)
        row += t_steps
    balance_row = row
    demand = np.asarray(base_load, dtype=float) + net_load.sum(axis=0)
    for sc in range(s_count):
        r = row + steps
        for u in range(u_count):
            q[g_idx(sc, u)] = w[sc] * costs[u]
            upper[g_idx(sc, u)] = capacity[sc, u]
            eq_r.append(r); eq_c.append(g_idx(sc, u)); eq_v.append(np.ones(t_steps))
        q[shed_idx(sc)] = w[sc] * voll
        eq_r += [r, r]
        eq_c += [shed_idx(sc), spill_idx(sc)]
        eq_v += [np.ones(t_steps), -np.ones(t_steps)]
        for j in range(a):
            eq_r += [r, r]
            eq_c += [c_idx(j), d_idx(j)]
            eq_v += [-np.ones(t_steps), np.ones(t_steps)]
        b_eq.append(demand.copy())
        row += t_steps
    n_eq = row

    a_eq = sparse.csc_matrix((np.concatenate(eq_v), (np.concatenate(eq_r), np.concatenate(eq_c))),
                             shape=(n_eq, n_var))
    # Inequalities (Ax + s = b, s >= 0): terminal level, x <= upper, -x <= 0.
    term_rows = [sparse.csc_matrix(([-1.0], ([0], [s_idx(j)[-1]])), shape=(1, n_var))
                 for j in range(a)]
    has_upper = np.flatnonzero(np.isfinite(upper))
    eye = sparse.identity(n_var, format="csc")
    blocks = [a_eq] + term_rows + [eye[has_upper], -eye]
    a_mat = sparse.vstack(blocks, format="csc")
    b_vec = np.concatenate([np.concatenate(b_eq), -battery.initial[active],
                            upper[has_upper], np.zeros(n_var)])
    p_mat = (sparse.csc_matrix((np.concatenate(p_vals), (np.concatenate(p_rows),
                                                          np.concatenate(p_cols))),
                               shape=(n_var, n_var)) if p_vals
             else sparse.csc_matrix((n_var, n_var)))
    cones = [clarabel.ZeroConeT(n_eq), clarabel.NonnegativeConeT(a_mat.shape[0] - n_eq)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    solution = clarabel.DefaultSolver(p_mat, q, a_mat, b_vec, cones, settings).solve()
    if str(solution.status) not in ("Solved", "AlmostSolved"):
        raise RuntimeError(f"proximal social QP failed: {solution.status}")
    x = np.asarray(solution.x)
    z = np.asarray(solution.z)

    charge = np.zeros((n, t_steps))
    discharge = np.zeros((n, t_steps))
    for j, i in enumerate(active):
        charge[i] = np.clip(x[c_idx(j)], 0.0, None)
        discharge[i] = np.clip(x[d_idx(j)], 0.0, None)
    # Clarabel's KKT: P x + q + A' z = 0, so d(optimum)/d(demand) = -z on the balance rows.
    price = -z[balance_row:n_eq].reshape(s_count, t_steps).sum(axis=0)
    wear = degradation_cost * (charge + discharge).sum(axis=1)
    g_cost, _ = expected_dispatch(demand + (charge - discharge).sum(axis=0), capacity, costs,
                                  voll, w)
    return ProxSolution(charge=charge, discharge=discharge, price=price,
                        social_cost=g_cost + float(wear.sum()), wear=wear)
