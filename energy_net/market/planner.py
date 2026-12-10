"""
Social planner: the first-best day-ahead battery schedule.

The planner controls every battery directly and minimizes expected system
cost (generation + VoLL * unserved energy + battery wear) over outage
scenarios. Battery schedules are fixed before the scenario is revealed,
exactly like prosumers that respond to day-ahead tariffs, so the planner
is the best outcome any day-ahead tariff design could induce.

An optional CVaR cap on daily unserved energy turns it into the
risk-constrained (CMDP-style) benchmark.

The duals of the energy balance are the marginal costs that a *uniform*
price must equal to support the optimum (first welfare theorem).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from energy_net.market.population import BatteryFleet


class PlannerInfeasible(RuntimeError):
    """The risk cap is tighter than any battery schedule can achieve."""


@dataclass(frozen=True)
class PlannerSolution:
    charge: np.ndarray            # [N, T]
    discharge: np.ndarray         # [N, T]
    soc: np.ndarray               # [N, T + 1]
    expected_cost: float          # objective value
    marginal_cost: np.ndarray     # [T] expected marginal cost (supporting uniform price)
    scenario_marginal_cost: np.ndarray  # [S, T]
    shed: np.ndarray              # [S, T]

    @property
    def battery(self) -> np.ndarray:
        return self.charge - self.discharge


def plan(net_load: np.ndarray, base_load: np.ndarray, battery: BatteryFleet,
         capacity: np.ndarray, costs: np.ndarray, voll: float,
         degradation_cost: float = 0.01, cvar_alpha: Optional[float] = None,
         cvar_limit: Optional[float] = None, scenario_weights=None) -> PlannerSolution:
    """
    Args:
        net_load: [N, T] prosumer load minus PV.
        base_load: [T] inflexible demand of everyone else.
        battery: The prosumers' batteries.
        capacity: [S, U, T] available capacity per outage scenario.
        costs: [U] marginal costs.
        voll: Value of lost load.
        cvar_alpha, cvar_limit: If given, CVaR_alpha of daily unserved
            energy must not exceed ``cvar_limit``.
    """
    net_load = np.asarray(net_load, dtype=float)
    n, t_steps = net_load.shape
    s_count, u_count, _ = capacity.shape
    weights = (np.full(s_count, 1.0 / s_count) if scenario_weights is None
               else np.asarray(scenario_weights, dtype=float))
    active = np.flatnonzero(battery.capacity > 1e-12)
    a = active.size
    steps = np.arange(t_steps)

    # Variable layout: per active battery c[T], d[T], s[T]; per scenario
    # g[U, T], shed[T], spill[T]; optional CVaR zeta, u[S].
    off_bat = 0
    n_bat = 3 * t_steps * a
    off_scen = n_bat
    per_scen = (u_count + 2) * t_steps
    use_cvar = cvar_alpha is not None and cvar_limit is not None
    off_cvar = off_scen + per_scen * s_count
    n_var = off_cvar + ((1 + s_count) if use_cvar else 0)

    def c_idx(j):
        return off_bat + 3 * t_steps * j + steps

    def d_idx(j):
        return c_idx(j) + t_steps

    def s_idx(j):
        return c_idx(j) + 2 * t_steps

    def g_idx(sc, unit):
        return off_scen + per_scen * sc + unit * t_steps + steps

    def shed_idx(sc):
        return off_scen + per_scen * sc + u_count * t_steps + steps

    def spill_idx(sc):
        return shed_idx(sc) + t_steps

    cost = np.zeros(n_var)
    lower = np.zeros(n_var)
    upper = np.full(n_var, np.inf)
    rows, cols, vals, b_eq = [], [], [], []
    row = 0
    for j, i in enumerate(active):
        cost[c_idx(j)] = degradation_cost
        cost[d_idx(j)] = degradation_cost
        upper[c_idx(j)] = battery.charge_rate[i]
        upper[d_idx(j)] = battery.discharge_rate[i]
        upper[s_idx(j)] = battery.capacity[i]
        r = row + steps
        rows += [r, r[1:], r, r]
        cols += [s_idx(j), s_idx(j)[:-1], c_idx(j), d_idx(j)]
        vals += [np.ones(t_steps), -np.ones(t_steps - 1),
                 np.full(t_steps, -battery.charge_efficiency[i]),
                 np.full(t_steps, 1.0 / battery.discharge_efficiency[i])]
        rhs = np.zeros(t_steps)
        rhs[0] = battery.initial[i]
        b_eq.append(rhs)
        row += t_steps
    balance_row = row
    demand = base_load + net_load.sum(axis=0)
    for sc in range(s_count):
        for unit in range(u_count):
            cost[g_idx(sc, unit)] = weights[sc] * costs[unit]
            upper[g_idx(sc, unit)] = capacity[sc, unit]
        cost[shed_idx(sc)] = weights[sc] * voll
        r = row + steps
        for unit in range(u_count):
            rows.append(r); cols.append(g_idx(sc, unit)); vals.append(np.ones(t_steps))
        rows += [r, r]
        cols += [shed_idx(sc), spill_idx(sc)]
        vals += [np.ones(t_steps), -np.ones(t_steps)]
        for j in range(a):
            rows += [r, r]
            cols += [c_idx(j), d_idx(j)]
            vals += [-np.ones(t_steps), np.ones(t_steps)]
        b_eq.append(demand.copy())
        row += t_steps

    a_eq = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                             shape=(row, n_var))
    b_eq = np.concatenate(b_eq)

    ub_rows, ub_cols, ub_vals, b_ub = [], [], [], []
    ub_row = 0
    for j, i in enumerate(active):  # terminal level s[T-1] >= initial
        ub_rows.append([ub_row]); ub_cols.append([s_idx(j)[-1]]); ub_vals.append([-1.0])
        b_ub.append(-battery.initial[i]); ub_row += 1
    if use_cvar:
        zeta = off_cvar
        u_vars = off_cvar + 1 + np.arange(s_count)
        lower[zeta] = -np.inf
        for sc in range(s_count):  # u_s >= sum_t shed - zeta
            ub_rows.append(np.full(t_steps + 2, ub_row))
            ub_cols.append(np.concatenate([shed_idx(sc), [zeta, u_vars[sc]]]))
            ub_vals.append(np.concatenate([np.ones(t_steps), [-1.0, -1.0]]))
            b_ub.append(0.0); ub_row += 1
        ub_rows.append(np.full(1 + s_count, ub_row))
        ub_cols.append(np.concatenate([[zeta], u_vars]))
        ub_vals.append(np.concatenate([[1.0], weights / (1.0 - cvar_alpha)]))
        b_ub.append(cvar_limit); ub_row += 1
    a_ub = (sparse.csr_matrix((np.concatenate(ub_vals), (np.concatenate(ub_rows),
                                                          np.concatenate(ub_cols))),
                              shape=(ub_row, n_var)) if ub_row else None)

    bounds = [(lo, None if np.isinf(hi) else hi) for lo, hi in zip(lower, upper)]
    bounds = [(None if np.isinf(lo) else lo, hi) for lo, hi in bounds]
    result = linprog(cost, A_ub=a_ub, b_ub=np.asarray(b_ub) if ub_row else None,
                     A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if result.status == 2:
        raise PlannerInfeasible(f"planner LP infeasible: {result.message}")
    if result.status != 0:
        raise RuntimeError(f"planner LP failed: {result.message}")
    x = result.x

    charge = np.zeros((n, t_steps))
    discharge = np.zeros((n, t_steps))
    soc = np.repeat(battery.initial[:, None], t_steps + 1, axis=1)
    for j, i in enumerate(active):
        charge[i] = np.clip(x[c_idx(j)], 0.0, None)
        discharge[i] = np.clip(x[d_idx(j)], 0.0, None)
        soc[i, 1:] = x[s_idx(j)]
    duals = result.eqlin.marginals[balance_row:].reshape(s_count, t_steps)
    scenario_mc = duals / weights[:, None]
    shed = np.stack([x[shed_idx(sc)] for sc in range(s_count)])
    return PlannerSolution(charge=charge, discharge=discharge, soc=soc,
                           expected_cost=float(result.fun), marginal_cost=duals.sum(axis=0),
                           scenario_marginal_cost=scenario_mc, shed=shed)
