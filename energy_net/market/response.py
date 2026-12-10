"""
Follower (prosumer) response models.

A response model maps the day's tariffs to each prosumer's battery
schedule and net grid exchange. ``LPBestResponse`` is the rational,
price-taking prosumer with perfect foresight of its own load and PV: it
minimizes its bill plus battery degradation exactly. With linear tariffs
this is an LP (solved by HiGHS, which returns a vertex). With a quadratic
tariff term it is a convex QP, solved exactly with Clarabel by default
(``quadratic="exact"``); ``quadratic="pwl"`` instead approximates the
quadratic by piecewise-linear segments inside the LP (the original
implementation, kept so earlier results can be reproduced).

Tie-breaking matters: with linear prices a prosumer is often indifferent
between several schedules, and how identical prosumers break ties decides
whether their responses coincide (herding) or spread out.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

from energy_net.market.population import BatteryFleet
from energy_net.market.pricing import PersonalTariffs


@dataclass(frozen=True)
class Response:
    net: np.ndarray        # [N, T] grid exchange, positive = import
    charge: np.ndarray     # [N, T] grid-side charging energy
    discharge: np.ndarray  # [N, T] grid-side discharging energy
    soc: np.ndarray        # [N, T + 1] storage level, soc[:, 0] = initial

    @property
    def battery(self) -> np.ndarray:
        """[N, T] net battery energy (charge - discharge)."""
        return self.charge - self.discharge


@dataclass(frozen=True)
class _LP:
    cost: np.ndarray
    eq_rows: np.ndarray
    eq_cols: np.ndarray
    eq_vals: np.ndarray
    b_eq: np.ndarray
    ub_rows: np.ndarray
    ub_cols: np.ndarray
    ub_vals: np.ndarray
    b_ub: np.ndarray
    lower: np.ndarray
    upper: np.ndarray


def _prosumer_lp(load, pv, buy, sell, quad, cap, rate_c, rate_d, eta_c, eta_d, s0,
                 kappa, tie, segments, q_max_import, q_max_export) -> _LP:
    """
    Variables: import segments m[k, t], export segments x[k, t], charge c[t],
    discharge d[t], storage s[t] (end of interval t).
    """
    t_steps = load.shape[0]
    k = segments
    n_m = k * t_steps
    off_x, off_c = n_m, 2 * n_m
    off_d, off_s = off_c + t_steps, off_c + 2 * t_steps
    n_var = off_s + t_steps
    steps = np.arange(t_steps)

    cost = np.zeros(n_var)
    lower = np.zeros(n_var)
    upper = np.full(n_var, np.inf)
    seg = np.repeat(np.arange(k), t_steps)
    width_m = q_max_import / k
    width_x = q_max_export / k
    cost[:n_m] = np.tile(buy, k) + quad * width_m * (seg + 0.5)
    cost[off_x:off_c] = -np.tile(sell, k) + quad * width_x * (seg + 0.5)
    if k > 1:
        bounded = seg < k - 1
        upper[:n_m][bounded] = width_m
        upper[off_x:off_c][bounded] = width_x
    cost[off_c:off_d] = kappa + tie
    cost[off_d:off_s] = kappa + tie
    upper[off_c:off_d] = rate_c
    upper[off_d:off_s] = rate_d
    upper[off_s:] = cap

    # Balance: sum_k m - sum_k x - c + d = load - pv
    rows = [np.tile(steps, k), np.tile(steps, k), steps, steps]
    cols = [np.arange(n_m), off_x + np.arange(n_m), off_c + steps, off_d + steps]
    vals = [np.ones(n_m), -np.ones(n_m), -np.ones(t_steps), np.ones(t_steps)]
    # Storage: s[t] - s[t-1] - eta_c c[t] + d[t] / eta_d = 0 (s[-1] = s0)
    soc_rows = t_steps + steps
    rows += [soc_rows, soc_rows[1:], soc_rows, soc_rows]
    cols += [off_s + steps, off_s + steps[:-1], off_c + steps, off_d + steps]
    vals += [np.ones(t_steps), -np.ones(t_steps - 1), np.full(t_steps, -eta_c),
             np.full(t_steps, 1.0 / eta_d)]
    b_eq = np.concatenate([load - pv, np.zeros(t_steps)])
    b_eq[t_steps] = s0
    # Terminal level: s[T-1] >= s0
    return _LP(cost=cost,
               eq_rows=np.concatenate(rows), eq_cols=np.concatenate(cols),
               eq_vals=np.concatenate(vals), b_eq=b_eq,
               ub_rows=np.array([0]), ub_cols=np.array([off_s + t_steps - 1]),
               ub_vals=np.array([-1.0]), b_ub=np.array([-s0]),
               lower=lower, upper=upper)


def _stack(lps):
    """Block-diagonal stacking of independent problems: (cost, A_eq, b_eq, A_ub, b_ub,
    lower, upper, variable offsets)."""
    n_vars = [lp.cost.shape[0] for lp in lps]
    n_eq = [lp.b_eq.shape[0] for lp in lps]
    n_ub = [lp.b_ub.shape[0] for lp in lps]
    var_off = np.concatenate([[0], np.cumsum(n_vars)])
    eq_off = np.concatenate([[0], np.cumsum(n_eq)])
    ub_off = np.concatenate([[0], np.cumsum(n_ub)])
    a_eq = sparse.csr_matrix((
        np.concatenate([lp.eq_vals for lp in lps]),
        (np.concatenate([lp.eq_rows + eq_off[i] for i, lp in enumerate(lps)]),
         np.concatenate([lp.eq_cols + var_off[i] for i, lp in enumerate(lps)]))),
        shape=(eq_off[-1], var_off[-1]))
    a_ub = sparse.csr_matrix((
        np.concatenate([lp.ub_vals for lp in lps]),
        (np.concatenate([lp.ub_rows + ub_off[i] for i, lp in enumerate(lps)]),
         np.concatenate([lp.ub_cols + var_off[i] for i, lp in enumerate(lps)]))),
        shape=(ub_off[-1], var_off[-1]))
    return (np.concatenate([lp.cost for lp in lps]), a_eq,
            np.concatenate([lp.b_eq for lp in lps]), a_ub,
            np.concatenate([lp.b_ub for lp in lps]),
            np.concatenate([lp.lower for lp in lps]),
            np.concatenate([lp.upper for lp in lps]), var_off)


def _solve(lps):
    """Solve a list of independent LPs as one block-diagonal problem."""
    cost, a_eq, b_eq, a_ub, b_ub, lower, upper, var_off = _stack(lps)
    bounds = [(lo, None if np.isinf(hi) else hi) for lo, hi in zip(lower, upper)]
    result = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds,
                     method="highs")
    if result.status != 0:
        raise RuntimeError(f"prosumer LP failed: {result.message}")
    return [result.x[var_off[i]:var_off[i + 1]] for i in range(len(lps))]


def _solve_qp(lps, quads, t_steps):
    """
    Solve independent convex QPs as one block-diagonal problem with Clarabel.

    Each problem is the single-segment LP of ``_prosumer_lp`` (variables: import m,
    export x, charge, discharge, storage) plus the exact quadratic tariff term
    quad / 2 * (m_t - x_t)^2 = quad / 2 * q_t^2 on the net exchange q = m - x.
    """
    try:
        import clarabel
    except ImportError as exc:  # pragma: no cover - dependency declared in setup.cfg
        raise ImportError("exact quadratic tariffs need the 'clarabel' package "
                          "(pip install clarabel), or use quadratic='pwl'") from exc
    cost, a_eq, b_eq, a_ub, b_ub, lower, upper, var_off = _stack(lps)
    n = var_off[-1]
    # Hessian, upper triangle: quad on (m_t, m_t) and (x_t, x_t), -quad on (m_t, x_t).
    rows, cols, vals = [], [], []
    steps = np.arange(t_steps)
    for i, quad in enumerate(quads):
        m = var_off[i] + steps
        x = var_off[i] + t_steps + steps
        rows += [m, x, m]
        cols += [m, x, x]
        vals += [np.full(t_steps, quad), np.full(t_steps, quad), np.full(t_steps, -quad)]
    p = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n))
    # Clarabel form: A z + s = b, s in cones. Equalities -> zero cone; inequalities and
    # variable bounds -> nonnegative cone.
    eye = sparse.identity(n, format="csr")
    has_upper = np.isfinite(upper)
    has_lower = np.isfinite(lower)
    a = sparse.vstack([a_eq, a_ub, eye[has_upper], -eye[has_lower]]).tocsc()
    b = np.concatenate([b_eq, b_ub, upper[has_upper], -lower[has_lower]])
    cones = [clarabel.ZeroConeT(a_eq.shape[0]),
             clarabel.NonnegativeConeT(a.shape[0] - a_eq.shape[0])]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    # Tight tolerances: with a small curvature c the response amplifies numerical price
    # errors by 1/c (the same mechanism as THEORY D3.3), so 1e-8 leaves ~1e-3 kWh at c=1e-3.
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    solution = clarabel.DefaultSolver(p, cost, a, b, cones, settings).solve()
    if solution.status not in (clarabel.SolverStatus.Solved, clarabel.SolverStatus.AlmostSolved):
        raise RuntimeError(f"prosumer QP failed: {solution.status}")
    z = np.asarray(solution.x)
    return [z[var_off[i]:var_off[i + 1]] for i in range(len(lps))]


class LPBestResponse:
    """
    Exact best response of rational, price-taking prosumers.

    Args:
        degradation_cost: Battery wear cost per kWh moved (charge or
            discharge), so prosumers do not cycle for zero gain.
        tie_break: ``"identical"`` adds the same tiny preference for earlier
            intervals to every prosumer (identical agents respond
            identically: herding); ``"random"`` gives each prosumer its own
            tiny random preferences; ``"none"`` leaves ties to the solver.
        tie_epsilon: Size of the tie-breaking preference (money per kWh).
        quadratic: How a quadratic tariff term is handled. ``"exact"``
            (default) solves the prosumer's convex QP exactly (Clarabel).
            ``"pwl"`` approximates the quadratic by ``segments`` linear
            pieces inside the LP; the response is then exact only for a
            price perturbed by up to curvature * segment width / 2.
            Prosumers with linear tariffs are always solved as an LP.
        segments: Piecewise-linear segments used when ``quadratic="pwl"``.
        joint: Solve all prosumers as one block-diagonal problem (fast). It
            is equivalent to separate solves whenever each prosumer's
            optimum is unique, which the tie-breaking terms (or a positive
            quadratic term) ensure.
        seed: Seed of the ``"random"`` tie-breaking draws.
        forecast_noise: If positive, each prosumer plans its battery on its
            own forecast of load and PV (true values times lognormal noise
            with this sigma) and the plan meets the true load: imperfect
            foresight. Draws depend on ``seed`` and the call count.
    """

    def __init__(self, degradation_cost: float = 0.01, tie_break: str = "identical",
                 tie_epsilon: float = 1e-4, quadratic: str = "exact", segments: int = 16,
                 joint: bool = True, seed: int = 0, forecast_noise: float = 0.0):
        if tie_break not in ("identical", "random", "none"):
            raise ValueError("tie_break must be 'identical', 'random' or 'none'")
        if quadratic not in ("exact", "pwl"):
            raise ValueError("quadratic must be 'exact' or 'pwl'")
        self.degradation_cost = float(degradation_cost)
        self.tie_break = tie_break
        self.tie_epsilon = float(tie_epsilon)
        self.quadratic = quadratic
        self.segments = int(segments)
        self.joint = joint
        self.seed = seed
        self.forecast_noise = float(forecast_noise)
        self._calls = 0

    def _tie(self, n: int, t_steps: int) -> np.ndarray:
        if self.tie_break == "identical":
            return np.tile(self.tie_epsilon * (np.arange(t_steps) + 1) / t_steps, (n, 1))
        if self.tie_break == "random":
            return self.tie_epsilon * np.random.default_rng(self.seed).random((n, t_steps))
        return np.zeros((n, t_steps))

    def respond(self, load: np.ndarray, pv: np.ndarray, battery: BatteryFleet,
                tariffs: PersonalTariffs, initial: Optional[np.ndarray] = None) -> Response:
        load = np.asarray(load, dtype=float)
        pv = np.asarray(pv, dtype=float)
        n, t_steps = load.shape
        if tariffs.buy.shape != (n, t_steps) or battery.n != n:
            raise ValueError("load, tariffs and battery fleet must agree in shape")
        true_net = load - pv
        if self.forecast_noise > 0:
            rng = np.random.default_rng([self.seed, 1234, self._calls])
            self._calls += 1
            load = load * rng.lognormal(0.0, self.forecast_noise, load.shape)
            pv = pv * rng.lognormal(0.0, self.forecast_noise, pv.shape)
        s0 = battery.initial if initial is None else np.asarray(initial, dtype=float)

        net = load - pv
        charge = np.zeros((n, t_steps))
        discharge = np.zeros((n, t_steps))
        soc = np.repeat(s0[:, None], t_steps + 1, axis=1)

        has_battery = (battery.capacity > 1e-12) & (
            (battery.charge_rate > 1e-12) | (battery.discharge_rate > 1e-12))
        active = np.flatnonzero(has_battery)
        if active.size == 0:
            return Response(net=net, charge=charge, discharge=discharge, soc=soc)

        tie = self._tie(n, t_steps)
        lps, use_qp = [], []
        for i in active:
            quad = float(tariffs.quadratic[i])
            exact_qp = quad > 0 and self.quadratic == "exact"
            # The exact QP adds the quadratic as a Hessian, so its LP part is linear only.
            segments = self.segments if (quad > 0 and not exact_qp) else 1
            q_imp = load[i].max() + battery.charge_rate[i] + 1e-6
            q_exp = pv[i].max() + battery.discharge_rate[i] + 1e-6
            lps.append(_prosumer_lp(load[i], pv[i], tariffs.buy[i], tariffs.sell[i],
                                    0.0 if exact_qp else quad,
                                    battery.capacity[i], battery.charge_rate[i],
                                    battery.discharge_rate[i], battery.charge_efficiency[i],
                                    battery.discharge_efficiency[i], s0[i],
                                    self.degradation_cost, tie[i], segments, q_imp, q_exp))
            use_qp.append(exact_qp)

        solutions = [None] * len(lps)
        lp_idx = [j for j, qp in enumerate(use_qp) if not qp]
        qp_idx = [j for j, qp in enumerate(use_qp) if qp]
        groups = [lp_idx] if self.joint else [[j] for j in lp_idx]
        for group in groups:
            if group:
                for j, x in zip(group, _solve([lps[j] for j in group])):
                    solutions[j] = x
        groups = [qp_idx] if self.joint else [[j] for j in qp_idx]
        for group in groups:
            if group:
                quads = [float(tariffs.quadratic[active[j]]) for j in group]
                for j, x in zip(group, _solve_qp([lps[j] for j in group], quads, t_steps)):
                    solutions[j] = x

        for i, lp, x in zip(active, lps, solutions):
            off_c = lp.cost.shape[0] - 3 * t_steps  # after the import/export segments
            c = x[off_c:off_c + t_steps]
            d = x[off_c + t_steps:off_c + 2 * t_steps]
            s = x[off_c + 2 * t_steps:]
            charge[i] = np.clip(c, 0.0, None)
            discharge[i] = np.clip(d, 0.0, None)
            soc[i, 1:] = np.clip(s, 0.0, battery.capacity[i])
        # The battery plan meets the *true* net load (identical without noise).
        net = true_net + charge - discharge
        return Response(net=net, charge=charge, discharge=discharge, soc=soc)


class PassiveResponse:
    """Prosumers that never use their battery (the no-flexibility baseline)."""

    def respond(self, load, pv, battery: BatteryFleet, tariffs: PersonalTariffs,
                initial=None) -> Response:
        load = np.asarray(load, dtype=float)
        n, t_steps = load.shape
        s0 = battery.initial if initial is None else np.asarray(initial, dtype=float)
        zeros = np.zeros((n, t_steps))
        return Response(net=load - np.asarray(pv, dtype=float), charge=zeros,
                        discharge=zeros.copy(), soc=np.repeat(s0[:, None], t_steps + 1, axis=1))
