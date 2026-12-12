"""
E1: a certified upper bound for constrained storage control (THEORY.md, C1).

A small constrained MDP that has the features of grid control: a storage unit
serving a demand with AR(1) forecast errors, a cheap unit, and an expensive
unit with Markov forced outages. Unserved energy (EUE) is constrained in
expectation, E[sum_t shed_t] <= d. Reward = -(generation cost + wear) plus a
terminal value of stored energy.

Policies that cannot see the future:
  * rule:  reserve-based rule (discharge in shortages and when the expensive
           unit is marginal, keep a reserve R, charge when cheap);
  * mpc:   certainty-equivalent MPC re-solved every step (shed weight w);
  * plan:  the day-ahead certainty-equivalent schedule executed open loop;
  * dp:    the Lagrangian dynamic program (multiplier mu) on a discretized model,
           simulated on the true continuous model, so its value is achievable.

Bound (Theorem C1.1): for every multiplier mu >= 0 and penalty weights theta,
    U = mu d + E[ max over clairvoyant actions of sum_t (r_t - mu shed_t) - z ],
with the dual-feasible penalty z = sum_t s_t sum_k theta[t, k] F[t, k]: F are
martingale-difference surprises (outage start, repair, demand) revealed 1..12
steps after step t, so E[z] = 0 under every non-anticipative policy. The inner
problem is one LP per path. The best theta (|theta| <= cap) for a training sample
is found by one LP (the clairvoyant charged for in-sample correlation between
holdings and later surprises; theta = minus the duals); the bound is then
estimated on independent test paths. The certified suboptimality of a policy at
its own EUE is estimated path by path (paired), and the dp policies give the
achievable side of the sandwich  J_dp <= J*(d) <= U(d).

Run:  python -m research.e1_certified_bound.bound [--quick] [--seed S] [--variant NAME]
      (seed 0 with the base variant reproduces results/bound_full.md; VARIANTS lists the others)
"""

import argparse
import json
import pathlib
import time
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.stats import norm

OUT = pathlib.Path(__file__).resolve().parent / "results"


@dataclass(frozen=True)
class Params:
    horizon: int = 48
    energy: float = 40.0        # kWh storage capacity
    power: float = 10.0         # kWh per step
    eta: float = 0.95           # charge and discharge efficiency
    cheap_cap: float = 70.0     # kWh per step
    cheap_cost: float = 0.10
    dear_cap: float = 25.0
    dear_cost: float = 0.60
    wear: float = 0.005
    terminal_value: float = 0.10
    rho: float = 0.9            # AR(1) demand error
    sigma: float = 2.5
    p_fail: float = 0.03        # up -> down per step
    p_repair: float = 0.10      # down -> up per step

    def mean_demand(self):
        t = np.arange(self.horizon) * 24.0 / self.horizon
        bump = lambda c, w: np.exp(-0.5 * ((t - c) / w) ** 2)
        return 52.0 + 14.0 * bump(8.0, 1.5) + 34.0 * bump(19.0, 2.0)


# Model variants for the robustness runs (slurm/bound.sbatch): changes to the base Params.
VARIANTS = {
    "base": {},
    "small_battery": dict(energy=20.0, power=5.0),
    "large_battery": dict(energy=80.0, power=20.0),
    "frequent_outages": dict(p_fail=0.06),
    "noisy_demand": dict(sigma=5.0),
}


def sample(params: Params, m: int, seed: int):
    """Scenarios: demand [M, H], outage indicator o [M, H] (1 = expensive unit down), eps [M, H]."""
    rng = np.random.default_rng(seed)
    h = params.horizon
    eps = np.zeros((m, h))
    o = np.zeros((m, h), dtype=int)
    eps[:, 0] = params.sigma / np.sqrt(1 - params.rho ** 2) * rng.standard_normal(m)
    o[:, 0] = rng.random(m) < params.p_fail / (params.p_fail + params.p_repair)
    for t in range(1, h):
        eps[:, t] = params.rho * eps[:, t - 1] + params.sigma * rng.standard_normal(m)
        u = rng.random(m)
        o[:, t] = np.where(o[:, t - 1] == 1, u >= params.p_repair, u < params.p_fail)
    demand = np.maximum(params.mean_demand()[None, :] + eps, 0.0)
    return demand, o, eps


def _block(params: Params, demand, avail, s_init, shed_weight, kappa):
    """Matrices of the LP over M independent paths of length L (path m starts at s_init[m]).

    min sum_j wear (c+d) + a g1 + b g2 + w sh + kappa_j s_j - v s_{L-1}
    s.t. s_j = s_{j-1} + eta c_j - d_j / eta,  g1 + g2 + sh - c + d = demand,  bounds.
    """
    m, length = demand.shape
    nv = 6 * length
    j = np.arange(length)
    c, d, s, g1, g2, sh = (j + k * length for k in range(6))
    cost = np.zeros((m, nv))
    cost[:, c] = params.wear
    cost[:, d] = params.wear
    cost[:, g1] = params.cheap_cost
    cost[:, g2] = params.dear_cost
    cost[:, sh] = np.broadcast_to(np.asarray(shed_weight, float).reshape(-1, 1), (m, length))
    cost[:, s] = kappa
    cost[:, s[-1]] -= params.terminal_value
    upper = np.zeros((m, nv))
    upper[:, c] = params.power
    upper[:, d] = params.power
    upper[:, s] = params.energy
    upper[:, g1] = params.cheap_cap
    upper[:, g2] = params.dear_cap * avail
    upper[:, sh] = np.inf
    rows = [j, j[1:], j, j]
    cols = [s, s[:-1], c, d]
    vals = [np.ones(length), -np.ones(length - 1), np.full(length, -params.eta),
            np.full(length, 1.0 / params.eta)]
    rows += [length + j] * 5
    cols += [g1, g2, sh, c, d]
    vals += [np.ones(length), np.ones(length), np.ones(length), -np.ones(length), np.ones(length)]
    rows, cols, vals = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    nr = 2 * length
    a_eq = sparse.csr_matrix(
        (np.tile(vals, m),
         ((np.arange(m)[:, None] * nr + rows[None, :]).ravel(),
          (np.arange(m)[:, None] * nv + cols[None, :]).ravel())),
        shape=(m * nr, m * nv))
    b = np.zeros((m, nr))
    b[:, 0] = s_init
    b[:, length:] = demand
    bounds = [(0.0, None if np.isinf(hi) else hi) for hi in upper.ravel()]
    return dict(cost=cost, a_eq=a_eq, b=b.ravel(), bounds=bounds, nv=nv,
                idx=dict(c=c, d=d, s=s, g1=g1, g2=g2, sh=sh))


def solve_block(params: Params, demand, avail, s_init, shed_weight, kappa):
    """Solve the block LP. Returns charge, discharge, soc [M, L] and the objective per path [M]."""
    lp = _block(params, demand, avail, s_init, shed_weight, kappa)
    res = linprog(lp["cost"].ravel(), A_eq=lp["a_eq"], b_eq=lp["b"], bounds=lp["bounds"],
                  method="highs")
    if res.status != 0:
        raise RuntimeError(f"block LP failed: {res.message}")
    x = res.x.reshape(demand.shape[0], lp["nv"])
    i = lp["idx"]
    return x[:, i["c"]], x[:, i["d"]], x[:, i["s"]], (x * lp["cost"]).sum(axis=1)


def execute(params: Params, demand_t, avail_t, soc, charge, discharge):
    """Apply one step: merit-order dispatch, returns (reward, shed, new soc)."""
    net = demand_t + charge - discharge
    g1 = np.clip(net, 0.0, params.cheap_cap)
    g2 = np.clip(net - g1, 0.0, params.dear_cap * avail_t)
    shed = np.maximum(net - g1 - g2, 0.0)
    reward = -(params.cheap_cost * g1 + params.dear_cost * g2 + params.wear * (charge + discharge))
    soc = soc + params.eta * charge - discharge / params.eta
    return reward, shed, soc


def expected_availability(params: Params, o_now, steps):
    """P(expensive unit up) for the next ``steps`` steps given its state now (Markov chain)."""
    p, r = params.p_fail, params.p_repair
    up = (1 - o_now).astype(float)
    out = np.empty((o_now.shape[0], steps))
    for k in range(steps):
        out[:, k] = up
        up = up * (1 - p) + (1 - up) * r
    return out


def _stage(params: Params, demand, charge, discharge, avail, mu):
    """Lagrangian stage reward -(generation cost + wear) - mu * shed (broadcasting)."""
    net = demand + charge - discharge
    g1 = np.clip(net, 0.0, params.cheap_cap)
    g2 = np.clip(net - g1, 0.0, params.dear_cap * avail)
    shed = np.maximum(net - g1 - g2, 0.0)
    return -(params.cheap_cost * g1 + params.dear_cost * g2
             + params.wear * (charge + discharge)) - mu * shed


def lagrangian_dp(params: Params, mu, s_step=0.5, n_eps=21, width=3.0):
    """Backward induction for max E[sum_t r_t - mu shed_t] on a discretized model.

    State: stored energy on a grid of ``s_step`` kWh, outage state o, demand error eps on a
    Tauchen grid of ``n_eps`` points (+-``width`` stationary deviations). Action: next energy
    level on the grid. Returns the grid and the continuation tables
    W_t[o, e, s'] = E[V_{t+1}(s', o', e') | o, e], used by the "dp" policy, which is then
    simulated on the true continuous model (so its value is achievable).
    """
    h = params.horizon
    grid = np.arange(0.0, params.energy + 1e-9, s_step)
    sd = params.sigma / np.sqrt(1.0 - params.rho ** 2)
    e_grid = np.linspace(-width * sd, width * sd, n_eps)
    de = e_grid[1] - e_grid[0]
    hi = norm.cdf((e_grid[None, :] + de / 2 - params.rho * e_grid[:, None]) / params.sigma)
    lo = norm.cdf((e_grid[None, :] - de / 2 - params.rho * e_grid[:, None]) / params.sigma)
    hi[:, -1], lo[:, 0] = 1.0, 0.0
    p_e = hi - lo
    p_o = np.array([[1 - params.p_fail, params.p_fail], [params.p_repair, 1 - params.p_repair]])
    step = grid[None, :] - grid[:, None]                       # [s, s']
    chg = np.where(step > 0, step / params.eta, 0.0)
    dis = np.where(step < 0, -step * params.eta, 0.0)
    ok = (chg <= params.power + 1e-9) & (dis <= params.power + 1e-9)
    avail = np.array([1.0, 0.0])[:, None, None, None]
    value = np.broadcast_to(params.terminal_value * grid, (2, n_eps, grid.size)).copy()
    mean = params.mean_demand()
    tables = [None] * h
    for t in reversed(range(h)):
        cont = np.einsum("ab,ce,bes->acs", p_o, p_e, value)    # [o, e, s']
        tables[t] = cont
        dem = np.maximum(mean[t] + e_grid, 0.0)[None, :, None, None]
        q = _stage(params, dem, chg[None, None], dis[None, None], avail, mu) + cont[:, :, None, :]
        value = np.where(ok[None, None], q, -np.inf).max(axis=3)
    return dict(grid=grid, e_grid=e_grid, tables=tables)


def run_policy(params: Params, scen, policy: str, knob: float, dp=None):
    """Simulate a non-anticipative policy. Returns reward [M], shed [M], end-of-step SoC [M, H].

    rule: reserve rule with reserve ``knob`` (kWh); plan / mpc: certainty-equivalent LP with
    shed weight ``knob``; dp: the Lagrangian dynamic program with multiplier ``knob``.
    """
    demand, o, eps = scen
    m, h = demand.shape
    mu = params.mean_demand()
    soc = np.full(m, params.energy / 2)
    total_r, total_shed = np.zeros(m), np.zeros(m)
    path = np.zeros((m, h))
    plan = None
    if policy == "dp" and dp is None:
        dp = lagrangian_dp(params, knob)
    if policy == "plan":
        exp_d = mu[None, :] + params.rho ** np.arange(h)[None, :] * eps[:, :1]
        exp_d[:, 0] = demand[:, 0]
        plan = solve_block(params, exp_d, expected_availability(params, o[:, 0], h),
                           soc, knob, np.zeros((m, h)))
    for t in range(h):
        avail = 1.0 - o[:, t]
        if policy == "rule":
            capacity = params.cheap_cap + params.dear_cap * avail
            short = demand[:, t] - capacity
            can_d = np.minimum(params.power, params.eta * soc)
            can_c = np.minimum(params.power, (params.energy - soc) / params.eta)
            dis = np.where(short > 0, np.minimum(can_d, short), 0.0)
            peak = (short <= 0) & (demand[:, t] > params.cheap_cap) & (soc > knob)
            dis = np.where(peak, np.minimum(np.minimum(params.power, params.eta * (soc - knob)),
                                            demand[:, t] - params.cheap_cap), dis)
            chg = np.where((dis == 0) & (demand[:, t] < params.cheap_cap),
                           np.minimum(can_c, params.cheap_cap - demand[:, t]), 0.0)
        elif policy == "mpc":
            length = h - t
            exp_d = mu[None, t:] + params.rho ** np.arange(length)[None, :] * eps[:, t:t + 1]
            exp_d[:, 0] = demand[:, t]
            exp_a = expected_availability(params, o[:, t], length)
            exp_a[:, 0] = avail
            chg, dis, _, _ = solve_block(params, exp_d, exp_a, soc, knob, np.zeros((m, length)))
            chg, dis = chg[:, 0], dis[:, 0]
        elif policy == "dp":
            grid, e_grid = dp["grid"], dp["e_grid"]
            step = grid[None, :] - soc[:, None]                          # [M, S']
            c_all = np.where(step > 0, step / params.eta, 0.0)
            d_all = np.where(step < 0, -step * params.eta, 0.0)
            ok = (c_all <= params.power + 1e-9) & (d_all <= params.power + 1e-9)
            table = dp["tables"][t][o[:, t]]                             # [M, E, S']
            x = np.clip(eps[:, t], e_grid[0], e_grid[-1])
            j = np.clip(np.searchsorted(e_grid, x) - 1, 0, e_grid.size - 2)
            w = (x - e_grid[j]) / (e_grid[j + 1] - e_grid[j])
            rows = np.arange(m)
            cont = (1 - w)[:, None] * table[rows, j] + w[:, None] * table[rows, j + 1]
            score = _stage(params, demand[:, t:t + 1], c_all, d_all, avail[:, None], knob) + cont
            best = np.where(ok, score, -np.inf).argmax(axis=1)
            chg, dis = c_all[rows, best], d_all[rows, best]
        else:  # plan, executed open loop (always SoC-feasible)
            chg, dis = plan[0][:, t], plan[1][:, t]
        r, shed, soc = execute(params, demand[:, t], avail, soc, chg, dis)
        # Every policy keeps the stored energy in [0, energy] by construction; the clip below
        # only removes linear-program round-off, and the assertion makes sure that is all it does.
        outside = np.maximum(-soc, 0.0) + np.maximum(soc - params.energy, 0.0)
        assert outside.max() <= 1e-6, (
            f"policy {policy} left the battery range by {outside.max():.2e} kWh")
        soc = np.clip(soc, 0.0, params.energy)
        path[:, t] = soc
        total_r += r
        total_shed += shed
    total_r += params.terminal_value * soc
    return total_r, total_shed, path


def features(params: Params, scen, lags=(1,)):
    """Martingale-difference features F[m, t, k] that multiply s_t (energy held after step t).

    The surprises revealed at step u >= 1 are
      outage start  (o_u - p_fail) 1[o_{u-1} = 0],
      repair        (o_u - (1 - p_repair)) 1[o_{u-1} = 1],
      demand        (eps_u - rho eps_{u-1}) / sigma,
    each with mean zero given the information at step u - 1. For every lag j >= 1 the
    surprise at u = t + j therefore has mean zero given the information at step t, so
    E[sum_t kappa_t s_t] = 0 for any non-anticipative policy when kappa_t is a fixed linear
    combination of these features. Feature index = (lag position) * 3 + surprise type.
    """
    _, o, eps = scen
    m, h = o.shape
    sur = np.zeros((m, h, 3))  # sur[:, u] = surprises revealed at step u (u >= 1)
    sur[:, 1:, 0] = (o[:, 1:] - params.p_fail) * (o[:, :-1] == 0)
    sur[:, 1:, 1] = (o[:, 1:] - (1 - params.p_repair)) * (o[:, :-1] == 1)
    sur[:, 1:, 2] = (eps[:, 1:] - params.rho * eps[:, :-1]) / params.sigma
    f = np.zeros((m, h, 3 * len(lags)))
    for i, j in enumerate(lags):
        f[:, :h - j, 3 * i:3 * i + 3] = sur[:, j:]
    return f


def kappa_of(theta, feats):
    return np.einsum("mtk,tk->mt", feats, theta)


def fit_penalty(params: Params, train, mu, cap=None, min_paths=5, block=4, lags=(1,)):
    """Best linear penalty with |theta| <= cap on the training sample, from one LP.

    min over |theta| <= cap of the sample-average bound equals the clairvoyant LP that pays
    cap * |(1/M) sum_m F[m, t, k] s_{m, t}| for in-sample correlation between holdings and the
    next surprise (cap = infinity forces zero correlation); theta = minus the duals of the
    coupling rows. Weights are shared within blocks of ``block`` steps (fewer parameters,
    less overfitting). Features seen on fewer than ``min_paths`` paths get theta = 0.
    Returns theta [H, K] and the in-sample value (mean over paths, reward form).
    """
    if cap is None:
        cap = 2.0 * (mu + params.dear_cost)
    demand, o, _ = train
    m, h = demand.shape
    feats = features(params, train, lags)
    lp = _block(params, demand, 1.0 - o, np.full(m, params.energy / 2), mu, np.zeros((m, h)))
    s_cols = (np.arange(m)[:, None] * lp["nv"] + lp["idx"]["s"][None, :])  # [M, H]
    groups = []
    for start in range(0, h - 1, block):
        steps = np.arange(start, min(start + block, h - 1))  # s_{h-1} has no later surprise
        for k in range(feats.shape[2]):
            if (np.abs(feats[:, steps, k]) > 1e-12).sum() >= min_paths:
                groups.append((steps, k))
    n_x, n_c = lp["a_eq"].shape[1], len(groups)
    # rows: (1/M) sum_m sum_{t in block} F s - e_plus + e_minus = 0, cost cap * (e_plus + e_minus)
    rows = np.concatenate([np.repeat(np.arange(n_c), [m * len(st) for st, _ in groups]),
                           np.arange(n_c), np.arange(n_c)])
    cols = np.concatenate([np.concatenate([s_cols[:, st].ravel() for st, _ in groups]),
                           n_x + np.arange(n_c), n_x + n_c + np.arange(n_c)])
    vals = np.concatenate([np.concatenate([feats[:, st, k].ravel() / m for st, k in groups]),
                           -np.ones(n_c), np.ones(n_c)])
    coupling = sparse.csr_matrix((vals, (rows, cols)), shape=(n_c, n_x + 2 * n_c))
    base = sparse.hstack([lp["a_eq"], sparse.csr_matrix((lp["a_eq"].shape[0], 2 * n_c))])
    a_eq = sparse.vstack([base, coupling]).tocsr()
    b_eq = np.concatenate([lp["b"], np.zeros(n_c)])
    cost = np.concatenate([lp["cost"].ravel(), np.full(2 * n_c, cap * m)])
    res = linprog(cost, A_eq=a_eq, b_eq=b_eq, bounds=lp["bounds"] + [(0.0, None)] * (2 * n_c),
                  method="highs")
    if res.status != 0:
        raise RuntimeError(f"coupled LP failed: {res.message}")
    duals = res.eqlin.marginals[lp["a_eq"].shape[0]:]
    theta = np.zeros((h, feats.shape[2]))
    for (steps, k), y in zip(groups, duals):
        theta[steps, k] = -y / m
    return theta, float(-res.fun / m)


def inner_values(params: Params, scen, mu, theta=None, lags=(1,)):
    """Per path: max over clairvoyant actions of sum_t (r_t - mu shed_t) - z, z = sum_t kappa_t s_t."""
    demand, o, _ = scen
    m, h = demand.shape
    kappa = np.zeros((m, h)) if theta is None else kappa_of(theta, features(params, scen, lags))
    _, _, _, obj = solve_block(params, demand, 1.0 - o, np.full(m, params.energy / 2), mu, kappa)
    return -obj, kappa


def ucl(x, z):
    return float(x.mean() + z * x.std(ddof=1) / np.sqrt(len(x)))


LAGS = tuple(range(1, 13))  # surprises up to 6 hours ahead
BLOCK = 12                  # penalty weights shared within 6-hour blocks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0,
                        help="0 reproduces the reported results; other seeds draw new paths")
    parser.add_argument("--variant", default="base", choices=sorted(VARIANTS))
    parser.add_argument("--train", type=int, default=None, help="training paths")
    parser.add_argument("--test", type=int, default=None, help="test paths")
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    mode = "quick" if args.quick else "full"
    default_run = args.seed == 0 and args.variant == "base"
    tag = args.tag or (mode if default_run else f"{mode}_{args.variant}_seed{args.seed}")
    params = Params(**VARIANTS[args.variant])
    m_train, m_test = (60, 150) if args.quick else (200, 400)
    m_train, m_test = args.train or m_train, args.test or m_test
    seeds = (1, 2) if args.seed == 0 else ([args.seed, 1], [args.seed, 2])
    train, test = sample(params, m_train, seeds[0]), sample(params, m_test, seeds[1])
    mu_grid = ((0.3, 1.0, 3.0) if args.quick
               else (0.1, 0.3, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0))
    # Bonferroni over the multiplier grid and the two bounds (oracle and penalized).
    z_conf = norm.ppf(1 - 0.05 / (2 * len(mu_grid)))
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    specs = [("rule", 0.0), ("rule", 10.0), ("rule", 20.0), ("plan", 1.0), ("plan", 10.0),
             ("mpc", 0.6), ("mpc", 2.0), ("mpc", 10.0),
             ("dp", 0.3), ("dp", 0.6), ("dp", 1.0), ("dp", 3.0), ("dp", 8.0)]
    if args.quick:
        specs = [("rule", 10.0), ("mpc", 2.0), ("dp", 1.0)]
    runs = []
    for name, knob in specs:
        reward, shed, path = run_policy(params, test, name, knob)
        runs.append(dict(policy=name, knob=knob, reward=reward, shed=shed, path=path))
        print(f"policy {name} {knob}: J {reward.mean():.2f} EUE {shed.mean():.2f}", flush=True)

    fits, paired = [], {(r["policy"], r["knob"]): [] for r in runs}
    for mu in mu_grid:
        theta, fitted = fit_penalty(params, train, mu, block=BLOCK, lags=LAGS)
        train_orc, _ = inner_values(params, train, mu)
        pen, kappa = inner_values(params, test, mu, theta, LAGS)
        orc, _ = inner_values(params, test, mu)
        se = lambda x: float(x.std(ddof=1) / np.sqrt(len(x)))
        fits.append(dict(mu=mu, train_oracle=float(train_orc.mean()), in_sample=fitted,
                         value=float(pen.mean()), se=se(pen), ucl=ucl(pen, z_conf),
                         value_oracle=float(orc.mean()), se_oracle=se(orc),
                         ucl_oracle=ucl(orc, z_conf), theta_abs_max=float(np.abs(theta).max())))
        print("bound", fits[-1], flush=True)
        for r in runs:
            lag = r["reward"] - mu * r["shed"]
            gap = pen - (lag - (kappa * r["path"]).sum(axis=1))
            gap_oracle = orc - lag
            paired[(r["policy"], r["knob"])].append(dict(
                mu=mu, gap=float(gap.mean()), gap_ucl=ucl(gap, z_conf), gap_min=float(gap.min()),
                gap_oracle=float(gap_oracle.mean()), gap_oracle_ucl=ucl(gap_oracle, z_conf),
                gap_oracle_min=float(gap_oracle.min())))

    def u_est(d):
        return min(f["mu"] * d + f["value_oracle"] for f in fits)

    def u_ucl(d):
        return min(f["mu"] * d + min(f["ucl"], f["ucl_oracle"]) for f in fits)

    policies = []
    for r in runs:
        rows = paired[(r["policy"], r["knob"])]
        best_o = min(rows, key=lambda x: x["gap_oracle_ucl"])
        best_p = min(rows, key=lambda x: x["gap_ucl"])
        eue = float(r["shed"].mean())
        n = len(r["reward"])
        policies.append(dict(
            policy=r["policy"], knob=r["knob"], J=float(r["reward"].mean()),
            J_se=float(r["reward"].std(ddof=1) / np.sqrt(n)), EUE=eue,
            EUE_se=float(r["shed"].std(ddof=1) / np.sqrt(n)),
            gap_oracle=best_o["gap_oracle"], gap_oracle_ucl=best_o["gap_oracle_ucl"],
            gap_mu=best_o["mu"], gap_penalized_ucl=best_p["gap_ucl"],
            min_pathwise=min(min(x["gap_min"], x["gap_oracle_min"]) for x in rows),
            U_ucl=u_ucl(eue)))
        policies[-1]["bound_holds"] = bool(policies[-1]["J"] <= policies[-1]["U_ucl"])
    d_grid = sorted({p["EUE"] for p in policies})
    curve = []
    for d in d_grid:
        reach = [p for p in policies if p["EUE"] <= d + 1e-9]
        best = max(reach, key=lambda p: p["J"])
        curve.append(dict(d=d, U=u_est(d), U_ucl=u_ucl(d), achievable=best["J"],
                          achieved_by=f"{best['policy']} {best['knob']}"))
    elapsed = time.time() - started

    lines = [
        f"# E1: certified bound for constrained storage control ({tag})", "",
        f"Variant {args.variant} ({VARIANTS[args.variant] or 'base parameters'}), seed {args.seed}. "
        f"{m_test} test paths, horizon {params.horizon} steps (half-hours). The information penalty "
        f"is fitted on {m_train} independent training paths (lags 1-{max(LAGS)}, weights shared "
        f"in blocks of {BLOCK} steps). Upper confidence limits (UCL) are one-sided 95% with a "
        f"Bonferroni correction over {len(mu_grid)} multipliers x 2 bounds. Run time "
        f"{elapsed:.0f} s.", "",
        "## 1. Policies: value, reliability, certified suboptimality", "",
        "Certified gap = upper bound on $J^\\star(d) - J(\\pi)$ at $d$ = the policy's own EUE, "
        "estimated path by path (clairvoyant Lagrangian value minus the policy's Lagrangian "
        "value), minimized over the multiplier grid. Reported as mean (UCL). Every path-wise "
        "difference must be >= 0 (column 'min path-wise').", "",
        "| policy | knob | J (reward) | EUE (kWh) | certified gap: mean (UCL) | best mu | "
        "penalized gap (UCL) | min path-wise | J <= U(EUE) |",
        "|---|---|---|---|---|---|---|---|---|"]
    for p in policies:
        lines.append(
            f"| {p['policy']} | {p['knob']} | {p['J']:.2f} +/- {p['J_se']:.2f} | "
            f"{p['EUE']:.2f} +/- {p['EUE_se']:.2f} | {p['gap_oracle']:.2f} "
            f"({p['gap_oracle_ucl']:.2f}) | {p['gap_mu']} | {p['gap_penalized_ucl']:.2f} | "
            f"{p['min_pathwise']:.1e} | {'yes' if p['bound_holds'] else 'NO'} |")
    lines += [
        "", "## 2. Sandwich: achievable <= best possible <= certified", "",
        "U(d) = min over mu of (mu d + mean clairvoyant Lagrangian value): the bound on the best "
        "reward any non-anticipative policy can reach with EUE <= d (point estimate and UCL). "
        "Achievable = best tested policy with estimated EUE <= d.", "",
        "| d (kWh) | achievable J | by | U(d) estimate | U(d) UCL | width (estimate) |",
        "|---|---|---|---|---|---|"]
    for c in curve:
        lines.append(f"| {c['d']:.2f} | {c['achievable']:.2f} | {c['achieved_by']} | "
                     f"{c['U']:.2f} | {c['U_ucl']:.2f} | {c['U'] - c['achievable']:.2f} |")
    lines += [
        "", "## 3. Multipliers and the fitted information penalty", "",
        "Train oracle / in-sample = mean clairvoyant value on the training paths without / with the "
        "fitted penalty (the in-sample value is optimistic). Test values are unbiased.", "",
        "| mu | train oracle | in-sample penalized | test penalized +/- se | test oracle +/- se | "
        "max abs theta |", "|---|---|---|---|---|---|"]
    for f in fits:
        lines.append(f"| {f['mu']} | {f['train_oracle']:.2f} | {f['in_sample']:.2f} | "
                     f"{f['value']:.2f} +/- {f['se']:.2f} | {f['value_oracle']:.2f} +/- "
                     f"{f['se_oracle']:.2f} | {f['theta_abs_max']:.3f} |")
    (OUT / f"bound_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"bound_{tag}.json").write_text(
        json.dumps(dict(policies=policies, fits=fits, frontier=curve,
                        paired={f"{k[0]} {k[1]}": v for k, v in paired.items()}), indent=1),
        encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
