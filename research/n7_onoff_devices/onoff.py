"""
N7: on/off appliances (nonconvex prosumers). THEORY.md N7.1-N7.4.

Each household runs one appliance once a day: power p (kWh per interval) for l consecutive
intervals, starting anywhere in its window, with discomfort theta * |start - preferred start| (cu).
Its options are the finite set X_i of appliance load profiles, one per start, so every best
response below is exact (enumeration). The ISO's cost of the aggregate appliance load Q is

    G(Q) = sum_t a/2 (B_t + Q_t)^2,    B = aggregate inflexible base load,

so grad G(Q) = a (B + Q) is the price and L_G = a. Scaling a = abar / N keeps prices O(1) as N grows.

Gaps are reported against the certified lower bound d(lambda_hat) <= W_hull* <= W* (THEORY.md N7.1(e)),
so every gap below over-states the true optimality gap.
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

RESULTS = Path(__file__).resolve().parent / "results"
TIE = 1e-6          # tolerance for "tied at lambda_hat" (lambda_hat comes from an interior-point solve)


# ------------------------------------------------------------------ instances
@dataclass
class Instance:
    opts: np.ndarray     # [N, J, T] option profiles (kWh per interval); padded rows are zero
    cost: np.ndarray     # [N, J] discomfort (cu); +inf on padded rows
    base: np.ndarray     # [T] aggregate base load B (kWh per interval)
    a: float             # curvature of G (cu/kWh^2) = L_G
    tou: np.ndarray      # [T] status-quo uniform price (cu/kWh)
    types: np.ndarray    # [N] type id (identical households share one)

    @property
    def n(self) -> int:
        return self.cost.shape[0]

    @property
    def t(self) -> int:
        return self.opts.shape[2]


def make_instance(n: int, seed: int = 0, types: int | None = None, t: int = 24,
                  abar: float = 0.2) -> Instance:
    """``types`` = number of distinct household types (None: every household distinct)."""
    rng = np.random.default_rng(seed)
    k = n if types is None else types
    hours = np.arange(t)
    specs = []
    for _ in range(k):
        p = rng.uniform(1.0, 3.0)
        length = int(rng.integers(1, 4))
        t0 = int(rng.integers(0, t - length + 1))
        lo = max(0, t0 - int(rng.integers(2, 9)))
        hi = min(t - length, t0 + int(rng.integers(2, 9)))
        theta = rng.uniform(0.02, 0.1)
        specs.append((p, length, t0, lo, hi, theta))
    j_max = max(s[4] - s[3] + 1 for s in specs)
    type_of = np.arange(n) % k
    opts = np.zeros((n, j_max, t))
    cost = np.full((n, j_max), np.inf)
    for i in range(n):
        p, length, t0, lo, hi, theta = specs[type_of[i]]
        for j, s in enumerate(range(lo, hi + 1)):
            opts[i, j, s:s + length] = p
            cost[i, j] = theta * abs(s - t0)
    shape = 0.6 + 0.6 * np.exp(-((hours - 19) / 3.0) ** 2) + 0.3 * np.exp(-((hours - 8) / 2.0) ** 2)
    base = (shape[None, :] * rng.uniform(0.7, 1.3, (n, 1))).sum(0)
    tou = np.where(hours < 7, 0.15, np.where((hours >= 17) & (hours < 21), 0.40, 0.25))
    return Instance(opts, cost, base, abar / n, tou, type_of)


def two_slot(kinds: np.ndarray, b: float, a: float) -> Instance:
    """T = 2, one unit-energy run in slot 1 or 2. kinds[i] = 0: indifferent (f = 0);
    1: prefers slot 1 (slot 2 costs b); 2: prefers slot 2 (slot 1 costs b)."""
    n = kinds.size
    opts = np.zeros((n, 2, 2))
    opts[:, 0, 0] = opts[:, 1, 1] = 1.0
    cost = np.zeros((n, 2))
    cost[kinds == 1, 1] = b
    cost[kinds == 2, 0] = b
    return Instance(opts, cost, np.zeros(2), a, np.array([0.0, 0.1]), kinds.copy())


def herd_instance(n: int, a: float = 1.0) -> Instance:
    """N7.3(a)-(b): identical indifferent households."""
    return two_slot(np.zeros(n, int), 0.0, a)


def pair_instance(n: int, a: float = 1.0, b: float = 0.9) -> tuple:
    """N7.3(c): half prefer slot 1, half slot 2; start with everyone at its worse slot."""
    kinds = np.where(np.arange(n) < n // 2, 1, 2)
    start = np.where(kinds == 1, 1, 0)
    return two_slot(kinds, b * a, a), start


# ------------------------------------------------------------------ evaluation
def positions(inst: Instance, choice: np.ndarray) -> np.ndarray:
    return inst.opts[np.arange(inst.n), choice]


def social_cost(inst: Instance, choice: np.ndarray) -> float:
    q = positions(inst, choice)
    agg = q.sum(0)
    return float(inst.cost[np.arange(inst.n), choice].sum()
                 + 0.5 * inst.a * ((inst.base + agg) ** 2).sum())


def price(inst: Instance, agg: np.ndarray) -> np.ndarray:
    return inst.a * (inst.base + agg)


def conjugate(inst: Instance, lam: np.ndarray) -> float:
    """G*(lambda) = ||lambda||^2 / (2a) - lambda' B."""
    return float(lam @ lam / (2 * inst.a) - lam @ inst.base)


def tilted(inst: Instance, lam: np.ndarray) -> np.ndarray:
    """f_ij + lambda' s_ij, [N, J] (inf on padded rows)."""
    return inst.cost + inst.opts @ lam


def dual(inst: Instance, lam: np.ndarray) -> float:
    """d(lambda) = sum_i m_i(lambda) - G*(lambda) <= W_hull* <= W* (N7.1(e))."""
    return float(tilted(inst, lam).min(1).sum() - conjugate(inst, lam))


def regrets(inst: Instance, choice: np.ndarray, lam: np.ndarray) -> np.ndarray:
    """e_i(lambda) = f_i(q_i) + lambda' q_i - m_i(lambda)."""
    tc = tilted(inst, lam)
    return tc[np.arange(inst.n), choice] - tc.min(1)


def diameters(inst: Instance, mask: np.ndarray | None = None) -> np.ndarray:
    """Diameter of each household's option set (restricted to ``mask`` if given), kWh."""
    out = np.zeros(inst.n)
    for i in range(inst.n):
        ok = np.isfinite(inst.cost[i]) if mask is None else mask[i]
        s = inst.opts[i, ok]
        if len(s) > 1:
            d2 = ((s[:, None, :] - s[None, :, :]) ** 2).sum(-1)
            out[i] = np.sqrt(d2.max())
    return out


def best_response(inst: Instance, lam: np.ndarray, c: float = 0.0, ref: np.ndarray | None = None,
                  tie: str = "first", current: np.ndarray | None = None, rng=None,
                  tol: float = 1e-9) -> np.ndarray:
    """Exact best responses to the bill lambda'q + c/2 ||q - ref_i||^2 (+ fixed charge).

    tie: 'first' (earliest start among ties), 'random' (uniform among ties), 'stay' (keep
    ``current`` if it is tied, else earliest)."""
    score = tilted(inst, lam)
    if c > 0:
        score = score + 0.5 * c * ((inst.opts - ref[:, None, :]) ** 2).sum(-1)
    best = score.min(1, keepdims=True)
    tied = score <= best + tol * (1 + np.abs(best))
    if tie == "first":
        return tied.argmax(1)
    if tie == "random":
        u = rng.random(tied.shape) * tied
        return u.argmax(1)
    keep = tied[np.arange(inst.n), current]
    return np.where(keep, current, tied.argmax(1))


# ------------------------------------------------------------------ hull problem (N7.2)
@dataclass
class Hull:
    weights: np.ndarray      # [N, J] vertex hull optimum (at most T fractional households)
    agg: np.ndarray          # Q_hat
    lam: np.ndarray          # lambda_hat = grad G(Q_hat)
    lower: float             # d(lambda_hat), certified lower bound on W*
    value: float             # hull objective at the vertex (should equal `lower` up to solver tol)
    fractional: np.ndarray   # households with more than one positive weight
    tied: np.ndarray         # [N, J] options tied at lambda_hat


def solve_hull(inst: Instance) -> Hull:
    import clarabel

    n, t = inst.n, inst.t
    ii, jj = np.nonzero(np.isfinite(inst.cost))
    nv = ii.size
    s = inst.opts[ii, jj]                                  # [nv, T]
    p_mat = sparse.diags(np.concatenate([np.zeros(nv), np.full(t, inst.a)]), format="csc")
    q_vec = np.concatenate([inst.cost[ii, jj], inst.a * inst.base])
    a_simplex = sparse.csc_matrix((np.ones(nv), (ii, np.arange(nv))), shape=(n, nv + t))
    a_agg = sparse.hstack([-sparse.csc_matrix(s.T), sparse.identity(t)])
    a_nn = sparse.hstack([-sparse.identity(nv), sparse.csc_matrix((nv, t))])
    a_mat = sparse.vstack([a_simplex, a_agg, a_nn], format="csc")
    b_vec = np.concatenate([np.ones(n), np.zeros(t), np.zeros(nv)])
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = 1e-10
    settings.tol_feas = 1e-10
    sol = clarabel.DefaultSolver(p_mat, q_vec, a_mat, b_vec,
                                 [clarabel.ZeroConeT(n + t), clarabel.NonnegativeConeT(nv)],
                                 settings).solve()
    w = np.clip(np.asarray(sol.x)[:nv], 0.0, None)
    w /= np.bincount(ii, w, minlength=n)[ii]
    agg = s.T @ w
    # Vertex of {w >= 0 : simplex rows, sum w s = Q_hat} minimizing sum w f (N7.2(a)).
    a_eq = sparse.vstack([sparse.csr_matrix((np.ones(nv), (ii, np.arange(nv))), shape=(n, nv)),
                          sparse.csr_matrix(s.T)])
    lp = linprog(inst.cost[ii, jj], A_eq=a_eq, b_eq=np.concatenate([np.ones(n), agg]),
                 bounds=(0, None), method="highs-ds", options={"presolve": False})
    if lp.status != 0:
        raise RuntimeError(f"vertex LP failed: {lp.message}")
    wv = np.zeros_like(inst.cost)
    wv[ii, jj] = np.where(lp.x > 1e-9, lp.x, 0.0)
    wv /= wv.sum(1, keepdims=True)
    lam = price(inst, agg)
    value = float((np.where(wv > 0, inst.cost, 0) * wv).sum()
                  + 0.5 * inst.a * ((inst.base + agg) ** 2).sum())
    tc = tilted(inst, lam)
    # Options with positive weight are tied exactly (Step 0); add them, since the interior-point
    # lambda_hat is only accurate to about sqrt(solver tolerance).
    tied = (tc <= tc.min(1, keepdims=True) + TIE) | (wv > 0)
    return Hull(wv, agg, lam, dual(inst, lam), value,
                np.flatnonzero((wv > 0).sum(1) > 1), tied)


def rounding_variance(inst: Instance, hull: Hull) -> float:
    """sum over fractional households of V_i = sum_j w_ij ||s_ij - z_i||^2 (kWh^2)."""
    tot = 0.0
    for i in hull.fractional:
        w = hull.weights[i]
        z = w @ inst.opts[i]
        tot += float((w * ((inst.opts[i] - z) ** 2).sum(-1)).sum())
    return tot


def sf_round(inst: Instance, weights: np.ndarray, rng, draws: int) -> np.ndarray:
    """Independent rounding of each household by its weights; [draws, N] choices."""
    cum = np.cumsum(weights, 1)
    u = rng.random((draws, inst.n, 1))
    return np.minimum((u > cum[None]).sum(-1), weights.shape[1] - 1)


def model_free_weights(inst: Instance, lam: np.ndarray, rng, queries: int = 64,
                       eps: float = 1e-4) -> tuple:
    """N7.4: tie sets revealed by best responses to lambda + eps v; weights from a vertex LP.

    Uses only best responses to linear prices and the ISO's own G. Returns (weights, residual,
    revealed-point counts)."""
    seen = np.zeros(inst.cost.shape, bool)
    seen[np.arange(inst.n), best_response(inst, lam)] = True
    scale = np.abs(lam).mean()
    for _ in range(queries):
        v = rng.standard_normal(inst.t)
        seen[np.arange(inst.n), best_response(inst, lam + eps * scale * v / np.linalg.norm(v))] = True
    ii, jj = np.nonzero(seen)
    nv, n, t = ii.size, inst.n, inst.t
    target = lam / inst.a - inst.base                     # Q_hat = (grad G)^{-1}(lambda_hat)
    s = inst.opts[ii, jj]
    a_eq = sparse.vstack([
        sparse.hstack([sparse.csr_matrix((np.ones(nv), (ii, np.arange(nv))), shape=(n, nv)),
                       sparse.csr_matrix((n, 2 * t))]),
        sparse.hstack([sparse.csr_matrix(s.T), sparse.identity(t), -sparse.identity(t)])])
    obj = np.concatenate([np.zeros(nv), np.ones(2 * t)])
    lp = linprog(obj, A_eq=a_eq, b_eq=np.concatenate([np.ones(n), target]), bounds=(0, None),
                 method="highs-ds", options={"presolve": False})
    w = np.zeros(inst.cost.shape)
    w[ii, jj] = np.where(lp.x[:nv] > 1e-9, lp.x[:nv], 0.0)
    w /= w.sum(1, keepdims=True)
    return w, float(lp.x[nv:].sum()), seen.sum(1)


# ------------------------------------------------------------------ perturbation route (N7.3(d))
PERTURB = 1e-3      # tilt size relative to the mean hull price: well above the tie tolerance TIE
HERD_PERTURB = 1e-2 # on the herd worst case (see worst_cases)


def perturbation_route(inst: Instance, hull: Hull, rng, rel: float = PERTURB) -> dict:
    """N7.3(d), perturbation route: household i is billed the linear personal price
    lambda_delta + delta_i, with delta_i ~ N(0, (rel * mean|lambda_hat|)^2 I) and lambda_delta the hull
    price of the tilted problem (costs f_i(s) + delta_i' s). Common tie-break ('first').

    Also returns the control 'tilts at the untilted price' (lambda_hat + delta_i), which N7.3 says
    reduces to coin flips on exact ties. Gaps are against the untilted certified bound hull.lower."""
    delta = rel * np.abs(hull.lam).mean() * rng.standard_normal((inst.n, inst.t))
    shift = np.einsum("njt,nt->nj", inst.opts, delta)
    tilt = Instance(inst.opts, inst.cost + shift, inst.base, inst.a, inst.tou, inst.types)
    hull_d = solve_hull(tilt)
    choice = best_response(tilt, hull_d.lam, tol=TIE)          # = response to lambda_delta + delta_i
    control = best_response(tilt, hull.lam, tol=TIE)          # = response to lambda_hat + delta_i
    # Tie sets at lambda_delta, at the best response's own tolerance, plus the hull's support.
    tc = tilted(tilt, hull_d.lam)
    best = tc.min(1, keepdims=True)
    tie_mask = (tc <= best + TIE * (1 + np.abs(best))) | (hull_d.weights > 0)
    tied = tie_mask.sum(1) > 1
    d_tie = diameters(tilt, tie_mask)
    bound_tilted = 0.5 * inst.a * float(d_tie[tied].sum()) ** 2 + (hull_d.value - hull_d.lower)
    # W(q) - W_hull* <= [W_delta(q) - W_delta_hull*] + sum_i delta_i'(z_i - q_i), z_i = untilted hull mean.
    z = np.einsum("nj,njt->nt", hull.weights, inst.opts)
    tilt_realized = float((delta * (z - positions(inst, choice))).sum())
    tilt_worst = float((np.linalg.norm(delta, axis=1) * diameters(inst)).sum())
    return {
        "gap": social_cost(inst, choice) - hull.lower,
        "control_gap": social_cost(inst, control) - hull.lower,
        "tied": int(tied.sum()),
        "tilted_gap": social_cost(tilt, choice) - hull_d.lower,
        "bound_tilted": bound_tilted,                         # N7.3(d) on the tilted problem
        "bound": bound_tilted + tilt_realized + (hull.value - hull.lower),
        "tilt_realized": tilt_realized,
        "tilt_worst": tilt_worst,                             # sum ||delta_i|| D_i >= |tilt_realized|
    }


# ------------------------------------------------------------------ lagged-price rounds (N7.1, N7.3)
@dataclass
class Trace:
    mode: str
    c: float
    social: list = field(default_factory=list)       # W after each round (sync) / sweep (async)
    profit: list = field(default_factory=list)       # cumulative ISO profit change vs status quo
    min_gain: float = np.inf                        # smallest household gain in any round
    min_step_profit: float = np.inf                 # smallest per-round ISO profit change
    identity_error: float = 0.0                     # |dPi - (c/2 sum ||dq||^2 - D_G)|
    w_increase: float = -np.inf                     # largest per-round increase of W (<= 0 expected)
    rounds: int = 0
    converged: bool = False
    choice: np.ndarray | None = None


def run_rounds(inst: Instance, start: np.ndarray, bill0: np.ndarray, c: float, mode: str,
               max_rounds: int = 200) -> Trace:
    """Bill-neutral rounds with lagged prices lambda^k = grad G(Q^{k-1}) and reference q^{k-1}.

    mode 'sync': everyone re-optimizes each round; 'async': one household per round, round robin
    (``max_rounds`` counts sweeps). Households keep their option when tied (N7.1)."""
    tr = Trace(mode, c)
    choice = start.copy()
    q = positions(inst, choice)
    agg = q.sum(0)
    bill = bill0.copy()
    f = inst.cost[np.arange(inst.n), choice].copy()
    w_prev = social_cost(inst, choice)
    profit = 0.0
    tr.social.append(w_prev)
    tr.profit.append(0.0)

    def step(members):
        nonlocal agg, profit
        lam = price(inst, agg)
        sub = members
        score = (inst.cost[sub] + inst.opts[sub] @ lam
                 + 0.5 * c * ((inst.opts[sub] - q[sub][:, None, :]) ** 2).sum(-1))
        best = score.min(1, keepdims=True)
        tied = score <= best + 1e-12 * (1 + np.abs(best))
        cur = choice[sub]
        new = np.where(tied[np.arange(len(sub)), cur], cur, tied.argmax(1))
        dq = inst.opts[sub, new] - q[sub]
        moved = np.any(dq != 0, 1)
        if not moved.any():
            return False
        f_new = inst.cost[sub, new]
        bill_new = bill[sub] + dq @ lam + 0.5 * c * (dq ** 2).sum(1)
        gain = (f[sub] + bill[sub]) - (f_new + bill_new)
        d_agg = dq.sum(0)
        g_old = 0.5 * inst.a * ((inst.base + agg) ** 2).sum()
        g_new = 0.5 * inst.a * ((inst.base + agg + d_agg) ** 2).sum()
        d_profit = (bill_new - bill[sub]).sum() - (g_new - g_old)
        predicted = 0.5 * c * (dq ** 2).sum() - 0.5 * inst.a * (d_agg ** 2).sum()
        tr.identity_error = max(tr.identity_error, abs(d_profit - predicted))
        tr.min_gain = min(tr.min_gain, float(gain.min()))
        tr.min_step_profit = min(tr.min_step_profit, float(d_profit))
        choice[sub], f[sub], bill[sub] = new, f_new, bill_new
        q[sub] += dq
        agg = agg + d_agg
        profit += d_profit
        return True

    everyone = np.arange(inst.n)
    for _ in range(max_rounds):
        if mode == "sync":
            moved = step(everyone)
        else:
            moved = False
            for i in range(inst.n):
                moved |= step(np.array([i]))
        tr.rounds += 1
        w_now = social_cost(inst, choice)
        tr.w_increase = max(tr.w_increase, w_now - w_prev)
        w_prev = w_now
        tr.social.append(w_now)
        tr.profit.append(profit)
        if not moved:
            tr.converged = True
            break
    tr.choice = choice
    return tr


# ------------------------------------------------------------------ one instance, every mechanism
def evaluate(inst: Instance, seed: int = 0, draws: int = 400) -> dict:
    rng = np.random.default_rng(seed + 12345)
    hull = solve_hull(inst)
    lb = hull.lower
    t, n, a = inst.t, inst.n, inst.a
    out = {"n": n, "t": t, "types": int(inst.types.max() + 1), "a": a, "lower": lb,
           "hull_value": hull.value, "fractional": int(hull.fractional.size),
           "tied_households": int((hull.tied.sum(1) > 1).sum())}

    # Status quo: uniform TOU, earliest start among ties.
    sq = best_response(inst, inst.tou)
    out["status_quo"] = social_cost(inst, sq) - lb

    # Uniform lambda_hat: common deterministic tie-break, and independent random tie-break.
    out["uniform_first"] = social_cost(inst, best_response(inst, hull.lam, tol=TIE)) - lb
    rand = [social_cost(inst, best_response(inst, hull.lam, tie="random", rng=rng, tol=TIE))
            for _ in range(draws // 4)]
    out["uniform_random"] = float(np.mean(rand)) - lb

    # Personal references at the Shapley-Folkman point (N7.2).
    var = rounding_variance(inst, hull)
    draws_sf = sf_round(inst, hull.weights, rng, draws)
    vals = np.array([social_cost(inst, ch) for ch in draws_sf])
    out["sf_mean"] = float(vals.mean()) - lb
    out["sf_mean_se"] = float(vals.std(ddof=1) / np.sqrt(draws))
    out["sf_best"] = float(vals.min()) - lb
    out["sf_predicted"] = 0.5 * a * var + (hull.value - lb)
    d_tie = diameters(inst, hull.tied)
    out["sf_bound"] = 0.25 * a * t * float(d_tie.max() ** 2) + (hull.value - lb)
    best_draw = draws_sf[int(vals.argmin())]
    q_sf = positions(inst, best_draw)
    c_impl = a
    impl = best_response(inst, hull.lam, c=c_impl, ref=q_sf, tie="first", tol=0.0)
    out["implemented_exactly"] = bool(np.array_equal(impl, best_draw))
    q0 = positions(inst, sq)
    bill0 = q0 @ inst.tou
    k_fixed = bill0 - q0 @ hull.lam - 0.5 * c_impl * ((q0 - q_sf) ** 2).sum(1)
    bill_new = q_sf @ hull.lam + k_fixed
    f0 = inst.cost[np.arange(n), sq]
    f_new = inst.cost[np.arange(n), best_draw]
    out["sf_min_gain"] = float(((f0 + bill0) - (f_new + bill_new)).min())
    g = lambda agg: 0.5 * a * ((inst.base + agg) ** 2).sum()
    d_profit = (bill_new - bill0).sum() - (g(q_sf.sum(0)) - g(q0.sum(0)))
    breg = lambda x: g(x) - g(hull.agg) - hull.lam @ (x - hull.agg)
    predicted = breg(q0.sum(0)) - breg(q_sf.sum(0)) - 0.5 * c_impl * ((q0 - q_sf) ** 2).sum()
    out["sf_profit"] = float(d_profit)
    out["sf_profit_identity_error"] = float(abs(d_profit - predicted))

    # Model-free construction of the weights (N7.4).
    w_mf, resid, revealed = model_free_weights(inst, hull.lam, rng)
    out["mf_residual"] = resid
    out["mf_fractional"] = int(((w_mf > 0).sum(1) > 1).sum())
    vals_mf = np.array([social_cost(inst, ch) for ch in sf_round(inst, w_mf, rng, draws)])
    out["mf_mean"] = float(vals_mf.mean()) - lb

    # Perturbation route (N7.3(d)): random personal tilts, hull price of the tilted problem.
    out["perturbed"] = perturbation_route(inst, hull, np.random.default_rng(seed + 999))

    # Lagged-price rounds from the status quo (N7.1, N7.3).
    diam = diameters(inst)
    for name, c, mode in (("sync_safe", n * a, "sync"), ("async_safe", a, "async"),
                          ("sync_unsafe", a, "sync")):
        tr = run_rounds(inst, sq, bill0, c, mode)
        lam_end = price(inst, positions(inst, tr.choice).sum(0))
        reg = regrets(inst, tr.choice, lam_end)
        w_end = social_cost(inst, tr.choice)
        out[name] = {
            "gap": w_end - lb, "rounds": tr.rounds, "converged": tr.converged,
            "min_gain": tr.min_gain if np.isfinite(tr.min_gain) else 0.0,
            "min_step_profit": tr.min_step_profit if np.isfinite(tr.min_step_profit) else 0.0,
            "min_cum_profit": float(min(tr.profit)), "identity_error": tr.identity_error,
            "w_increase": tr.w_increase,
            "regret_sum": float(reg.sum()),
            "regret_identity_error": abs((w_end - dual(inst, lam_end)) - float(reg.sum())),
            "fixed_point_bound": 0.5 * c * float((diam ** 2).sum()),
        }
    return out


def worst_cases(sizes=(10, 100, 1000)) -> list:
    """Gaps (in units of L_G kWh^2, a = 1) on the N7.3 instances."""
    rows = []
    for n in sizes:
        herd = herd_instance(n)
        hull = solve_hull(herd)
        same = social_cost(herd, best_response(herd, hull.lam, tol=TIE)) - hull.lower
        rng = np.random.default_rng(n)
        rand = np.mean([social_cost(herd, best_response(herd, hull.lam, tie="random", rng=rng, tol=TIE))
                        for _ in range(2000)]) - hull.lower
        sq = best_response(herd, herd.tou)
        bill0 = positions(herd, sq) @ herd.tou
        sync = run_rounds(herd, sq, bill0, n * herd.a, "sync")
        asyn = run_rounds(herd, sq, bill0, herd.a, "async")
        sf = np.mean([social_cost(herd, ch) for ch in sf_round(herd, hull.weights, rng, 400)]) - hull.lower
        # Herd prices grow like N (a = 1), so tilts of 1e-3 x price fall within the relative tie
        # tolerance at N = 1000; 1e-2 separates them, and costs nothing here (every f_i = 0).
        pert = [perturbation_route(herd, hull, rng, HERD_PERTURB) for _ in range(100)]
        pair, start = pair_instance(n)
        hull_p = solve_hull(pair)
        bill0p = positions(pair, start) @ np.array([0.25, 0.25])
        asyn_p = run_rounds(pair, start, bill0p, pair.a, "async")
        sync_p = run_rounds(pair, start, bill0p, n * pair.a, "sync")
        sf_p = np.mean([social_cost(pair, ch) for ch in sf_round(pair, hull_p.weights, rng, 50)]) - hull_p.lower
        rows.append({
            "n": n,
            "herd_uniform_same": same, "herd_uniform_random": float(rand),
            "herd_sync_safe": social_cost(herd, sync.choice) - hull.lower,
            "herd_async_safe": social_cost(herd, asyn.choice) - hull.lower,
            "herd_sf": float(sf),
            "herd_perturbed": float(np.mean([p["gap"] for p in pert])),
            "herd_perturbed_max": float(max(p["gap"] for p in pert)),
            "herd_tilt_control": float(np.mean([p["control_gap"] for p in pert])),
            "herd_perturbed_tied": int(max(p["tied"] for p in pert)),
            "herd_perturbed_ok": bool(all(p["gap"] <= p["bound"] + 1e-7 for p in pert)),
            "pair_async_safe": social_cost(pair, asyn_p.choice) - hull_p.lower,
            "pair_sync_safe": social_cost(pair, sync_p.choice) - hull_p.lower,
            "pair_sf": float(sf_p),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--sizes", default="25,50,100,200,400")
    ap.add_argument("--types", default="all,5")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.sizes = "0", "25,100"
    t0 = time.time()
    rows = []
    for k in args.types.split(","):
        for n in [int(x) for x in args.sizes.split(",")]:
            for seed in [int(x) for x in args.seeds.split(",")]:
                inst = make_instance(n, seed, None if k == "all" else int(k))
                res = evaluate(inst, seed)
                res.update(seed=seed, type_setting=k)
                rows.append(res)
                print(json.dumps({**{x: res[x] for x in ("type_setting", "n", "seed", "fractional",
                                                         "status_quo", "uniform_first", "sf_mean")},
                                  "perturbed": res["perturbed"]["gap"]}), flush=True)
    worst = worst_cases((10, 100) if args.quick else (10, 100, 1000))
    RESULTS.mkdir(exist_ok=True)
    tag = args.tag or ("quick" if args.quick else "seeds" + args.seeds.replace(",", ""))
    (RESULTS / f"onoff_{tag}.json").write_text(json.dumps({"random": rows, "worst": worst}, default=float))
    text = report(rows, worst, time.time() - t0)
    (RESULTS / f"onoff_{tag}.md").write_text(text)
    print(text)


def report(rows: list, worst: list, seconds: float) -> str:
    def mean(sel, key, sub=None):
        return float(np.mean([r[key][sub] if sub else r[key] for r in sel]))

    groups = {}
    for r in rows:
        groups.setdefault((r["type_setting"], r["n"]), []).append(r)
    label = lambda k: "all distinct" if k == "all" else f"{k} types"
    lines = [
        "# N7 on/off appliances\n",
        "Random instances: T = 24 intervals, one appliance per household (1-3 kWh per interval, 1-3 "
        "intervals, start window 4-17 intervals), G(Q) = a/2 ||B + Q||^2 with a = 0.2 / N, so L_G = a "
        f"and prices stay O(1). {len(set(r['seed'] for r in rows))} seeds per cell; means shown.\n",
        "Every gap is W minus the certified lower bound d(lambda_hat) <= W_hull* <= W*, in cu summed over "
        "households, so it over-states the true gap.\n",
        "## A. One-shot designs at the hull price lambda_hat\n",
        "| households | N | fractional households / T | households tied at lambda_hat | status quo (TOU) "
        "| uniform lambda_hat, common tie-break | uniform lambda_hat, random tie-break "
        "| personal reference (SF), mean | SF, best of 400 | N7.2 prediction a/2 sum V | N7.2 bound a T D^2/4 "
        "| model-free SF (N7.4), mean |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (k, n), sel in groups.items():
        lines.append(
            f"| {label(k)} | {n} | {mean(sel, 'fractional'):.1f} / 24 | {mean(sel, 'tied_households'):.1f} "
            f"| {mean(sel, 'status_quo'):.3f} | {mean(sel, 'uniform_first'):.3f} "
            f"| {mean(sel, 'uniform_random'):.3f} | {mean(sel, 'sf_mean'):.4f} | {mean(sel, 'sf_best'):.4f} "
            f"| {mean(sel, 'sf_predicted'):.4f} | {mean(sel, 'sf_bound'):.3f} | {mean(sel, 'mf_mean'):.4f} |")
    lines += [
        f"\n## A2. Perturbation route (N7.3(d)): personal random tilts of size {PERTURB:g} x mean price, "
        "then the hull price of the tilted problem\n",
        "| households | N | uniform lambda_hat, common tie-break | tilts at lambda_hat (control) "
        "| perturbed: gap | perturbed: households tied / T | perturbed: N7.3(d) bound (realized tilt term) "
        "| personal reference (SF), mean |",
        "|---|---|---|---|---|---|---|---|"]
    for (k, n), sel in groups.items():
        lines.append(
            f"| {label(k)} | {n} | {mean(sel, 'uniform_first'):.3f} | {mean(sel, 'perturbed', 'control_gap'):.3f} "
            f"| {mean(sel, 'perturbed', 'gap'):.4f} | {mean(sel, 'perturbed', 'tied'):.1f} / 24 "
            f"| {mean(sel, 'perturbed', 'bound'):.3f} | {mean(sel, 'sf_mean'):.4f} |")
    lines += [
        "\n## B. Lagged-price rounds from the status quo (model-free)\n",
        "| households | N | sync, c = N L_G: gap (rounds) | async, c = L_G: gap (sweeps) | async regret "
        "certificate sum e_i | async bound c/2 sum D_i^2 | sync, c = L_G (not profit-safe): gap, lowest "
        "per-round ISO profit |",
        "|---|---|---|---|---|---|---|"]
    for (k, n), sel in groups.items():
        lines.append(
            f"| {label(k)} | {n} | {mean(sel, 'sync_safe', 'gap'):.3f} ({mean(sel, 'sync_safe', 'rounds'):.0f}) "
            f"| {mean(sel, 'async_safe', 'gap'):.4f} ({mean(sel, 'async_safe', 'rounds'):.0f}) "
            f"| {mean(sel, 'async_safe', 'regret_sum'):.4f} | {mean(sel, 'async_safe', 'fixed_point_bound'):.2f} "
            f"| {mean(sel, 'sync_unsafe', 'gap'):.3f}, {min(r['sync_unsafe']['min_step_profit'] for r in sel):.2f} |")
    lines += [
        "\n## C. The N7.3 worst cases (a = 1, gaps in units of L_G kWh^2)\n",
        "Herd: identical indifferent households, T = 2. Pairs: half prefer slot 1, half slot 2 "
        "(b = 0.9 L_G), everyone starting at its worse slot.\n",
        "| N | herd: uniform, common tie-break | herd: uniform, random tie-break | herd: sync c = N L_G "
        "| herd: async c = L_G | herd: SF | herd: tilts at lambda_hat (control, mean of 100) "
        f"| herd: perturbed (tilts {HERD_PERTURB:g}), mean (max) of 100 | pairs: async c = L_G | pairs: sync c = N L_G | pairs: SF |",
        "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in worst:
        lines.append(
            f"| {r['n']} | {r['herd_uniform_same']:.1f} | {r['herd_uniform_random']:.2f} "
            f"| {r['herd_sync_safe']:.1f} | {r['herd_async_safe']:.2f} | {r['herd_sf']:.2f} "
            f"| {r['herd_tilt_control']:.1f} | {r['herd_perturbed']:.2f} ({r['herd_perturbed_max']:.0f}) "
            f"| {r['pair_async_safe']:.1f} | {r['pair_sync_safe']:.1f} | {r['pair_sf']:.2f} |")
    chk = lambda f: all(f(r) for r in rows)
    lines += [
        "\n## Checks over all random instances\n",
        f"- fractional households <= T: {chk(lambda r: r['fractional'] <= r['t'])}",
        f"- SF mean within 4 s.e. of a/2 sum V: "
        f"{chk(lambda r: abs(r['sf_mean'] - r['sf_predicted']) <= 4 * r['sf_mean_se'] + 1e-7)}",
        f"- SF mean <= N7.2 bound: {chk(lambda r: r['sf_mean'] <= r['sf_bound'] + 4 * r['sf_mean_se'])}",
        f"- the personal-reference tariff implements the rounded point exactly: "
        f"{chk(lambda r: r['implemented_exactly'])}",
        f"- smallest household gain under it: {min(r['sf_min_gain'] for r in rows):.2e} cu",
        f"- its ISO profit identity: max error {max(r['sf_profit_identity_error'] for r in rows):.1e}; "
        f"smallest ISO profit change {min(r['sf_profit'] for r in rows):.3f} cu",
        f"- model-free weights: max aggregate residual {max(r['mf_residual'] for r in rows):.1e} kWh; "
        f"fractional <= T: {chk(lambda r: r['mf_fractional'] <= r['t'])}",
        f"- perturbation route: tied households <= T: {chk(lambda r: r['perturbed']['tied'] <= r['t'])} "
        f"(herd: {all(w['herd_perturbed_tied'] <= 2 for w in worst)}); "
        f"tilted gap <= N7.3(d) bound: "
        f"{chk(lambda r: r['perturbed']['tilted_gap'] <= r['perturbed']['bound_tilted'] + 1e-7)}; "
        f"gap <= bound: {chk(lambda r: r['perturbed']['gap'] <= r['perturbed']['bound'] + 1e-7)} "
        f"(herd: {all(w['herd_perturbed_ok'] for w in worst)})",
    ]
    for name in ("sync_safe", "async_safe", "sync_unsafe"):
        lines.append(
            f"- {name}: converged {sum(r[name]['converged'] for r in rows)}/{len(rows)}; "
            f"min household gain {min(r[name]['min_gain'] for r in rows):.1e}; "
            f"min per-round ISO profit {min(r[name]['min_step_profit'] for r in rows):.3g}; "
            f"max per-round increase of W {max(r[name]['w_increase'] for r in rows):.1e}; "
            f"profit identity error {max(r[name]['identity_error'] for r in rows):.1e}; "
            f"regret identity error {max(r[name]['regret_identity_error'] for r in rows):.1e}; "
            f"gap <= regret sum: {chk(lambda r: r[name]['gap'] <= r[name]['regret_sum'] + 1e-7)}; "
            f"at convergence regret sum <= c/2 sum D^2: "
            f"{chk(lambda r: (not r[name]['converged']) or r[name]['regret_sum'] <= r[name]['fixed_point_bound'] + 1e-9)}")
    lines.append(f"\nRun time {seconds:.0f} s.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
