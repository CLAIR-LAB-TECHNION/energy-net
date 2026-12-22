"""
R1: the leader's value under eps-optimal followers (THEORY.md).

Followers are prosumers with a flexible schedule b_i in R^T whose device cost is the
indicator of a polytope (power box lo_i <= b_i <= hi_i and daily energy sum_t b_it = e_i):
convex, closed, proper, and tied under any linear price (a linear program). The leader
(the ISO) pays G(Q), Q = S + sum_i b_i, with S the inflexible load (kWh per interval).

Personal-reference tariff (PRT): bill_i(b) = lam'b + c/2 ||b - r_i||^2 (+ fixed charge),
c > 0, so prosumer i's problem is c-strongly convex and its eps-optimal set
    E_i(eps) = { b feasible : bill_i(b) <= min bill_i + eps }
lies in the ball of radius sqrt(2 eps / c) around the unique best response (THEORY.md,
Lemma 1). Hence the leader's pessimistic value phi_eps = inf_{b_i in E_i(eps)} -G(Q) is
within L N sqrt(2 eps / c) of phi_0, L >= sup ||grad G|| (Proposition 1).

The worst eps-optimal profile maximizes the convex G over a convex set, which is not a
convex program. We therefore compute *feasible* eps-optimal profiles that push every
prosumer in a common direction d (maximize d'b over E_i(eps), an exact second-order cone
program per prosumer, Clarabel). Each gives a lower estimate of the true worst loss; the
bound must hold for every one of them (a falsification test, not a proof).

Uniform price (c = 0): E_i(eps) is a polytope (exact linear programs, HiGHS).

Run:  python -m research.r1_learnable_leader.gap [--quick] [--seed S]
"""

import argparse
import json
import pathlib
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.optimize import linprog

OUT = pathlib.Path(__file__).resolve().parent / "results"


# ----------------------------------------------------------------- the leader's cost
class MeritOrderCost:
    """G(Q) = sum_t G_t(Q_t): merit-order generation cost plus VoLL above total capacity."""

    def __init__(self, capacities, costs, voll):
        order = np.argsort(costs)
        self.caps = np.asarray(capacities, float)[order]
        self.costs = np.asarray(costs, float)[order]
        self.voll = float(voll)
        self.cum = np.concatenate([[0.0], np.cumsum(self.caps)])

    def value(self, q):
        q = np.asarray(q, float)
        served = np.clip(q[..., None] - self.cum[:-1], 0.0, self.caps)
        return float((served @ self.costs).sum() + self.voll * np.maximum(q - self.cum[-1], 0).sum())

    def grad(self, q):
        """Right slope in every interval (a subgradient)."""
        q = np.asarray(q, float)
        idx = np.searchsorted(self.cum[1:], q, side="right")
        slopes = np.concatenate([self.costs, [self.voll]])
        return np.where(q < 0, 0.0, slopes[np.minimum(idx, len(self.costs))])

    def lipschitz(self, t_steps, region=None):
        """L >= sup ||grad G||_2 on Q >= 0: every slope lies in [0, VoLL] (VoLL >= costs)."""
        return float(np.sqrt(t_steps) * max(self.voll, self.costs.max()))


class QuadraticCost:
    """G(Q) = ||Q||^2 (the two-battery example). L is taken on a box of reachable Q."""

    def value(self, q):
        return float((np.asarray(q, float) ** 2).sum())

    def grad(self, q):
        return 2.0 * np.asarray(q, float)

    def lipschitz(self, t_steps, region):
        lo, hi = region
        return float(2.0 * np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi))))


@dataclass
class Instance:
    S: np.ndarray        # [T] inflexible load (kWh per interval)
    lo: np.ndarray       # [N, T] power limits of the flexible schedule (kWh per interval)
    hi: np.ndarray
    energy: np.ndarray   # [N] daily flexible energy (kWh)
    cost: object

    @property
    def n(self):
        return self.lo.shape[0]

    @property
    def t(self):
        return self.lo.shape[1]

    def region(self):
        return self.S + self.lo.sum(axis=0), self.S + self.hi.sum(axis=0)

    def lipschitz(self):
        return self.cost.lipschitz(self.t, self.region())


def random_instance(seed, n=6, t=8):
    rng = np.random.default_rng(seed)
    rate = rng.uniform(0.5, 1.5, n)
    lo, hi = -np.outer(rate, np.ones(t)), np.outer(rate, np.ones(t))
    energy = rng.uniform(-0.3, 0.8, n) * rate * t / 4
    S = 6.0 + 3.0 * np.sin(np.linspace(0, 2 * np.pi, t, endpoint=False)) + rng.uniform(0, 1, t)
    cost = MeritOrderCost(capacities=[4.0, 3.0, 2.0, 1.5], costs=[0.1, 0.25, 0.4, 0.9], voll=10.0)
    return Instance(S, lo, hi, energy, cost)


def tie_instance(s=1.0):
    """Two identical batteries that must move 1 kWh into interval 1 or 2; G = ||Q||^2."""
    lo, hi = np.zeros((2, 2)), np.ones((2, 2))
    return Instance(np.array([s, s]), lo, hi, np.array([1.0, 1.0]), QuadraticCost())


# ----------------------------------------------------------------- followers
def best_response(lam, c, r, lo, hi, e, tol=1e-13):
    """argmin lam'b + c/2||b - r||^2 over lo <= b <= hi, sum b = e (c > 0), by bisection."""
    def b_of(mu):
        return np.clip(r - (lam + mu) / c, lo, hi)
    a, z = -1.0, 1.0
    while b_of(a).sum() < e:
        a *= 2.0
    while b_of(z).sum() > e:
        z *= 2.0
    for _ in range(200):
        m = 0.5 * (a + z)
        if b_of(m).sum() > e:
            a = m
        else:
            z = m
        if z - a < tol:
            break
    return b_of(0.5 * (a + z))


def prt_objective(lam, c, r, b):
    return float(lam @ b + 0.5 * c * ((b - r) ** 2).sum())


def prt_extreme(lam, c, r, lo, hi, e, eps, d):
    """argmax d'b over { b : lam'b + c/2||b - r||^2 <= F* + eps, lo <= b <= hi, sum b = e }."""
    import clarabel
    t = lam.size
    b_hat = best_response(lam, c, r, lo, hi, e)
    f_star = prt_objective(lam, c, r, b_hat)
    alpha, beta = 2.0 * (f_star + eps) / c, 2.0 * lam / c
    eye = sparse.identity(t, format="csc")
    a_mat = sparse.vstack([
        sparse.csc_matrix(np.ones((1, t))),                     # zero cone: sum b = e
        eye, -eye,                                              # b <= hi, -b <= -lo
        sparse.csc_matrix(beta[None, :] / 2.0), -eye,           # SOC: ((w+1)/2, b - r, (w-1)/2)
        sparse.csc_matrix(beta[None, :] / 2.0),
    ], format="csc")
    b_vec = np.concatenate([[e], hi, -lo, [(alpha + 1.0) / 2.0], -r, [(alpha - 1.0) / 2.0]])
    cones = [clarabel.ZeroConeT(1), clarabel.NonnegativeConeT(2 * t),
             clarabel.SecondOrderConeT(t + 2)]
    settings = clarabel.DefaultSettings()
    settings.verbose = False
    settings.tol_gap_abs = settings.tol_gap_rel = settings.tol_feas = 1e-10
    sol = clarabel.DefaultSolver(sparse.csc_matrix((t, t)), -np.asarray(d, float), a_mat, b_vec,
                                 cones, settings).solve()
    if str(sol.status) not in ("Solved", "AlmostSolved"):
        return b_hat                                            # eps too small to move
    b = np.clip(np.asarray(sol.x), lo, hi)
    free = (b > lo + 1e-9) & (b < hi - 1e-9)
    if free.any():                       # restore sum b = e exactly (solver: ~1e-10 kWh)
        b[free] -= (b.sum() - e) / free.sum()
    # The solver meets the eps-constraint to ~1e-8 cu. Pull the point back along the
    # segment from b_hat (inside the convex set) until F(b) <= F* + eps holds exactly:
    # F(b_hat + th D) - F* = th a + th^2 c/2 ||D||^2 with a = grad F(b_hat)'D.
    delta = b - b_hat
    excess = prt_objective(lam, c, r, b) - f_star
    if excess > eps:
        a = float((lam + c * (b_hat - r)) @ delta)
        dd = float(delta @ delta)
        theta = (-a + np.sqrt(a * a + 2.0 * c * dd * eps)) / (c * dd)
        b = b_hat + min(theta, 1.0) * delta
    return b


def lp_extreme(lam, lo, hi, e, eps, d):
    """Uniform price: argmax d'b over { lam'b <= min lam'b + eps, lo <= b <= hi, sum b = e }."""
    t = lam.size
    bounds = list(zip(lo, hi))
    best = linprog(lam, A_eq=np.ones((1, t)), b_eq=[e], bounds=bounds, method="highs")
    out = linprog(-np.asarray(d, float), A_ub=lam[None, :], b_ub=[best.fun + eps],
                  A_eq=np.ones((1, t)), b_eq=[e], bounds=bounds, method="highs")
    return out.x


# ----------------------------------------------------------------- the leader's loss
def directions(inst, q_hat, rng, n_random=8):
    """Common push directions: the cost gradient, every interval (herding), random."""
    t = inst.t
    ds = [inst.cost.grad(q_hat)] + [np.eye(t)[j] for j in range(t)] + [-np.eye(t)[j] for j in range(t)]
    ds += list(rng.standard_normal((n_random, t)))
    return ds


def prt_gap(inst, lam, c, refs, eps, rng):
    """(largest estimated loss G(Q) - G(Q_hat), largest distance to a best response, bounds)."""
    n = inst.n
    b_hat = np.stack([best_response(lam, c, refs[i], inst.lo[i], inst.hi[i], inst.energy[i])
                      for i in range(n)])
    q_hat = inst.S + b_hat.sum(axis=0)
    g_hat = inst.cost.value(q_hat)
    loss, dist = 0.0, 0.0
    for d in directions(inst, q_hat, rng):
        b = np.stack([prt_extreme(lam, c, refs[i], inst.lo[i], inst.hi[i], inst.energy[i], eps, d)
                      for i in range(n)])
        loss = max(loss, inst.cost.value(inst.S + b.sum(axis=0)) - g_hat)
        dist = max(dist, float(np.linalg.norm(b - b_hat, axis=1).max()))
    radius = float(np.sqrt(2.0 * eps / c))
    return dict(loss=loss, dist=dist, radius=radius,
                bound=inst.lipschitz() * n * radius, value_exact=-g_hat)


def uniform_pessimistic_tie(inst, eps, tilts=np.linspace(-1, 1, 41), grid=101):
    """sup over linear prices of the leader's pessimistic value on the two-battery example,
    by enumeration of both batteries' schedules (x, 1 - x) on a grid."""
    x = np.linspace(0.0, 1.0, grid)
    best = -np.inf
    for tilt in tilts:
        lam = np.array([tilt, 0.0])
        own = lam[0] * x + lam[1] * (1 - x)                     # each battery's bill
        ok = own <= own.min() + eps + 1e-12
        x1, x2 = np.meshgrid(x[ok], x[ok], indexing="ij")
        q1 = inst.S[0] + x1 + x2
        q2 = inst.S[1] + 2.0 - x1 - x2
        worst = (q1 ** 2 + q2 ** 2).max()
        best = max(best, -worst)
    return best


def first_best_tie(inst):
    return -2.0 * (inst.S[0] + 1.0) ** 2


# ----------------------------------------------------------------- experiment
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--instances", type=int, default=None)
    parser.add_argument("--n", type=int, default=6)
    args = parser.parse_args()
    n_inst = args.instances or (2 if args.quick else 20)
    eps_grid = (1e-4, 1e-2) if args.quick else (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
    curvatures = (0.3, 3.0) if args.quick else (0.1, 0.3, 1.0, 3.0, 10.0)
    rng = np.random.default_rng(args.seed)
    rows = []
    for j in range(n_inst):
        inst = random_instance(args.seed * 1000 + j, n=args.n)
        q0 = inst.S + inst.energy.sum() / inst.t
        lam = inst.cost.grad(q0)
        refs = np.clip(rng.normal(0, 0.5, (inst.n, inst.t)), inst.lo, inst.hi)
        for c in curvatures:
            for eps in eps_grid:
                out = prt_gap(inst, lam, c, refs, eps, rng)
                rows.append(dict(instance=j, c=c, eps=eps, **out,
                                 dist_ratio=out["dist"] / out["radius"],
                                 loss_ratio=out["loss"] / out["bound"]))
    tie = tie_instance()
    contrast = []
    for eps in eps_grid:
        lam_star = tie.cost.grad(np.array([tie.S[0] + 1, tie.S[1] + 1]))
        prt = prt_gap(tie, lam_star, 1.0, np.full((2, 2), 0.5), eps, rng)
        contrast.append(dict(eps=eps, first_best=first_best_tie(tie),
                             uniform_sup_phi=uniform_pessimistic_tie(tie, eps),
                             prt_phi_estimate=prt["value_exact"] - prt["loss"],
                             prt_exact_loss=8.0 * eps / 1.0, prt_bound=prt["bound"]))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("quick" if args.quick else "full") + f"_seed{args.seed}"
    lines = [f"# R1: leader's value under eps-optimal followers ({tag})", "",
             f"{n_inst} random instances x {len(curvatures)} curvatures x {len(eps_grid)} eps.",
             "dist/radius <= 1 checks Lemma 1; loss/bound <= 1 checks Proposition 1 "
             "(both on computed eps-optimal profiles).", "",
             "| eps | max dist/radius | max loss/bound | mean loss (cu) |", "|---|---|---|---|"]
    for eps in eps_grid:
        sel = [r for r in rows if r["eps"] == eps]
        lines.append(f"| {eps:g} | {max(r['dist_ratio'] for r in sel):.4f} | "
                     f"{max(r['loss_ratio'] for r in sel):.2e} | "
                     f"{np.mean([r['loss'] for r in sel]):.2e} |")
    lines += ["", "Two-battery example (G = ||Q||^2, c = 1, reference = first best):", "",
              "| eps | first best | sup over uniform prices of phi_eps | PRT phi_eps (estimate) | "
              "exact PRT loss 8 eps/c |", "|---|---|---|---|---|"]
    for r in contrast:
        lines.append(f"| {r['eps']:g} | {r['first_best']:.4f} | {r['uniform_sup_phi']:.4f} | "
                     f"{r['prt_phi_estimate']:.6f} | {r['prt_exact_loss']:.2e} |")
    (OUT / f"gap_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / f"gap_{tag}.json").write_text(json.dumps(dict(rows=rows, contrast=contrast), indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
