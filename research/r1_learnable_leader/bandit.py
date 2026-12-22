"""
R1: a bandit leader learning a tariff parameter against eta-optimal followers.

One-shot game on a random instance of gap.py. The status-quo schedules r_i are the
tie-broken vertex responses to a flat price (every battery fills the earliest intervals:
the herd of Proposition 1(b)); lam0 = g(Q0) is the ISO's marginal cost there.
Arms (grid-UCB, a finite-arm stand-in for a Lipschitz bandit):
  * PRT arms (c, s): bill = lam(s)'b + c/2 ||b - r_i||^2, lam(s) = (1 - s) lam0 + s mean(lam0)
  * uniform arms (s): bill = lam(s)'b (c = 0), the textbook family.
Followers are eta-optimal: each pull draws, per prosumer, a random point of its eta-optimal
set (a convex combination of the exact response and a precomputed extreme point, so it
stays in the convex set). The leader observes -G(Q) plus Gaussian noise (outages).

Reported: the average regret against the best PRT arm's exact value, max_a phi_0(a), for
each family and eta, next to the floor L N sqrt(2 eta / c_min) of Proposition 1. The
regret bound itself is a thesis goal (proposal Section 6); this run only measures.

Run:  python -m research.r1_learnable_leader.bandit [--quick] [--seed S] [--pulls P]
"""

import argparse
import json
import pathlib

import numpy as np

from research.r1_learnable_leader.gap import (
    best_response,
    lp_extreme,
    prt_extreme,
    random_instance,
)

OUT = pathlib.Path(__file__).resolve().parent / "results"


def status_quo(inst):
    """Vertex responses to a flat price, ties broken toward early intervals (a herd)."""
    flat = np.zeros(inst.t)
    early = -np.arange(inst.t, dtype=float)
    return np.stack([lp_extreme(flat, inst.lo[i], inst.hi[i], inst.energy[i], 0.0, early)
                     for i in range(inst.n)])


class Arm:
    """Precomputed responses of one arm: the exact (or tie-broken) response and extreme
    points of every prosumer's eta-optimal set."""

    def __init__(self, inst, lam, c, refs, eta, rng, n_dirs=8):
        self.c = c
        n, t = inst.n, inst.t
        dirs = list(rng.standard_normal((n_dirs, t))) + [np.eye(t)[j] for j in range(t)]
        if c > 0:
            self.b_hat = np.stack([best_response(lam, c, refs[i], inst.lo[i], inst.hi[i],
                                                 inst.energy[i]) for i in range(n)])
            ext = [[prt_extreme(lam, c, refs[i], inst.lo[i], inst.hi[i], inst.energy[i],
                                max(eta, 1e-12), d) for d in dirs] for i in range(n)]
        else:
            early = -np.arange(t, dtype=float)
            self.b_hat = np.stack([lp_extreme(lam, inst.lo[i], inst.hi[i], inst.energy[i], 0.0,
                                              early) for i in range(n)])
            ext = [[lp_extreme(lam, inst.lo[i], inst.hi[i], inst.energy[i], eta, d)
                    for d in dirs] for i in range(n)]
        self.ext = np.array(ext)                                  # [N, D, T]
        self.value_exact = -inst.cost.value(inst.S + self.b_hat.sum(axis=0))

    def pull(self, inst, rng):
        n, n_dirs = self.ext.shape[:2]
        pick = self.ext[np.arange(n), rng.integers(n_dirs, size=n)]
        tau = rng.uniform(size=(n, 1))
        b = self.b_hat + tau * (pick - self.b_hat)
        return -inst.cost.value(inst.S + b.sum(axis=0))


def ucb(arms, inst, pulls, noise, scale, rng):
    k = len(arms)
    counts, sums, realized = np.zeros(k), np.zeros(k), []
    for step in range(pulls):
        if step < k:
            a = step
        else:
            index = sums / counts + scale * np.sqrt(2.0 * np.log(step + 1) / counts)
            a = int(np.argmax(index))
        value = arms[a].pull(inst, rng)
        counts[a] += 1
        sums[a] += value + noise * rng.standard_normal()
        realized.append(value)
    return np.array(realized), counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pulls", type=int, default=None)
    parser.add_argument("--n", type=int, default=None, help="number of prosumers")
    parser.add_argument("--eta", type=str, default=None, help="comma-separated suboptimalities")
    parser.add_argument("--noise", type=float, default=0.5)
    args = parser.parse_args()
    pulls = args.pulls or (300 if args.quick else 20_000)
    n = args.n or (4 if args.quick else 10)
    etas = ([float(x) for x in args.eta.split(",")] if args.eta
            else ([0.0, 1e-2] if args.quick else [0.0, 1e-4, 1e-3, 1e-2, 1e-1]))
    curvatures = (0.3, 3.0) if args.quick else (0.1, 0.3, 1.0, 3.0, 10.0)
    shrink = (0.0, 0.5) if args.quick else (0.0, 0.25, 0.5, 0.75, 1.0)
    rng = np.random.default_rng(args.seed)
    inst = random_instance(10_000 + args.seed, n=n, t=8)
    refs = status_quo(inst)
    lam0 = inst.cost.grad(inst.S + refs.sum(axis=0))
    lam = {s: (1 - s) * lam0 + s * lam0.mean() for s in shrink}
    lip = inst.lipschitz()
    results = []
    for eta in etas:
        prt = [Arm(inst, lam[s], c, refs, eta, rng) for c in curvatures for s in shrink]
        uni = [Arm(inst, lam[s], 0.0, refs, eta, rng) for s in shrink]
        best = max(a.value_exact for a in prt)
        scale = max(a.value_exact for a in prt) - min(a.value_exact for a in prt) + 3 * args.noise
        for family, arms in (("prt", prt), ("uniform", uni)):
            realized, counts = ucb(arms, inst, pulls, args.noise, scale, rng)
            regret = np.cumsum(best - realized)
            checkpoints = sorted({min(pulls, int(x)) for x in np.geomspace(10, pulls, 12)})
            results.append(dict(
                family=family, eta=eta, pulls=pulls, best_prt_value=best,
                avg_regret=[float(regret[i - 1] / i) for i in checkpoints], checkpoints=checkpoints,
                final_avg_regret=float(regret[-1] / pulls),
                tail_avg_regret=float(np.mean(best - realized[-max(pulls // 10, 1):])),
                floor_bound=float(lip * n * np.sqrt(2 * eta / min(curvatures))),
                most_pulled=(dict(c=arms[int(np.argmax(counts))].c) if family == "prt" else {})))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = ("quick" if args.quick else "full") + f"_seed{args.seed}_n{n}"
    lines = [f"# R1: bandit leader against eta-optimal followers ({tag})", "",
             f"{n} prosumers, T = 8, {pulls} pulls, observation noise {args.noise}. Regret is "
             "measured against the best PRT arm's exact value (cu per pull).", "",
             "| family | eta | average regret (last 10%) | floor L N sqrt(2 eta / c_min) |",
             "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['family']} | {r['eta']:g} | {r['tail_avg_regret']:.4f} | "
                     f"{r['floor_bound']:.4f} |")
    (OUT / f"bandit_{tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / f"bandit_{tag}.json").write_text(json.dumps(dict(args=vars(args), results=results),
                                                       indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
