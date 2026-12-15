"""
Accelerated Pareto rounds (THEORY.md, N3).

Each round posts lambda^k (the equilibrium price), a reference y^k and the
bill-neutral fixed charge (1). The outcome is prox_{W/c}(y^k) (N3.1(c)), computed
as one proximal social QP (``n0_prosumer_model.social``); ``test_accelerated_rounds``
checks that posting the price reproduces it household by household.

Reference rules:
  plain      y^k = q^{k-1}                                    (proposal, Thm 3)
  fista      Beck-Teboulle extrapolation                      (N3.2)
  ap4        beta_k = (k-1)/(k+3)  (Attouch-Peypouquet, alpha = 4)
  budget     fista, capped so that Pi^k >= Pi^0 - B           (N3.3(a))
  backtrack  fista, halved until Pi^k >= Pi^{k-1} (pre-day queries; N3.3(b))
  restart    fista with O'Donoghue-Candes gradient restart    (N3.3(c))

    python -m research.n3_accelerated_rounds.rounds [--quick]
"""

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from energy_net.market.factory import make_synthetic_market

from ..n0_prosumer_model.devices import sample_prosumers
from ..n0_prosumer_model.response import Tariff, best_response, position_cost
from ..n0_prosumer_model.social import Dispatch, solve_social

RESULTS = Path(__file__).parent / "results"
RULES = ("plain", "fista", "ap4", "budget", "backtrack", "restart")


@dataclass
class Instance:
    prosumers: list
    outside: Dispatch
    q0: np.ndarray          # [N, T] status-quo usage
    bill0: np.ndarray       # [N] status-quo bills
    w_star: float
    q_star: np.ndarray


def status_quo(prosumers, kind: str, t: int):
    """Usage and bills under a flat or time-of-use tariff (curvature 1e-4 for uniqueness)."""
    steps = np.arange(t)
    if kind == "flat":
        price = np.full(t, 0.25)
    else:  # TOU: cheap night, expensive evening
        price = np.where((steps >= 34) & (steps < 42), 0.45, np.where(steps < 12, 0.12, 0.25))
    q, bills = [], []
    for p in prosumers:
        tar = Tariff(buy=price, curvature=1e-4, reference=p.scheduled)
        r = best_response(p, tar)
        q.append(r.q)
        bills.append(r.bill)
    return np.stack(q), np.array(bills)


def make_instance(n: int = 30, seed: int = 0, scenarios: int = 8, status: str = "tou",
                  mix=None) -> Instance:
    market = make_synthetic_market(n_prosumers=n, days=2, seed=seed)
    load, pv, base = market.day_inputs(0)
    pros = sample_prosumers(load, pv, market.population.battery, seed=seed, mix=mix)
    outside = Dispatch(market.scenarios(0, scenarios, seed=seed), market.fleet.costs,
                       market.fleet.voll, base)
    q0, bill0 = status_quo(pros, status, load.shape[1])
    opt = solve_social(pros, outside)
    return Instance(pros, outside, q0, bill0, opt.social_cost, opt.q)


@dataclass
class Trace:
    rule: str
    curvature: float
    gap: list = field(default_factory=list)          # W(q^k) - W*
    profit: list = field(default_factory=list)       # Pi^k - Pi^0
    min_gain: list = field(default_factory=list)     # min_i (u_i^{k-1} - u_i^k)
    identity_error: list = field(default_factory=list)
    beta: list = field(default_factory=list)
    queries: int = 0
    restarts: int = 0

    def rounds_to(self, frac: float, gap0: float):
        for k, g in enumerate(self.gap, start=1):
            if g <= frac * gap0:
                return k
        return None


def run(inst: Instance, rule: str, c: float, rounds: int, budget: float = 0.0,
        max_halvings: int = 4) -> Trace:
    pros, out = inst.prosumers, inst.outside
    tr = Trace(rule, c)
    q_prev2 = q_prev = inst.q0.copy()
    bill_prev = inst.bill0.copy()
    sol0 = solve_social_at(inst, inst.q0)
    u_prev = bill_prev + sol0["private"]
    g_prev = sol0["outside"]
    profit0 = float(bill_prev.sum() - g_prev)
    profit_prev = profit0
    tk = 1.0
    for k in range(1, rounds + 1):
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * tk * tk))
        if rule == "plain" or k == 1:
            beta = 0.0
        elif rule == "ap4":
            beta = (k - 1) / (k + 3)
        else:
            beta = (tk - 1.0) / t_next
        delta = q_prev - q_prev2
        if rule == "budget" and beta > 0:
            room = (profit_prev - profit0) + budget
            need = 0.5 * c * float((delta ** 2).sum())
            if need > 0:
                beta = min(beta, np.sqrt(max(room, 0.0) / need))
        trials = 0
        while True:
            y = q_prev + beta * delta
            sol = solve_social(pros, out, curvature=c, reference=y)
            trials += 1
            lam, q = sol.price, sol.q
            fixed = bill_prev - q_prev @ lam - 0.5 * c * ((q_prev - y) ** 2).sum(axis=1)
            bill = q @ lam + 0.5 * c * ((q - y) ** 2).sum(axis=1) + fixed
            profit = float(bill.sum() - sol.outside)
            if rule != "backtrack" or profit >= profit_prev - 1e-7 or beta == 0.0:
                break
            beta = beta / 2.0 if trials <= max_halvings else 0.0
        tr.queries += trials
        u = bill + sol.private
        # exact identity N3.1(b)
        bregman = g_prev - sol.outside - lam @ (q_prev.sum(axis=0) - q.sum(axis=0))
        rhs = 0.5 * c * (((q - y) ** 2).sum() - ((q_prev - y) ** 2).sum()) + bregman
        tr.identity_error.append(float((profit - profit_prev) - rhs))
        tr.gap.append(float(sol.social_cost - inst.w_star))
        tr.profit.append(profit - profit0)
        tr.min_gain.append(float((u_prev - u).min()))
        tr.beta.append(float(beta))
        if rule == "restart" and float((y - q).ravel() @ (q - q_prev).ravel()) > 0:
            t_next = 1.0
            tr.restarts += 1
        q_prev2, q_prev = q_prev, q
        bill_prev, u_prev, g_prev, profit_prev = bill, u, sol.outside, profit
        tk = t_next
    return tr


def solve_social_at(inst: Instance, q: np.ndarray) -> dict:
    """Private costs f_i(q_i) and G at a given usage profile."""
    private = np.array([position_cost(p, qi) for p, qi in zip(inst.prosumers, q)])
    return {"private": private, "outside": inst.outside.cost(q.sum(axis=0))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--status", default="tou", choices=("tou", "flat"))
    ap.add_argument("--curvatures", default="0.03,0.1,0.3")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.quick:
        args.n, args.rounds, args.curvatures = 10, 12, "0.1"
    t0 = time.time()
    inst = make_instance(n=args.n, seed=args.seed, status=args.status)
    sq = solve_social_at(inst, inst.q0)
    gap0 = float(sq["outside"] + sq["private"].sum() - inst.w_star)
    rows, data = [], {"seed": args.seed, "n": args.n, "status": args.status, "gap0": gap0,
                      "w_star": inst.w_star, "runs": []}
    budget = 0.0
    for c in [float(x) for x in args.curvatures.split(",")]:
        for rule in RULES:
            tr = run(inst, rule, c, args.rounds, budget=budget)
            data["runs"].append(tr.__dict__)
            r1, r01 = tr.rounds_to(1e-2, gap0), tr.rounds_to(1e-3, gap0)
            rows.append(f"| {c:g} | {rule} | {tr.gap[-1] / gap0:.2e} | {r1 or '>' + str(args.rounds)} "
                        f"| {r01 or '>' + str(args.rounds)} | {min(tr.min_gain):.1e} "
                        f"| {min(tr.profit):.3g} | {tr.profit[-1]:.3g} | {tr.queries} | {tr.restarts} "
                        f"| {max(abs(e) for e in tr.identity_error):.1e} |")
            print(rows[-1], flush=True)
    RESULTS.mkdir(exist_ok=True)
    tag = args.tag or ("quick" if args.quick else f"seed{args.seed}_{args.status}")
    (RESULTS / f"rounds_{tag}.json").write_text(json.dumps(data))
    header = ("| c | rule | final gap / initial gap | rounds to 1% | rounds to 0.1% "
              "| min household gain (cu) | min cumulative ISO profit (cu) | final ISO profit (cu) "
              "| queries | restarts | identity error |\n|---|---|---|---|---|---|---|---|---|---|---|")
    text = (f"# N3 accelerated rounds: seed {args.seed}, {args.n} prosumers, status quo {args.status}\n\n"
            f"Initial welfare gap {gap0:.3f} cu; {args.rounds} rounds; budget B = {budget}.\n"
            f"Profits are relative to the status quo (Pi^k - Pi^0). Run time {time.time() - t0:.0f} s.\n\n"
            + header + "\n" + "\n".join(rows) + "\n")
    (RESULTS / f"rounds_{tag}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
