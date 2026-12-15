"""
Pareto rounds for energy communities (THEORY.md, N2).

  partec   one community settling its net position with the grid under net billing
           (PartEC's setting): N2.1, compared with PartEC's central plan.
  three    ISO (merit-order dispatch with outages) -> aggregators -> members, plus
           standalone prosumers: N2.2, for several internal curvatures c_A.

Each round's outcome is prox_{W}(q^{k-1}) in the per-prosumer metric, computed as one
proximal social QP (``n0_prosumer_model.social``); the posted price reproduces it
household by household (checked in ``n0`` and ``test_community_rounds``).

    python -m research.n2_community_rounds.communities [--quick]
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
from ..n0_prosumer_model.social import Dispatch, NetBilling, solve_social

RESULTS = Path(__file__).parent / "results"
STATUS_CURVATURE = 1e-4   # tiny personal term in the outside option: unique standalone responses


def tou(t: int) -> np.ndarray:
    steps = np.arange(t)
    return np.where((steps >= 34) & (steps < 42), 0.45, np.where(steps < 12, 0.15, 0.28))


def standalone(prosumers, buy, sell):
    """Outside option: each prosumer alone under net billing; (usage [N,T], bills [N], tariffs)."""
    q, bills, tariffs = [], [], []
    for p in prosumers:
        tar = Tariff(buy=buy, sell=sell, curvature=STATUS_CURVATURE, reference=p.scheduled)
        r = best_response(p, tar)
        q.append(r.q); bills.append(r.bill); tariffs.append(tar)
    return np.stack(q), np.array(bills), tariffs


def make_prosumers(n: int, seed: int, polyhedral: bool = False):
    market = make_synthetic_market(n_prosumers=n, days=2, seed=seed)
    load, pv, base = market.day_inputs(0)
    pros = sample_prosumers(load, pv, market.population.battery, seed=seed)
    if polyhedral:
        pros = [p.with_(theta_quad=0.0, phi_quad=0.0, gen_quad=0.0) for p in pros]
    return market, pros, base


# ----------------------------------------------------------------------------- N2.1
@dataclass
class CommunityTrace:
    c_a: float
    gap: list = field(default_factory=list)            # W(q^k) - W(central)
    min_gain: list = field(default_factory=list)       # min_i (u_i^{k-1} - u_i^k)
    profit: list = field(default_factory=list)         # A^k
    identity_error: list = field(default_factory=list)
    member_gain: list = field(default_factory=list)    # sum_i (u_i^0 - u_i^k)
    a0: float = 0.0
    w0: float = 0.0


def partec_rounds(pros, outside: NetBilling, c_a: float, rounds: int, w_central: float):
    q0, bill0, tariffs = standalone(pros, outside.buy, outside.sell)
    f0 = np.array([position_cost(p, q) for p, q in zip(pros, q0)])
    tr = CommunityTrace(c_a)
    u0 = bill0 + f0
    tr.a0 = float(bill0.sum() - outside.cost(q0.sum(axis=0)))
    tr.w0 = float(outside.cost(q0.sum(axis=0)) + f0.sum())
    q_prev, bill_prev, u_prev = q0, bill0, u0
    a_prev, g_prev = tr.a0, outside.cost(q0.sum(axis=0))
    for _ in range(rounds):
        sol = solve_social(pros, outside, curvature=c_a, reference=q_prev)
        lam, q = sol.price, sol.q
        fixed = bill_prev - q_prev @ lam
        bill = q @ lam + 0.5 * c_a * ((q - q_prev) ** 2).sum(axis=1) + fixed
        u = bill + sol.private
        a = float(bill.sum() - sol.outside)
        bregman = g_prev - sol.outside - lam @ (q_prev.sum(axis=0) - q.sum(axis=0))
        tr.identity_error.append((a - a_prev) - (0.5 * c_a * ((q - q_prev) ** 2).sum() + bregman))
        tr.gap.append(float(sol.social_cost - w_central))
        tr.min_gain.append(float((u_prev - u).min()))
        tr.profit.append(a)
        tr.member_gain.append(float((u0 - u).sum()))
        q_prev, bill_prev, u_prev, a_prev, g_prev = q, bill, u, a, sol.outside
    return tr


# ----------------------------------------------------------------------------- N2.2
@dataclass
class ThreeLevelTrace:
    c_a: float
    c_i: float
    gap: list = field(default_factory=list)
    min_gain: list = field(default_factory=list)
    agg_profit: list = field(default_factory=list)     # [k][C] A_C^k - A_C^0
    agg_identity_error: list = field(default_factory=list)
    iso_profit: list = field(default_factory=list)     # Pi^k - Pi^0
    iso_identity_error: list = field(default_factory=list)
    netting: list = field(default_factory=list)        # [k][C] ||sum dq||^2 / (|C| sum ||dq||^2)


def three_level_rounds(pros, outside: Dispatch, groups, c_a: float, c_i: float, c_alone: float,
                       rounds: int, w_star: float):
    n, t = len(pros), pros[0].t_steps
    retail = tou(t)
    q0 = []
    for p in pros:
        q0.append(best_response(p, Tariff(buy=retail, curvature=STATUS_CURVATURE,
                                          reference=p.scheduled)).q)
    q0 = np.stack(q0)
    bill0 = q0 @ retail + 0.5 * STATUS_CURVATURE * ((q0 - np.stack([p.scheduled for p in pros]))
                                                     ** 2).sum(axis=1)
    f0 = np.array([position_cost(p, q) for p, q in zip(pros, q0)])
    member = np.zeros(n, dtype=bool)
    for g in groups:
        member[list(g)] = True
    curv = np.where(member, c_a, c_alone)
    tr = ThreeLevelTrace(c_a, c_i)
    m_prev = np.stack([q0[list(g)].sum(axis=0) for g in groups])
    cbill_prev = np.array([bill0[list(g)].sum() for g in groups])     # inherited at formation
    q_prev, bill_prev, u_prev = q0, bill0, bill0 + f0
    g_prev = outside.cost(q0.sum(axis=0))
    agg_prev = np.zeros(len(groups))                                    # A_C^0 = 0
    iso_prev = float(cbill_prev.sum() + bill_prev[~member].sum() - g_prev)
    iso0 = iso_prev
    for _ in range(rounds):
        sol = solve_social(pros, outside, curvature=curv, reference=q_prev)
        lam, q = sol.price, sol.q
        fixed = bill_prev - q_prev @ lam
        bill = q @ lam + 0.5 * curv * ((q - q_prev) ** 2).sum(axis=1) + fixed
        u = bill + sol.private
        m = np.stack([q[list(g)].sum(axis=0) for g in groups])
        cfixed = cbill_prev - m_prev @ lam
        cbill = m @ lam + 0.5 * c_i * ((m - m_prev) ** 2).sum(axis=1) + cfixed
        agg = np.array([bill[list(g)].sum() for g in groups]) - cbill
        iso = float(cbill.sum() + bill[~member].sum() - sol.outside)
        # exact identities N2.2(b), (c)
        dq2 = ((q - q_prev) ** 2).sum(axis=1)
        dm2 = ((m - m_prev) ** 2).sum(axis=1)
        pred_agg = np.array([0.5 * c_a * dq2[list(g)].sum() for g in groups]) - 0.5 * c_i * dm2
        tr.agg_identity_error.append(float(np.abs((agg - agg_prev) - pred_agg).max()))
        bregman = g_prev - sol.outside - lam @ (q_prev.sum(axis=0) - q.sum(axis=0))
        pred_iso = 0.5 * c_i * dm2.sum() + 0.5 * c_alone * dq2[~member].sum() + bregman
        tr.iso_identity_error.append(float((iso - iso_prev) - pred_iso))
        tr.netting.append([float(dm2[j] / max(len(g) * dq2[list(g)].sum(), 1e-12))
                           for j, g in enumerate(groups)])
        tr.gap.append(float(sol.social_cost - w_star))
        tr.min_gain.append(float((u_prev - u).min()))
        tr.agg_profit.append(agg.tolist())
        tr.iso_profit.append(iso - iso0)
        q_prev, bill_prev, u_prev, g_prev = q, bill, u, sol.outside
        m_prev, cbill_prev, agg_prev, iso_prev = m, cbill, agg, iso
    return tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=25)
    args = ap.parse_args()
    t0 = time.time()
    RESULTS.mkdir(exist_ok=True)
    n_comm = 6 if args.quick else 10
    rounds = 8 if args.quick else args.rounds
    lines = [f"# N2 community rounds, seed {args.seed}\n"]
    data = {"seed": args.seed, "partec": [], "three": []}

    # ---- N2.1: PartEC setting, smooth and polyhedral private costs
    lines.append("## N2.1 One community under net billing (PartEC setting)\n")
    lines.append(f"{n_comm} members; external TOU buy price, sell = 0.5 x buy. Gap is W minus "
                 "PartEC's central plan; A is the aggregator's profit.\n")
    lines.append("| costs | c_A | W0 - W* (cu) | A^0 (cu) | gap after 1 / 5 / last round | "
                 "rounds to gap < 1e-6 | min member gain (cu) | final A (cu) | members' gain (cu) "
                 "| identity error |\n|---|---|---|---|---|---|---|---|---|---|")
    for polyhedral in (False, True):
        _, pros, _ = make_prosumers(n_comm, args.seed, polyhedral=polyhedral)
        t = pros[0].t_steps
        outside = NetBilling(buy=tou(t), sell=0.5 * tou(t))
        central = solve_social(pros, outside)
        for c_a in (0.03, 0.1, 0.3):
            tr = partec_rounds(pros, outside, c_a, rounds, central.social_cost)
            exact = next((k for k, g in enumerate(tr.gap, 1) if g < 1e-6), None)
            last = len(tr.gap)
            lines.append(
                f"| {'polyhedral' if polyhedral else 'smooth'} | {c_a:g} | "
                f"{tr.w0 - central.social_cost:.3f} | {tr.a0:.3f} | "
                f"{tr.gap[0]:.2e} / {tr.gap[min(4, last - 1)]:.2e} / {tr.gap[-1]:.2e} | "
                f"{exact or '>' + str(last)} | {min(tr.min_gain):.1e} | {tr.profit[-1]:.3f} | "
                f"{tr.member_gain[-1]:.3f} | {max(abs(e) for e in tr.identity_error):.1e} |")
            data["partec"].append({"polyhedral": polyhedral, **tr.__dict__})
            print(lines[-1], flush=True)

    # ---- N2.2: three levels
    n_groups, size, n_alone = (2, 4, 3) if args.quick else (3, 8, 6)
    n = n_groups * size + n_alone
    market, pros, base = make_prosumers(n, args.seed)
    outside = Dispatch(market.scenarios(0, 6 if args.quick else 8, seed=args.seed),
                       market.fleet.costs, market.fleet.voll, base)
    groups = [list(range(j * size, (j + 1) * size)) for j in range(n_groups)]
    w_star = solve_social(pros, outside).social_cost
    c_i, c_alone = 0.02, 0.1
    lines.append("\n## N2.2 Three levels: ISO -> aggregators -> members, plus standalone\n")
    lines.append(f"{n_groups} communities of {size} members, {n_alone} standalone prosumers; ISO "
                 f"curvature on community positions c_I = {c_i}, standalone c = {c_alone}; "
                 f"threshold |C| c_I = {size * c_i:g}.\n")
    lines.append("| c_A | gap after 1 / 5 / last (cu) | min household gain (cu) | min aggregator "
                 "profit change per round (cu) | final aggregator profits (cu) | final ISO profit "
                 "change (cu) | mean netting ratio | max identity error (agg, ISO) |\n"
                 "|---|---|---|---|---|---|---|---|")
    for c_a in (size * c_i, 0.05, 0.01):
        tr = three_level_rounds(pros, outside, groups, c_a, c_i, c_alone, rounds, w_star)
        steps = np.diff(np.vstack([np.zeros(n_groups), np.array(tr.agg_profit)]), axis=0)
        last = len(tr.gap)
        lines.append(
            f"| {c_a:g} | {tr.gap[0]:.2e} / {tr.gap[min(4, last - 1)]:.2e} / {tr.gap[-1]:.2e} | "
            f"{min(tr.min_gain):.1e} | {steps.min():.2e} | "
            f"{', '.join(f'{x:.3f}' for x in tr.agg_profit[-1])} | {tr.iso_profit[-1]:.3f} | "
            f"{np.mean(tr.netting):.2f} | {max(tr.agg_identity_error):.0e}, "
            f"{max(abs(e) for e in tr.iso_identity_error):.0e} |")
        data["three"].append(tr.__dict__)
        print(lines[-1], flush=True)
    lines.append(f"\nRun time {time.time() - t0:.0f} s. Netting ratio = ||sum_i dq_i||^2 / "
                 "(|C| sum_i ||dq_i||^2), 1 = members move identically, near 0 = changes offset.\n")
    tag = "quick" if args.quick else f"seed{args.seed}"
    (RESULTS / f"communities_{tag}.md").write_text("\n".join(lines))
    (RESULTS / f"communities_{tag}.json").write_text(json.dumps(data))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
