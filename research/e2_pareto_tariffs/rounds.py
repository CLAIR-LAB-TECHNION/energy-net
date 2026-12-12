"""
E2: the Pareto-improving tariff sequence (THEORY.md, Theorem C2.1) and
safeguarded curvature schedules (Proposition #9.1).

Pre-day rounds on one market day. Round k posts, to every prosumer,

    bill_i^k(q) = lambda^k . q + c_k/2 ||q - q_i^{k-1}||^2 + K_i^k,
    K_i^k       = bill_i^{k-1}(q_i^{k-1}) - lambda^k . q_i^{k-1}   (bill-neutral),

with lambda^k the equilibrium price, optionally plus a price error. The price comes
either from the prosumers' non-binding bids (``--price bids``, ``bids.py``: the
black-box procedure of THEORY.md, no device models) or, as a cross-check, from the
dual of the proximal social problem solved with the true device models
(``--price model``, ``prox_social.py``). Prosumers respond with their exact best
response (``LPBestResponse``, exact QP). Round 0 is the status-quo tariff (TOU or flat).

Checked every round:
  (c) the prosumers' responses equal the proximal social step (exact prices);
  (a) no prosumer's total cost (bill + wear) rises;
  (b) ISO profit rises by at least c/2 sum ||dq||^2 + (lambda - g)' dQ, g a
      subgradient of the expected dispatch cost at the new aggregate;
  the welfare identity  W^{k-1} - W^k = sum_i (u_i^{k-1} - u_i^k) + (Pi^k - Pi^{k-1});
  Gueler's rate  W^k - W* <= ||q^0 - q*||^2 / (2 sum_j 1/c_j).

Run:  python -m research.e2_pareto_tariffs.rounds [--quick] [--price model|bids] [--seed S]
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.market import LPBestResponse, PersonalTariffs, designs, make_synthetic_market
from energy_net.market.generation import economic_dispatch
from research.e2_pareto_tariffs.bids import PiecewiseCost, bid_price
from research.e2_pareto_tariffs.prox_social import expected_dispatch, merge_units, solve_prox

OUT = pathlib.Path(__file__).resolve().parent / "results"
TOL = 1e-6  # money; solver precision is ~1e-8 relative


def status_quo(kind: str, n: int, t: int) -> PersonalTariffs:
    if kind == "tou":
        return designs.time_of_use(n, t)  # buy = sell (no adder): a linear bill
    if kind == "flat":
        return PersonalTariffs.uniform(np.full(t, 0.30), np.full(t, 0.30), n)
    raise ValueError(kind)


def round_tariff(price, curvature, reference_net, previous_bills) -> PersonalTariffs:
    """price.q + c/2 ||q - ref||^2 + K as buy = sell = price - c ref, quadratic c, fixed charge."""
    linear = price[None, :] - curvature * reference_net
    k_fixed = previous_bills - reference_net @ price
    fixed = 0.5 * curvature * (reference_net ** 2).sum(axis=1) + k_fixed
    return PersonalTariffs.individual(linear, linear, curvature, fixed)


def expected_unserved(demand, capacity, costs, voll) -> float:
    return float(economic_dispatch(demand, capacity, costs, voll).shed.sum(axis=1).mean())


class Context:
    def __init__(self, seed=0, day=0, share=0.3, n_prosumers=40, n_scenarios=12):
        market = make_synthetic_market(n_prosumers=n_prosumers, days=day + 1, seed=seed,
                                       prosumer_energy_share=share)
        self.load, self.pv, self.base = market.day_inputs(day)
        self.net = self.load - self.pv
        self.battery = market.population.battery
        capacity = market.scenarios(day, n_scenarios)
        self.capacity, self.costs = merge_units(capacity, market.fleet.costs)
        self.voll = market.fleet.voll
        self.kappa = market.degradation_cost
        planner = market.plan(day, capacity)
        self.w_star = planner.expected_cost
        self.q_star = self.net + planner.battery
        self.pw = PiecewiseCost.from_fleet(self.capacity, self.costs, self.voll)

    def prox(self, curvature, reference_net):
        return solve_prox(self.net, self.base, self.battery, self.capacity, self.costs, self.voll,
                          self.kappa, curvature, reference_net - self.net)

    def dispatch(self, q):
        return expected_dispatch(self.base + q.sum(axis=0), self.capacity, self.costs, self.voll)


def constant(c):
    return lambda k, c_prev, residual: c


def adaptive(c0=0.1, c_min=0.03, c_max=3.0, target=1.0, rate=0.5):
    """A residual-driven rule standing in for a learned policy, clipped to [c_min, c_max].

    The ISO observes how far the realized aggregate is from the aggregate it intended
    (RMS kWh per interval); it raises c when prosumers overshoot (price errors are
    amplified by 1/c) and lowers it otherwise (smaller c = longer proximal steps).
    """
    def schedule(k, c_prev, residual):
        if c_prev is None:
            return c0
        return float(np.clip(c_prev * np.exp(rate * (residual / target - 1.0)), c_min, c_max))
    return schedule


def run_sequence(ctx: Context, schedule, rounds=25, price_noise=0.0, noise_seed=0,
                 status="tou", price_source="model", bid_tol=1e-4, bid_queries=400):
    rng = np.random.default_rng([noise_seed, 17])
    n, t = ctx.load.shape
    sq = status_quo(status, n, t)
    first = LPBestResponse(degradation_cost=ctx.kappa, tie_break="identical")
    resp = first.respond(ctx.load, ctx.pv, ctx.battery, sq)
    q_prev = resp.net
    bills_prev = sq.bills(q_prev)
    wear = ctx.kappa * (resp.charge + resp.discharge).sum(axis=1)
    u_prev = bills_prev + wear
    p0 = sq.buy[0]                       # status-quo price kept by the inflexible base load
    g_prev, _ = ctx.dispatch(q_prev)
    profit_prev = float(bills_prev.sum() + p0 @ ctx.base - g_prev)
    w_prev = g_prev + float(wear.sum())
    dist0 = float(((q_prev - ctx.q_star) ** 2).sum())
    records = [dict(round=0, curvature=None, W=w_prev, gap=w_prev - ctx.w_star, profit=profit_prev,
                    prosumer_cost=float(u_prev.sum()),
                    eue=expected_unserved(ctx.base + q_prev.sum(0), ctx.capacity, ctx.costs,
                                          ctx.voll))]
    responder = LPBestResponse(degradation_cost=ctx.kappa, tie_break="none", quadratic="exact")
    c, residual, inv_c_sum = None, 0.0, 0.0
    _, last_price = ctx.dispatch(q_prev)      # warm start for the bids: g at the status quo
    for k in range(1, rounds + 1):
        c = schedule(k, c, residual)
        inv_c_sum += 1.0 / c
        prox = ctx.prox(c, q_prev)            # the exact proximal step (validation only for bids)
        bid = {}
        if price_source == "bids":
            def bids(p, c=c, q_ref=q_prev, b_ref=bills_prev):
                return responder.respond(ctx.load, ctx.pv, ctx.battery,
                                         round_tariff(p, c, q_ref, b_ref)).net
            started = time.time()
            equilibrium, _, err, queries, _ = bid_price(bids, ctx.base, n, c, ctx.pw, last_price,
                                                        tol=bid_tol, max_queries=bid_queries)
            bid = dict(bid_queries=queries, bid_error=err, bid_time=time.time() - started,
                       bid_vs_model_price=float(np.abs(equilibrium - prox.price).max()))
            last_price = equilibrium
        else:
            equilibrium = prox.price
        price = equilibrium + price_noise * rng.standard_normal(t)
        tariff = round_tariff(price, c, q_prev, bills_prev)
        resp = responder.respond(ctx.load, ctx.pv, ctx.battery, tariff)
        q = resp.net
        bills = tariff.bills(q)
        wear = ctx.kappa * (resp.charge + resp.discharge).sum(axis=1)
        u = bills + wear
        g_cost, g_sub = ctx.dispatch(q)
        profit = float(bills.sum() + p0 @ ctx.base - g_cost)
        w = g_cost + float(wear.sum())
        d_q2 = float(((q - q_prev) ** 2).sum())
        d_agg = (q - q_prev).sum(axis=0)
        intended = ctx.net + prox.battery
        residual = float(np.sqrt(((q - intended).sum(axis=0) ** 2).mean()))
        # (b) with a subgradient at the realized aggregate: the merit-order price always; the
        # proximal dual too when the realized aggregate is the intended one (exact prices).
        bound_b = 0.5 * c * d_q2 + float((price - g_sub) @ d_agg)
        # Price error (THEORY.md 4.1): distance of the posted price to dG at the realized aggregate.
        delta = ctx.pw.price_error(price, ctx.base + q.sum(axis=0))
        rec = dict(
            round=k, curvature=c, W=w, gap=w - ctx.w_star, profit=profit,
            prosumer_cost=float(u.sum()),
            eue=expected_unserved(ctx.base + q.sum(0), ctx.capacity, ctx.costs, ctx.voll),
            reproduction_error=float(np.abs(q - intended).max()),
            residual=residual,
            ir_max_increase=float((u - u_prev).max()),
            profit_gain=profit - profit_prev,
            profit_bound=bound_b,
            profit_slack=profit - profit_prev - bound_b,
            welfare_identity_error=abs((w_prev - w) - (float((u_prev - u).sum())
                                                       + profit - profit_prev)),
            gueler_bound=dist0 / (2.0 * inv_c_sum),
            price_error=float(np.linalg.norm(delta)),
            ir_strong_slack=float((u - u_prev + 0.5 * c * ((q - q_prev) ** 2).sum(axis=1)).max()),
            welfare_strong_slack=w - w_prev + c * d_q2,
            **bid,
        )
        if price_noise == 0.0:
            rec["profit_slack_dual"] = profit - profit_prev - 0.5 * c * d_q2
            # Proposition C2.4 (eps-equilibrium prices): eps = Fenchel-Young gap of the posted
            # price at the realized aggregate. (b) loses at most eps, W falls by at least
            # c sum ||dq||^2 - eps, and the responses are within sqrt(eps / c) of the proximal step.
            eps = float(ctx.pw.fy_gap(price, ctx.base + q.sum(axis=0)).sum())
            rec.update(price_gap=eps,
                       profit_slack_eps=profit - profit_prev - (0.5 * c * d_q2 - eps),
                       welfare_slack_eps=w - w_prev + c * d_q2 - eps,
                       prox_distance_excess=float(np.sqrt(((q - intended) ** 2).sum()))
                       - float(np.sqrt(eps / c)))
        records.append(rec)
        q_prev, bills_prev, u_prev, profit_prev, w_prev = q, bills, u, profit, w
    return dict(records=records, w_star=ctx.w_star, w0=records[0]["W"], dist0=dist0)


def rounds_to(records, w0, w_star, fraction=0.99):
    """First round at which the welfare gain reaches ``fraction`` of the possible gain."""
    for r in records[1:]:
        if w0 - r["W"] >= fraction * (w0 - w_star):
            return r["round"]
    return None


def summarize(name, out, tail=5):
    recs = out["records"][1:]
    w0, w_star = out["w0"], out["w_star"]
    last = recs[-tail:]
    return dict(
        name=name,
        w0_gap=w0 - w_star,
        final_gap=float(np.mean([r["gap"] for r in last])),
        rounds_99=rounds_to(out["records"], w0, w_star),
        max_ir_increase=max(r["ir_max_increase"] for r in recs),
        min_profit_slack=min(r["profit_slack"] for r in recs),
        min_profit_slack_dual=(min(r["profit_slack_dual"] for r in recs)
                               if "profit_slack_dual" in recs[0] else None),
        max_reproduction_error=max(r["reproduction_error"] for r in recs),
        max_price_error=max(r["price_error"] for r in recs),
        max_ir_strong_slack=max(r["ir_strong_slack"] for r in recs),
        max_welfare_strong_slack=max(r["welfare_strong_slack"] for r in recs),
        bid_queries=(sum(r["bid_queries"] for r in recs) if "bid_queries" in recs[0] else None),
        max_bid_vs_model_price=(max(r["bid_vs_model_price"] for r in recs)
                                if "bid_vs_model_price" in recs[0] else None),
        max_welfare_identity_error=max(r["welfare_identity_error"] for r in recs),
        max_price_gap=(max(r["price_gap"] for r in recs) if "price_gap" in recs[0] else None),
        min_profit_slack_eps=(min(r["profit_slack_eps"] for r in recs)
                              if "profit_slack_eps" in recs[0] else None),
        max_welfare_slack_eps=(max(r["welfare_slack_eps"] for r in recs)
                               if "welfare_slack_eps" in recs[0] else None),
        max_prox_distance_excess=(max(r["prox_distance_excess"] for r in recs)
                                  if "prox_distance_excess" in recs[0] else None),
        gueler_holds=all(r["gap"] <= r["gueler_bound"] + 1e-6 for r in recs),
        mean_eue_tail=float(np.mean([r["eue"] for r in last])),
        final_curvature=recs[-1]["curvature"],
        prosumer_gain=out["records"][0]["prosumer_cost"] - recs[-1]["prosumer_cost"],
        iso_gain=recs[-1]["profit"] - out["records"][0]["profit"],
    )


def fmt(v, spec=".3f"):
    if v is None:
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "NO"
    return format(v, spec)


def table(rows, noisy):
    head = ("| run | gap at round 0 | final gap | rounds to 99% | max IR increase | "
            "min profit slack | prosumer gain | ISO gain | EUE (tail) |")
    if not noisy:
        head = head.replace("| EUE (tail) |", "| max reproduction error | Gueler bound holds |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        cells = [r["name"], fmt(r["w0_gap"], ".2f"), fmt(r["final_gap"], ".4f"),
                 fmt(r["rounds_99"], "d"), fmt(r["max_ir_increase"], ".1e"),
                 fmt(r["min_profit_slack"], ".1e"), fmt(r["prosumer_gain"], ".2f"),
                 fmt(r["iso_gain"], ".2f")]
        cells += ([fmt(r["max_reproduction_error"], ".1e"), fmt(r["gueler_holds"])] if not noisy
                  else [fmt(r["mean_eue_tail"], ".2f")])
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bids_table(rows):
    head = ("| run | gap at round 0 | final gap | rounds to 99% | bid queries | max eps | "
            "min profit slack, eps form | max welfare slack, eps form | "
            "max excess distance to proximal step | max distance to model price | "
            "max distance to proximal step (kWh) | max IR increase |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in rows:
        lines.append("| " + " | ".join([
            r["name"], fmt(r["w0_gap"], ".2f"), fmt(r["final_gap"], ".4f"),
            fmt(r["rounds_99"], "d"), fmt(r["bid_queries"], "d"), fmt(r["max_price_gap"], ".1e"),
            fmt(r["min_profit_slack_eps"], ".1e"), fmt(r["max_welfare_slack_eps"], ".1e"),
            fmt(r["max_prox_distance_excess"], ".1e"),
            fmt(r["max_bid_vs_model_price"], ".1e"), fmt(r["max_reproduction_error"], ".1e"),
            fmt(r["max_ir_increase"], ".1e")]) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--price", choices=("model", "bids"), default="model",
                        help="equilibrium price from the true models (cross-check) or from bids")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--status", default="tou,flat")
    parser.add_argument("--curvatures", default=None)
    parser.add_argument("--bid-queries", type=int, default=400)
    parser.add_argument("--bid-tol", type=float, default=1e-4)
    args = parser.parse_args()
    rounds = 6 if args.quick else 25
    curvatures = (tuple(float(x) for x in args.curvatures.split(",")) if args.curvatures
                  else ((0.1, 1.0) if args.quick else (0.03, 0.1, 0.3, 1.0)))
    noises = (0.03,) if args.quick else (0.01, 0.03)
    noise_seeds = (0,) if args.quick else (0, 1)
    tag = ("quick" if args.quick else "full") + ("_bids" if args.price == "bids" else "")
    if args.seed or args.curvatures or args.status != "tou,flat":
        tag += f"_seed{args.seed}" + (f"_{args.status.replace(',', '-')}"
                                      if args.status != "tou,flat" else "")
        tag += f"_c{args.curvatures.replace(',', '-')}" if args.curvatures else ""
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    ctx = Context(seed=args.seed)
    exact, noisy, raw = [], [], {}
    for status in args.status.split(","):
        for c in curvatures:
            name = f"{status}, c={c}"
            out = run_sequence(ctx, constant(c), rounds=rounds, status=status,
                               price_source=args.price, bid_tol=args.bid_tol,
                               bid_queries=args.bid_queries)
            raw[name] = out
            exact.append(summarize(name, out))
            print(name, exact[-1], flush=True)
    if args.price == "model":   # Gaussian price errors: model prices plus noise
        for sigma in noises:
            schedules = [(f"c={c}", constant(c)) for c in curvatures]
            schedules.append(("adaptive (#9)", adaptive()))
            for label, schedule in schedules:
                runs = [run_sequence(ctx, schedule, rounds=rounds, price_noise=sigma,
                                     noise_seed=s) for s in noise_seeds]
                name = f"sigma={sigma}, {label}"
                sums = [summarize(name, out) for out in runs]
                merged = dict(sums[0])
                for key in ("final_gap", "mean_eue_tail", "prosumer_gain", "iso_gain"):
                    merged[key] = float(np.mean([s[key] for s in sums]))
                merged["rounds_99"] = (None if any(s["rounds_99"] is None for s in sums)
                                       else int(np.mean([s["rounds_99"] for s in sums])))
                merged["max_ir_increase"] = max(s["max_ir_increase"] for s in sums)
                merged["min_profit_slack"] = min(s["min_profit_slack"] for s in sums)
                noisy.append(merged)
                raw[name] = runs
                print(name, merged, flush=True)
    elapsed = time.time() - started
    source = ("from non-binding bids (black box: FISTA on the dual, exact prox of G*)"
              if args.price == "bids" else
              "from the proximal social problem with the true device models (cross-check)")
    text = [
        f"# E2: Pareto-improving tariff rounds ({tag})", "",
        f"One market day (seed {args.seed}, 40 prosumers, share 0.3, 12 outage scenarios), "
        f"{rounds} pre-day rounds. Equilibrium prices {source}. Planner social cost "
        f"W* = {ctx.w_star:.3f}. Gaps are W - W* (money per day). Run time {elapsed:.0f} s.", "",
        "## Equilibrium prices", "",
        "Checks of Theorem C2.1: max IR increase must be <= 0 (up to solver precision); "
        "min profit slack must be >= 0; reproduction error is the largest difference between "
        "the prosumers' best responses and the proximal social step (kWh).", "",
        table(exact, noisy=False), "",
        f"Strengthened forms: max of u^k - u^(k-1) + c/2 ||dq_i||^2 = "
        f"{max(r['max_ir_strong_slack'] for r in exact):.1e} (must be <= 0); max of "
        f"W^k - W^(k-1) + c sum ||dq_i||^2 = "
        f"{max(r['max_welfare_strong_slack'] for r in exact):.1e} (<= 0 with exact prices).", "",
    ]
    if args.price == "bids":
        text += ["## Price discovery from bids", "",
                 "eps = Fenchel-Young gap G(Q) + G*(lambda) - lambda'Q of the posted price at "
                 "the realized aggregate (money per day); 0 means an exact equilibrium price. "
                 "Proposition C2.4 (THEORY.md 4.1): profit change - (c/2 sum ||dq_i||^2 - eps) "
                 ">= 0; W^k - W^(k-1) + c sum ||dq_i||^2 - eps <= 0; distance to the proximal "
                 "step - sqrt(eps / c) <= 0. The distances to the model price and to the "
                 "proximal step are validation only (they use the true device models).", "",
                 bids_table(exact), ""]
    if noisy:
        text += [
            "## Price errors (Gaussian, per interval) and the adaptive curvature (#9)", "",
            "Here the profit slack is measured against the bound with the error term "
            "(lambda - g)' dQ, g the merit-order subgradient at the realized aggregate. "
            f"Averages over noise seeds {list(noise_seeds)}.", "",
            table(noisy, noisy=True), ""]
    (OUT / f"rounds_{tag}.md").write_text("\n".join(text), encoding="utf-8")
    (OUT / f"rounds_{tag}.json").write_text(json.dumps(dict(exact=exact, noisy=noisy, raw=raw,
                                                            args=vars(args)),
                                                       indent=1, default=float),
                                            encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
