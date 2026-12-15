"""
E2: tariff designs on the heterogeneous synthetic market (D1 substrate).

Each design is evaluated on the same days and outage scenarios (common
random numbers) against exact LP best-responding prosumers. The uniform
family gets generous baselines:
  * the planner's marginal-cost price (ideal dynamic pricing),
  * a damped price iteration (what a day-to-day learning uniform ISO
    converges towards), keeping the best iterate,
  * uniform curvature with c tuned on the same day (oracle-tuned),
  * a fixed three-level TOU tariff.
Differentiated designs: staggered groups (K = 2, 4, 8) and personal
reference tariffs (oracle references from the planner).

Run:  python -m research.d2_price_of_uniformity.compare_designs [--quick]
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.market import (
    LPBestResponse,
    PassiveResponse,
    make_synthetic_market,
    summarize,
    value_capture,
)
from energy_net.market import designs

OUT = pathlib.Path(__file__).resolve().parent / "results"
CURVATURES = (0.003, 0.01, 0.03, 0.1, 0.3)
REFERENCE_CURVATURES = (0.03, 0.1, 0.3)
GROUP_SIZES = (1, 2, 4, 8, 16)


def expected_marginal_price(outcome, cap):
    return np.minimum(outcome.dispatch.marginal_price, cap).mean(axis=0)


def evaluate_day(market, day, n_scenarios=32, seed=0, iterations=8, damping=0.3,
                 price_noise=0.02):
    capacity = market.scenarios(day, n_scenarios, seed)
    load, pv, _ = market.day_inputs(day)
    battery = market.population.battery
    n, t = load.shape
    best_response = LPBestResponse(degradation_cost=market.degradation_cost, quadratic="pwl")
    voll = market.fleet.voll

    results = {}
    passive = market.outcome(day, PassiveResponse().respond(load, pv, battery, None), capacity)
    solution = market.plan(day, capacity)
    optimum = market.outcome(day, market.planner_response(day, solution), capacity)
    price = solution.marginal_cost
    results["passive"] = summarize(passive)
    results["optimum"] = summarize(optimum)

    reference_bills = None

    def run(name, tariffs, model=best_response):
        outcome = market.evaluate(day, tariffs, model, capacity)
        results[name] = summarize(outcome, reference_bills=reference_bills)
        return outcome

    reference_bills = run("uniform_mc", designs.uniform_marginal_cost(n, price)).bills
    run("uniform_mc_random_ties", designs.uniform_marginal_cost(n, price),
        LPBestResponse(degradation_cost=market.degradation_cost, tie_break="random", seed=day,
                       quadratic="pwl"))
    run("tou", designs.time_of_use(n, t))

    # Damped price iteration (uniform): p <- (1 - a) p + a * E[marginal price | responses]
    p = price.copy()
    best_name, best_cost = None, np.inf
    for it in range(iterations):
        outcome = market.evaluate(day, designs.uniform_marginal_cost(n, p), best_response, capacity)
        if outcome.system_cost < best_cost:
            best_cost, best_metrics = outcome.system_cost, summarize(outcome)
        p = (1 - damping) * p + damping * expected_marginal_price(outcome, voll)
    results["uniform_iterated_best"] = best_metrics

    best_cost = np.inf
    for c in CURVATURES:
        outcome = market.evaluate(day, designs.uniform_quadratic(n, price, c), best_response, capacity)
        if outcome.system_cost < best_cost:
            best_cost, best_metrics = outcome.system_cost, summarize(outcome)
            best_metrics["curvature"] = c
    results["uniform_quadratic_best"] = best_metrics

    for k in (2, 8):
        run(f"groups_{k}", designs.staggered_groups(price, k, designs.balanced_assignment(battery, k)))

    reference_net = load - pv + solution.battery
    for c in REFERENCE_CURVATURES:
        run(f"personal_ref_c{c}", designs.personal_reference(price, reference_net, c))
    for k in GROUP_SIZES:
        labels = designs.cluster_assignment(reference_net, k, seed=day)
        run(f"group_ref_{k}", designs.group_reference(price, reference_net, labels, 0.1))

    # Robustness: the same small common error on the posted marginal price.
    noise = np.random.default_rng([seed, day, 99]).normal(0.0, price_noise, t)
    run("uniform_mc_noisy", designs.uniform_marginal_cost(n, price + noise),
        LPBestResponse(degradation_cost=market.degradation_cost, tie_break="random", seed=day,
                       quadratic="pwl"))
    run("groups_8_noisy", designs.staggered_groups(price + noise, 8,
                                                   designs.balanced_assignment(battery, 8)))
    run("personal_ref_c0.1_noisy", designs.personal_reference(price + noise, reference_net, 0.1))

    cost_passive = results["passive"]["system_cost"]
    cost_opt = results["optimum"]["system_cost"]
    for name, metrics in results.items():
        metrics["value_capture"] = value_capture(metrics["system_cost"], cost_passive, cost_opt)
    return results


def run_grid(shares, seeds, days, n_prosumers, **kwargs):
    records = []
    for share in shares:
        for seed in seeds:
            market = make_synthetic_market(n_prosumers=n_prosumers, days=days, seed=seed,
                                           prosumer_energy_share=share)
            for day in range(days):
                t0 = time.time()
                per_design = evaluate_day(market, day, seed=seed, **kwargs)
                for design, metrics in per_design.items():
                    records.append({"share": share, "seed": seed, "day": day, "design": design,
                                    **metrics})
                print(f"share={share} seed={seed} day={day} ({time.time() - t0:.1f}s) "
                      f"capture uniform_mc={per_design['uniform_mc']['value_capture']:.2f} "
                      f"group_ref_4={per_design['group_ref_4']['value_capture']:.2f} "
                      f"ref0.1={per_design['personal_ref_c0.1']['value_capture']:.2f}", flush=True)
    return records


def aggregate(records, keys=("value_capture", "system_cost", "eue", "lole_hours", "cvar_shed",
                             "peak", "par", "iso_surplus", "jain_effective_price", "mean_bill",
                             "mean_bill_change", "share_worse_off", "max_bill_increase")):
    table = {}
    for r in records:
        table.setdefault((r["share"], r["design"]), []).append(r)
    rows = []
    for (share, design), rs in sorted(table.items()):
        row = {"share": share, "design": design, "n": len(rs)}
        for key in keys:
            vals = np.array([x.get(key, np.nan) for x in rs], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                row[key] = float(vals.mean())
                row[key + "_se"] = float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
        rows.append(row)
    return rows


ORDER = ["passive", "tou", "uniform_mc", "uniform_mc_random_ties", "uniform_iterated_best",
         "uniform_quadratic_best", "groups_2", "groups_8", "group_ref_1", "group_ref_2",
         "group_ref_4", "group_ref_8", "group_ref_16", "personal_ref_c0.03",
         "personal_ref_c0.1", "personal_ref_c0.3", "uniform_mc_noisy", "groups_8_noisy",
         "personal_ref_c0.1_noisy", "optimum"]


def to_markdown(rows):
    lines = []
    for share in sorted({r["share"] for r in rows}):
        lines += [f"### Prosumer energy share {share}", "",
                  "| design | value capture | system cost | EUE (kWh/day) | LOLE (h/day) | "
                  "CVaR95 shed | peak | PAR | ISO surplus | share worse off vs uniform_mc |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        sub = {r["design"]: r for r in rows if r["share"] == share}
        for design in ORDER:
            if design not in sub:
                continue
            r = sub[design]
            fmt = lambda k: (f"{r[k]:.3g} ± {r[k + '_se']:.2g}" if k in r else "")
            lines.append(f"| {design} | {fmt('value_capture')} | {fmt('system_cost')} | {fmt('eue')} | "
                         f"{fmt('lole_hours')} | {fmt('cvar_shed')} | {fmt('peak')} | {fmt('par')} | "
                         f"{fmt('iso_surplus')} | {fmt('share_worse_off')} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.quick:
        records = run_grid(shares=(0.1, 0.3), seeds=(0,), days=2, n_prosumers=30)
    else:
        records = run_grid(shares=(0.05, 0.1, 0.2, 0.3), seeds=(0, 1, 2), days=7, n_prosumers=40)
    rows = aggregate(records)
    tag = "quick" if args.quick else "full"
    (OUT / f"compare_designs_{tag}.json").write_text(json.dumps({"records": records,
                                                                 "summary": rows}, indent=1))
    text = "# E2: design comparison (mean ± s.e. over seeds × days)\n\n" + to_markdown(rows)
    (OUT / f"compare_designs_{tag}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
