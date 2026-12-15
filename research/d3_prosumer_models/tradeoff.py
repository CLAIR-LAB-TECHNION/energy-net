"""
D3-E2: the curvature trade-off of personal-reference tariffs under ISO error.

The ISO posts bill_i = lambda_hat . q_i + c/2 ||q_i - qhat_i||^2 where
  lambda_hat = lambda* + common price error (same for everybody), and
  qhat_i     = q*_i + idiosyncratic reference error e_i.
Proposition D3.3 (THEORY.md) bounds the response error per prosumer,
    ||q_i - q*_i|| <= ||e_i|| + ||lambda_hat - lambda*|| / c,
checked here with the exact QP best response (no approximation of the
quadratic charge), and in aggregate the price term is common-mode (scales with N) while
independent reference errors scale with sqrt(N). So:
  * small c: the fleet herds on price errors,
  * large c: prosumers copy the ISO's reference errors,
and the best c rises with the price error and falls with the reference error.

This script injects controlled errors into the oracle design, sweeps c, and
checks the per-prosumer bound and the location of the best c.

Run:  python -m research.d3_prosumer_models.tradeoff [--quick]
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.market import LPBestResponse, PassiveResponse, make_synthetic_market, value_capture
from energy_net.market import designs

OUT = pathlib.Path(__file__).resolve().parent / "results"
CURVATURES = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0)
REF_ERRORS = (0.0, 0.05, 0.1, 0.2)     # kWh per interval, iid per prosumer and interval
PRICE_ERRORS = (0.0, 0.01, 0.03)       # currency per kWh, common to all prosumers


def run(share=0.3, seeds=(0,), days=(0, 1, 2), n_prosumers=40, n_scenarios=24,
        ref_errors=REF_ERRORS, price_errors=PRICE_ERRORS, curvatures=CURVATURES):
    records = []
    for seed in seeds:
        market = make_synthetic_market(n_prosumers=n_prosumers, days=max(days) + 1, seed=seed,
                                       prosumer_energy_share=share)
        battery = market.population.battery
        owners = battery.capacity > 0
        # No tie-breaking perturbation: the prosumer's cost must equal the planner's for the
        # support property behind the bound. The quadratic charge is solved exactly (QP).
        br = LPBestResponse(degradation_cost=market.degradation_cost, tie_break="none",
                            quadratic="exact")
        for day in days:
            capacity = market.scenarios(day, n_scenarios, seed)
            load, pv, _ = market.day_inputs(day)
            sol = market.plan(day, capacity)
            q_star = load - pv + sol.battery
            lam = sol.marginal_cost
            cost_passive = market.outcome(day, PassiveResponse().respond(load, pv, battery, None),
                                          capacity).system_cost
            cost_opt = market.outcome(day, market.planner_response(day, sol), capacity).system_cost
            rng = np.random.default_rng([seed, day, 5])
            unit_e = rng.normal(size=q_star.shape)
            unit_l = rng.normal(size=lam.shape)
            for sig_e in ref_errors:
                q_hat = q_star + sig_e * unit_e
                for sig_l in price_errors:
                    lam_hat = lam + sig_l * unit_l
                    for c in curvatures:
                        out = market.evaluate(day, designs.personal_reference(lam_hat, q_hat, c),
                                              br, capacity)
                        q = out.response.net
                        err = np.linalg.norm(q - q_star, axis=1)
                        bound = (np.linalg.norm(q_hat - q_star, axis=1)
                                 + np.linalg.norm(lam_hat - lam) / c)
                        checked = owners & (bound > 0)
                        records.append({
                            "n": n_prosumers,
                            "seed": seed, "day": day, "sigma_ref": sig_e, "sigma_price": sig_l,
                            "c": c,
                            "value_capture": value_capture(out.system_cost, cost_passive, cost_opt),
                            "eue": out.eue,
                            "response_error_owners": float(err[owners].mean()),
                            "aggregate_error": float(np.linalg.norm((q - q_star).sum(axis=0))),
                            # With no injected error the bound is 0 and only tests solver
                            # precision; such cells are reported by their max error instead.
                            "bound_holds_share": (float(np.mean(err[checked] <= bound[checked] + 1e-4))
                                                  if checked.any() else float("nan")),
                            "bound_tightness": (float(np.median(err[checked] / bound[checked]))
                                                if checked.any() else float("nan")),
                            "bound_slack_min": float((bound - err)[owners].min()),
                            "max_error_owners": float(err[owners].max()),
                        })
        print(f"seed {seed} done", flush=True)
    return records


def table(records):
    keys = sorted({(r["sigma_ref"], r["sigma_price"]) for r in records})
    lines = ["# D3-E2: curvature trade-off under ISO errors", "",
             "Value capture (mean over days) of the personal-reference tariff with injected",
             "errors: idiosyncratic reference error sigma_ref (kWh/interval) and common price",
             "error sigma_price. Bold = best c in the row.", "",
             "| sigma_ref | sigma_price | " + " | ".join(f"c={c}" for c in CURVATURES)
             + " | best c | bound holds | median err/bound |",
             "|---|---|" + "---|" * (len(CURVATURES) + 3)]
    summary = []
    for se, sl in keys:
        rs = [r for r in records if r["sigma_ref"] == se and r["sigma_price"] == sl]
        vc = [np.mean([r["value_capture"] for r in rs if r["c"] == c]) for c in CURVATURES]
        best = int(np.argmax(vc))
        cells = [f"**{v:.3f}**" if j == best else f"{v:.3f}" for j, v in enumerate(vc)]
        if se == 0 and sl == 0:  # bound is 0: report solver precision instead
            holds = float("nan")
            check = (f"bound = 0 | max error {max(r['max_error_owners'] for r in rs):.1e} kWh")
        else:
            holds = np.mean([r["bound_holds_share"] for r in rs])
            check = f"{holds:.3f} | {np.median([r['bound_tightness'] for r in rs]):.2f}"
        lines.append(f"| {se} | {sl} | " + " | ".join(cells) + f" | {CURVATURES[best]} | {check} |")
        summary.append({"sigma_ref": se, "sigma_price": sl, "best_c": CURVATURES[best],
                        "value_capture": dict(zip(map(str, CURVATURES), map(float, vc))),
                        "bound_holds_share": float(holds)})
    return "\n".join(lines), summary


SCALING_N = (10, 40, 160)
SCALING_CURVATURES = (0.003, 0.03, 0.1, 0.3, 1.0, 3.0)


def scaling(days=(0, 1)):
    """D3.6: at fixed adoption share, reference errors should matter less as N grows."""
    records = []
    for n in SCALING_N:
        records += run(seeds=(0,), days=days, n_prosumers=n, ref_errors=(0.2,),
                       price_errors=(0.0, 0.01), curvatures=SCALING_CURVATURES)
    lines = ["# D3-E2b: fleet-size scaling at fixed adoption share (sigma_ref = 0.2)", "",
             "Value capture of the personal reference; the system (base load, fleet) scales with N.",
             "Prediction (THEORY D3.6): idiosyncratic reference errors average out like sqrt(N),",
             "so large curvatures lose less as N grows. The relative aggregate error is also shown.", "",
             "| N | sigma_price | " + " | ".join(f"c={c}" for c in SCALING_CURVATURES)
             + " | rel. aggregate error at c=1 |", "|---|---|" + "---|" * (len(SCALING_CURVATURES) + 1)]
    for n in SCALING_N:
        for sl in (0.0, 0.01):
            rs = [r for r in records if r["n"] == n and r["sigma_price"] == sl]
            vc = [np.mean([r["value_capture"] for r in rs if r["c"] == c]) for c in SCALING_CURVATURES]
            agg = np.mean([r["aggregate_error"] / r["n"] for r in rs if r["c"] == 1.0])
            lines.append(f"| {n} | {sl} | " + " | ".join(f"{v:.3f}" for v in vc) + f" | {agg:.3f} |")
    return "\n".join(lines), records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--scaling", action="store_true", help="run the fleet-size sweep (D3.6)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    if args.scaling:
        text, records = scaling()
        (OUT / "tradeoff_scaling.json").write_text(json.dumps({"records": records}, indent=1))
        (OUT / "tradeoff_scaling.md").write_text(text, encoding="utf-8")
        print(text)
        print(f"done in {time.time() - t0:.0f}s")
        return
    records = run(seeds=(0,), days=(0,)) if args.quick else run(seeds=(0, 1), days=(0, 1, 2))
    text, summary = table(records)
    tag = "quick" if args.quick else "full"
    (OUT / f"tradeoff_{tag}.json").write_text(json.dumps({"records": records, "summary": summary},
                                                        indent=1))
    (OUT / f"tradeoff_{tag}.md").write_text(text, encoding="utf-8")
    print(text)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
