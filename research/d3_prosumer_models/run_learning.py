"""
D3-E1: value of learning per-prosumer models from usage vectors.

Timeline per (seed, adoption share):
  days [0, F)          flat tariff (batteries idle -> net load identifiable)
  days [F, F + H)      status-quo TOU tariff (batteries react -> battery identifiable)
  days [F + H, end)    test: the ISO posts tariffs designed from its models

ISO information levels:
  * oracle       true per-prosumer net load and batteries
  * individual   models learned from per-prosumer usage vectors (D3)
  * aggregate    models learned from the aggregate usage only
Prosumers always respond with their true model (exact LP best response).

Also compares the ISO's forecast of aggregate demand under the posted
(new) tariff: bottom-up structural simulation vs a top-down gradient
boosting model trained on the historical aggregate (price as a feature).

Variants (``--variant``) stress what the ISO can learn:
  base        catalog batteries, perfect-foresight prosumers
  noisy       prosumers plan on noisy forecasts; noisier, less predictable load
  continuous  battery sizes/efficiencies off the ISO's catalog (continuous fit)
  short       3 flat + 3 TOU history days instead of 10 + 7
  hard        all of the above

Run:  python -m research.d3_prosumer_models.run_learning [--quick] [--variant hard|all]
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.market import (
    BatteryFleet,
    LPBestResponse,
    PassiveResponse,
    PersonalTariffs,
    make_synthetic_market,
    plan,
    summarize,
    value_capture,
)
from energy_net.market import designs
from research.d3_prosumer_models.estimation import (
    BatteryCatalog,
    fit_batteries,
    fit_net_load,
)

OUT = pathlib.Path(__file__).resolve().parent / "results"
CURVATURES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)
FLAT_PRICE = 0.25

_NOISY = dict(forecast_noise=0.15, population=dict(load_noise=0.25, daily_noise=0.2))
_CONTINUOUS = dict(catalog="continuous", population=dict(battery_sizes=None, efficiency_spread=0.05))
_SHORT = dict(flat_days=3, tou_days=3)
VARIANTS = {
    "base": {},
    "noisy": _NOISY,
    "continuous": _CONTINUOUS,
    "short": _SHORT,
    "hard": dict(forecast_noise=0.15, catalog="continuous", flat_days=3, tou_days=3,
                 population={**_NOISY["population"], **_CONTINUOUS["population"]}),
}


def clearness_of(market):
    """Utility solar's daily availability peak = the public clearness index."""
    solar = market.fleet.units[0]
    t = market.steps_per_day
    profile = np.asarray(solar.profile).reshape(-1, t)
    return profile.max(axis=1)


def simulate_history(market, days, tariff_fn, model):
    usage, posted = [], []
    for d in days:
        load, pv, _ = market.day_inputs(d)
        tariffs = tariff_fn(d)
        usage.append(model.respond(load, pv, market.population.battery, tariffs).net)
        posted.append(tariffs)
    return np.stack(usage, axis=1), posted  # [N, D, T]


def fit_aggregate_battery(agg_usage, tariffs, agg_net, totals, ratios, degradation):
    """Grid inverse fit of one representative battery to aggregate usage."""
    model = LPBestResponse(degradation_cost=degradation, quadratic="pwl")
    best, best_err = None, np.inf
    for total in totals:
        for ratio in ratios:
            if total <= 0:
                fleet = BatteryFleet.build([0.0], [0.0])
            else:
                fleet = BatteryFleet.build([total], [ratio * total], [ratio * total], 0.95, 0.95,
                                           [0.5 * total])
            err = 0.0
            for d in range(agg_usage.shape[0]):
                one = PersonalTariffs(tariffs[d].buy[:1], tariffs[d].sell[:1], np.zeros(1))
                nl = agg_net[d][None, :]
                sim = model.respond(np.maximum(nl, 0), np.maximum(-nl, 0), fleet, one).net[0]
                err += float(((sim - agg_usage[d]) ** 2).sum())
            if err < best_err:
                best, best_err = fleet, err
    return best


def topdown_forecaster(history_agg, history_prices, history_clear):
    """Gradient boosting on (slot, clearness, own price, price rank) -> aggregate demand."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    def features(prices, clear):
        t = prices.shape[0]
        rank = prices.argsort().argsort() / (t - 1)
        rel = prices - prices.mean()
        return np.column_stack([np.arange(t), np.full(t, clear), prices, rank, rel])

    x = np.concatenate([features(p, c) for p, c in zip(history_prices, history_clear)])
    y = np.concatenate(history_agg)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05).fit(x, y)
    return lambda prices, clear: model.predict(features(prices, clear))


def run_config(share, seed, n_prosumers=40, flat_days=10, tou_days=7, test_days=7,
               n_scenarios=24, clearness_noise=0.05, forecast_noise=0.0, catalog="products",
               population=None):
    total_days = flat_days + tou_days + test_days
    market = make_synthetic_market(n_prosumers=n_prosumers, days=total_days, seed=seed,
                                   prosumer_energy_share=share, **(population or {}))
    n, t = market.n, market.steps_per_day
    truth = market.population.battery
    # The real prosumers (possibly with imperfect foresight) ...
    # quadratic="pwl" reproduces the reported tables (16-segment approximation of the
    # quadratic charge); the default is the exact QP.
    br = LPBestResponse(degradation_cost=market.degradation_cost, forecast_noise=forecast_noise,
                        seed=seed, quadratic="pwl")
    # ... and the ISO's model of them (always rational, perfect foresight).
    iso_model = LPBestResponse(degradation_cost=market.degradation_cost, quadratic="pwl")
    rng = np.random.default_rng([seed, 11])
    clear_true = clearness_of(market)
    clear_obs = np.clip(clear_true + rng.normal(0, clearness_noise, total_days), 0.0, 1.0)

    flat = list(range(flat_days))
    tou = list(range(flat_days, flat_days + tou_days))
    test = list(range(flat_days + tou_days, total_days))
    usage_flat, _ = simulate_history(market, flat, lambda d: designs.flat(n, t, FLAT_PRICE), br)
    usage_tou, tou_tariffs = simulate_history(market, tou, lambda d: designs.time_of_use(n, t), br)

    # ---- individual (D3) models
    t0 = time.time()
    net_model = fit_net_load(usage_flat, clear_obs[flat])
    net_hat_tou = np.stack([net_model.predict(clear_obs[d]) for d in tou], axis=1)
    catalog = BatteryCatalog.continuous() if catalog == "continuous" else BatteryCatalog()
    estimate = fit_batteries(usage_tou, tou_tariffs, net_hat_tou, catalog, market.degradation_cost)
    sizes_hat = estimate.sizes
    fleet_hat = estimate.fleet(catalog)
    fit_seconds = time.time() - t0

    # ---- aggregate-only models
    agg_flat = usage_flat.sum(axis=0)
    agg_model = fit_net_load(agg_flat[None], clear_obs[flat])
    agg_net_tou = np.stack([agg_model.predict(clear_obs[d])[0] for d in tou])
    total_cap = truth.capacity.sum()
    agg_fleet = fit_aggregate_battery(usage_tou.sum(axis=0), tou_tariffs, agg_net_tou,
                                      totals=np.linspace(0, 2 * total_cap, 21),
                                      ratios=(0.15, 0.2, 0.25), degradation=market.degradation_cost)

    # ---- top-down forecaster trained on the historical aggregate
    hist_days = flat + tou
    hist_prices = [np.full(t, FLAT_PRICE)] * flat_days + [tt.buy[0] for tt in tou_tariffs]
    hist_agg = [np.concatenate([usage_flat, usage_tou], axis=1).sum(axis=0)[j]
                for j in range(len(hist_days))]
    topdown = topdown_forecaster(hist_agg, hist_prices, clear_obs[hist_days])

    owners = truth.capacity > 0
    diagnostics = {
        "battery_size_accuracy": float(np.mean(np.isclose(sizes_hat, truth.capacity))),
        "battery_owner_accuracy": float(np.mean((sizes_hat > 0) == owners)),
        "battery_size_mae": float(np.abs(sizes_hat - truth.capacity).mean()),
        "efficiency_mae_owners": float(np.abs(estimate.efficiency - truth.charge_efficiency)[owners].mean())
        if owners.any() else 0.0,
        "net_load_mae_test": float(np.mean([np.abs(net_model.predict(clear_obs[d])
                                                   - np.subtract(*market.day_inputs(d)[:2])).mean()
                                            for d in test])),
        "battery_capacity_total_true": float(total_cap),
        "battery_capacity_total_individual": float(fleet_hat.capacity.sum()),
        "battery_capacity_total_aggregate": float(agg_fleet.capacity.sum()),
        "fit_seconds": fit_seconds,
    }

    records = []
    for d in test:
        capacity = market.scenarios(d, n_scenarios, seed)
        load, pv, base = market.day_inputs(d)
        net_true = load - pv
        net_hat = net_model.predict(clear_obs[d])
        agg_net_hat = agg_model.predict(clear_obs[d])
        costs, voll, deg = market.fleet.costs, market.fleet.voll, market.degradation_cost

        sol_true = plan(net_true, base, truth, capacity, costs, voll, deg)
        sol_ind = plan(net_hat, base, fleet_hat, capacity, costs, voll, deg)
        sol_agg = plan(agg_net_hat, base, agg_fleet, capacity, costs, voll, deg)
        ref_true = net_true + sol_true.battery
        ref_ind = net_hat + sol_ind.battery
        ref_agg = np.tile((agg_net_hat + sol_agg.battery) / n, (n, 1))

        passive = market.outcome(d, PassiveResponse().respond(load, pv, truth, None), capacity)
        optimum = market.outcome(d, market.planner_response(d, sol_true), capacity)
        day_designs = {
            "tou": designs.time_of_use(n, t),
            "aggregate_uniform_mc": designs.uniform_marginal_cost(n, sol_agg.marginal_cost),
            "individual_uniform_mc": designs.uniform_marginal_cost(n, sol_ind.marginal_cost),
            "aggregate_uniform_ref_c0.1": designs.personal_reference(sol_agg.marginal_cost, ref_agg, 0.1),
            "oracle_personal_ref_c0.1": designs.personal_reference(sol_true.marginal_cost, ref_true, 0.1),
        }
        flexible = (sizes_hat > 0).astype(float)  # the ISO's belief of who can respond
        for c in CURVATURES:
            day_designs[f"aggregate_uniform_quadratic_c{c}"] = designs.uniform_quadratic(
                n, sol_agg.marginal_cost, c)
            day_designs[f"individual_personal_ref_c{c}"] = designs.personal_reference(
                sol_ind.marginal_cost, ref_ind, c)
            # Deviation charge only for (estimated) battery owners; the rest pay lambda.
            day_designs[f"individual_flex_ref_c{c}"] = designs.personal_reference(
                sol_ind.marginal_cost, ref_ind, c * flexible)
        row = {"passive": summarize(passive), "optimum": summarize(optimum)}
        # Bills are compared with the uniform marginal-cost tariff of the same ISO.
        reference_bills = market.evaluate(d, day_designs["individual_uniform_mc"], br, capacity).bills
        for name, tariffs in day_designs.items():
            outcome = market.evaluate(d, tariffs, br, capacity)
            metrics = summarize(outcome, reference_bills=reference_bills)
            realized = outcome.aggregate
            if name.startswith("individual") or name == "tou":
                sim = iso_model.respond(np.maximum(net_hat, 0), np.maximum(-net_hat, 0), fleet_hat,
                                        tariffs)
                bottom_up = base + sim.net.sum(axis=0)
                metrics["forecast_mae_bottom_up"] = float(np.abs(bottom_up - realized).mean())
                metrics["forecast_peak_error_bottom_up"] = float(bottom_up.max() - realized.max())
            if name.startswith("aggregate"):
                # The aggregate ISO's structural forecast: its representative battery under the
                # uniform tariff (N identical shares of a quadratic c become c / N in aggregate).
                rep = PersonalTariffs(tariffs.buy[:1], tariffs.sell[:1], tariffs.quadratic[:1] / n)
                nl = agg_net_hat[0][None, :]
                sim = iso_model.respond(np.maximum(nl, 0), np.maximum(-nl, 0), agg_fleet, rep).net[0]
                metrics["forecast_mae_aggregate_structural"] = float(np.abs(base + sim - realized).mean())
            td = topdown(tariffs.buy.mean(axis=0), clear_obs[d])
            metrics["forecast_mae_top_down"] = float(np.abs(td - (realized - base)).mean())
            row[name] = metrics
        cp, co = row["passive"]["system_cost"], row["optimum"]["system_cost"]
        for name, metrics in row.items():
            metrics["value_capture"] = value_capture(metrics["system_cost"], cp, co)
            records.append({"share": share, "seed": seed, "day": d, "design": name, **metrics})
    return records, diagnostics


def summarize_records(records):
    groups = {}
    for r in records:
        groups.setdefault((r["share"], r["design"]), []).append(r)
    rows = []
    for (share, design), rs in sorted(groups.items()):
        row = {"share": share, "design": design}
        for key in ("value_capture", "eue", "lole_hours", "cvar_shed", "peak",
                    "forecast_mae_bottom_up", "forecast_mae_aggregate_structural",
                    "forecast_mae_top_down", "share_worse_off",
                    "max_bill_increase", "mean_bill_change"):
            vals = np.array([r.get(key, np.nan) for r in rs], dtype=float)
            vals = vals[np.isfinite(vals)]
            if vals.size:
                row[key] = float(vals.mean())
                row[key + "_se"] = float(vals.std(ddof=1) / np.sqrt(vals.size)) if vals.size > 1 else 0.0
        rows.append(row)
    return rows


def markdown(rows, diagnostics, variant="base"):
    lines = [f"# D3-E1: learning prosumer models from usage vectors (variant: {variant})", "",
             f"Settings: `{json.dumps(VARIANTS[variant])}`", "",
             "Mean ± s.e. over seeds × test days. Value capture = share of the planner's",
             "flexibility value achieved (1 = first-best, 0 = batteries unused).", ""]
    for share in sorted({r["share"] for r in rows}):
        lines += [f"## Prosumer energy share {share}", "",
                  "| design | value capture | EUE | LOLE (h/day) | CVaR95 shed | peak | "
                  "fcst MAE bottom-up | fcst MAE agg-structural | fcst MAE top-down | "
                  "share worse off | max bill increase |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in [r for r in rows if r["share"] == share]:
            f = lambda k: f"{r[k]:.3g} ± {r[k + '_se']:.2g}" if k in r else ""
            lines.append(f"| {r['design']} | {f('value_capture')} | {f('eue')} | {f('lole_hours')} | "
                         f"{f('cvar_shed')} | {f('peak')} | {f('forecast_mae_bottom_up')} | "
                         f"{f('forecast_mae_aggregate_structural')} | "
                         f"{f('forecast_mae_top_down')} | {f('share_worse_off')} | "
                         f"{f('max_bill_increase')} |")
        lines.append("")
    lines += ["## Identification diagnostics", "", "```", json.dumps(diagnostics, indent=1), "```"]
    return "\n".join(lines)


def run_variant(variant, quick):
    configs = [(0.3, 0)] if quick else [(s, seed) for s in (0.1, 0.3, 0.5) for seed in (0, 1, 2)]
    records, diagnostics = [], {}
    for share, seed in configs:
        t0 = time.time()
        recs, diag = run_config(share, seed, test_days=3 if quick else 7, **VARIANTS[variant])
        records += recs
        diagnostics[f"share={share},seed={seed}"] = diag
        print(f"[{variant}] share={share} seed={seed} done in {time.time() - t0:.0f}s: {diag}",
              flush=True)
    rows = summarize_records(records)
    tag = f"{variant}_{'quick' if quick else 'full'}"
    (OUT / f"learning_{tag}.json").write_text(json.dumps({"variant": variant, "settings": VARIANTS[variant],
                                                         "records": records, "summary": rows,
                                                         "diagnostics": diagnostics}, indent=1))
    text = markdown(rows, diagnostics, variant)
    (OUT / f"learning_{tag}.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--variant", default="base", choices=list(VARIANTS) + ["all"])
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    for variant in (VARIANTS if args.variant == "all" else [args.variant]):
        run_variant(variant, args.quick)


if __name__ == "__main__":
    main()
