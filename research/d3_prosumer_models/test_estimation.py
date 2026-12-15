"""Tests of the D3 estimators (run: python -m pytest research -q)."""

import numpy as np

from energy_net.market import LPBestResponse, make_synthetic_market
from energy_net.market import designs
from research.d3_prosumer_models.estimation import BatteryCatalog, fit_batteries, fit_net_load


def test_fit_net_load_recovers_linear_weather_response():
    rng = np.random.default_rng(0)
    n, days, t = 5, 40, 8
    intercept, slope = rng.normal(size=(n, t)), rng.normal(size=(n, t))
    k = rng.uniform(0.2, 1.0, days)
    usage = intercept[:, None, :] + slope[:, None, :] * k[None, :, None]
    model = fit_net_load(usage, k, ridge=0.0)
    np.testing.assert_allclose(model.intercept, intercept, atol=1e-9)
    np.testing.assert_allclose(model.slope, slope, atol=1e-9)


def _tou_history(catalog_sizes, days=3, **population):
    market = make_synthetic_market(n_prosumers=10, days=days, seed=4,
                                   battery_sizes=catalog_sizes, **population)
    n, t = market.n, market.steps_per_day
    br = LPBestResponse(degradation_cost=market.degradation_cost)
    usage, nets, tariffs = [], [], []
    for d in range(days):
        load, pv, _ = market.day_inputs(d)
        tou = designs.time_of_use(n, t)
        usage.append(br.respond(load, pv, market.population.battery, tou).net)
        nets.append(load - pv)
        tariffs.append(tou)
    return market, np.stack(usage, axis=1), np.stack(nets, axis=1), tariffs


def test_catalog_batteries_are_identified_exactly_from_usage():
    market, usage, nets, tariffs = _tou_history((5.0, 10.0, 13.5))
    estimate = fit_batteries(usage, tariffs, nets, BatteryCatalog(), market.degradation_cost)
    np.testing.assert_allclose(estimate.sizes, market.population.battery.capacity)


def test_continuous_batteries_are_identified_approximately():
    market, usage, nets, tariffs = _tou_history(None, efficiency_spread=0.05)
    estimate = fit_batteries(usage, tariffs, nets, BatteryCatalog.continuous(),
                             market.degradation_cost)
    truth = market.population.battery
    assert np.all((estimate.sizes > 0) == (truth.capacity > 0))
    assert np.abs(estimate.sizes - truth.capacity).max() < 1.0
