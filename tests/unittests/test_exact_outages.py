"""ExactOutages: exact expectation, slopes, QP representation, and the outage chain."""

import numpy as np

from energy_net.market import make_synthetic_market
from energy_net.market.exact_outages import ExactOutages, OutageChain
from energy_net.market.generation import economic_dispatch
from research.n0_prosumer_model.devices import sample_prosumers
from research.n0_prosumer_model.social import solve_social


def _setup(seed=0, n=6):
    market = make_synthetic_market(n_prosumers=n, days=3, seed=seed)
    load, pv, base = market.day_inputs(1)
    return market, load, pv, base


def test_cost_slopes_and_eue_match_full_enumeration():
    market, load, pv, base = _setup()
    g = ExactOutages(market.fleet, 1, 48, base)
    assert np.allclose(g.weights.sum(axis=0), 1)
    total = (load - pv).sum(axis=0) * 1.7
    d = economic_dispatch(base + total, g.capacity, g.costs, g.voll)
    assert np.allclose(g.weights[:, 0] @ (d.generation_cost + g.voll * d.shed), g.cost_t(total))
    assert np.isclose(g.weights[:, 0] @ d.shed.sum(axis=1), g.eue(total))
    left, right = g.slopes(total)
    h = 1e-5
    assert np.all(left <= right + 1e-12)
    assert np.allclose((g.cost_t(total + h) - g.cost_t(total)) / h, right, atol=1e-4)


def test_enumeration_matches_unit_by_unit_sampling():
    market, load, pv, base = _setup()
    g = ExactOutages(market.fleet, 1, 48, base)
    total = (load - pv).sum(axis=0)
    cap = market.fleet.capacity_scenarios(1, 48, 20000, seed=3)
    d = economic_dispatch(base + total, cap, market.fleet.costs, g.voll)
    costs = (d.generation_cost + g.voll * d.shed).sum(axis=1)
    assert abs(costs.mean() - g.cost(total)) < 4 * costs.std() / np.sqrt(costs.size)


def test_qp_value_equals_exact_cost_and_price_is_a_subgradient():
    market, load, pv, base = _setup(n=6)
    chain = OutageChain(market.fleet, 3, seed=1)
    g = ExactOutages(market.fleet, 1, 48, base, chain.p_down[1])
    ps = sample_prosumers(load, pv, market.population.battery, seed=0)
    sol = solve_social(ps, g)
    left, right = g.slopes(sol.total, tol=1e-4)
    assert np.all(sol.price >= left - 1e-5) and np.all(sol.price <= right + 1e-5)
    # optimality: no feasible step along random directions towards other solutions improves W
    other = solve_social(ps, g, curvature=1.0, reference=np.stack([p.scheduled for p in ps]))
    assert sol.social_cost <= other.social_cost + 1e-6


def test_segments_reproduce_the_cost():
    market, load, pv, base = _setup()
    g = ExactOutages(market.fleet, 1, 48, base)
    total = (load - pv).sum(axis=0)
    for t, (length, slope) in enumerate(g.segments()):
        assert np.all(np.diff(slope) > 0)
        for x in np.linspace(0.0, 1.5 * g.cum[:, -1, t].max(), 9):
            value, left = 0.0, x
            for l, s in zip(length, slope):
                value += s * min(left, l)
                left -= min(left, l)
            shifted = total.copy()
            shifted[t] = x - base[t]
            assert abs(value - g.cost_t(shifted)[t]) < 1e-9


def test_outage_chain_keeps_the_long_run_rate_and_persists():
    market, *_ = _setup()
    chain = OutageChain(market.fleet, 40000, seed=0)
    rate = np.array([u.outage_rate for u in market.fleet.units])
    assert np.allclose(chain.down.mean(axis=0), rate, atol=0.01)
    d = chain.down[:, 1]
    assert abs(d[1:][d[:-1]].mean() - 2 / 3) < 0.05


def test_probabilities_by_interval_match_one_interval_at_a_time():
    market = make_synthetic_market(n_prosumers=5, days=1, seed=1, units_per_class=2)
    fleet, rng = market.fleet, np.random.default_rng(0)
    nominal = fleet.nominal_capacity(0, 48)[:, 20:26]
    p = rng.uniform(0, 0.3, nominal.shape)
    base = 0.8 * nominal.sum(0)
    grid = ExactOutages(fleet, 0, 6, base, p, nominal)
    for t in range(6):
        one = ExactOutages(fleet, 0, 1, base[[t]], p[:, t], nominal[:, [t]])
        assert np.isclose(grid.cost_t(np.zeros(6))[t], one.cost(np.zeros(1)))
        assert np.isclose(grid.price(np.zeros(6))[t], one.price(np.zeros(1))[0])
