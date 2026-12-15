"""Checks of the general prosumer model against the battery-only substrate and Lemma 0."""

import numpy as np
import pytest

from energy_net.market.factory import make_synthetic_market
from energy_net.market.planner import plan
from energy_net.market.pricing import PersonalTariffs
from energy_net.market.response import LPBestResponse

from .devices import sample_prosumers
from .response import Tariff, best_response, position_cost
from .social import Dispatch, NetBilling, solve_social

pytest.importorskip("clarabel")


def _market(n=6, seed=0):
    m = make_synthetic_market(n_prosumers=n, days=2, seed=seed)
    load, pv, base = m.day_inputs(0)
    return m, load, pv, base


def test_battery_only_matches_substrate_qp():
    m, load, pv, _ = _market()
    pros = sample_prosumers(load, pv, m.population.battery, mix={"flex": False, "curt": False,
                                                                 "gen": False})
    rng = np.random.default_rng(0)
    buy = 0.2 + 0.3 * rng.random((len(pros), load.shape[1]))
    c = 0.05
    tariffs = PersonalTariffs(buy, buy.copy(), np.full(len(pros), c))
    ref = LPBestResponse(degradation_cost=0.01, tie_break="none", quadratic="exact").respond(
        load, pv, m.population.battery, tariffs)
    for i, p in enumerate(pros):
        r = best_response(p, Tariff(buy=buy[i], curvature=c))
        assert np.allclose(r.q, ref.net[i], atol=1e-5)


def test_planner_matches_substrate_planner():
    m, load, pv, base = _market()
    cap = m.scenarios(0, 6)
    pros = sample_prosumers(load, pv, m.population.battery, mix={"flex": False, "curt": False,
                                                                 "gen": False})
    out = Dispatch(cap, m.fleet.costs, m.fleet.voll, base)
    sol = solve_social(pros, out)
    ref = plan(load - pv, base, m.population.battery, cap, m.fleet.costs, m.fleet.voll,
               degradation_cost=0.01)
    assert abs(sol.social_cost - ref.expected_cost) <= 1e-5 * max(1.0, abs(ref.expected_cost))


@pytest.mark.parametrize("outside_kind", ["dispatch", "netbilling"])
def test_prox_round_is_implemented_by_posted_price(outside_kind):
    """Theorem 3(c): the proximal social optimum is every prosumer's best response."""
    m, load, pv, base = _market(n=5)
    pros = sample_prosumers(load, pv, m.population.battery, seed=1)
    t = load.shape[1]
    if outside_kind == "dispatch":
        out = Dispatch(m.scenarios(0, 4), m.fleet.costs, m.fleet.voll, base)
    else:
        tou = np.where((np.arange(t) >= 34) & (np.arange(t) < 42), 0.45, 0.2)
        out = NetBilling(buy=tou, sell=0.6 * tou)
    c = 0.08
    reference = np.stack([p.scheduled for p in pros])
    sol = solve_social(pros, out, curvature=c, reference=reference)
    if outside_kind == "netbilling":
        assert np.all(sol.price <= out.buy + 1e-6) and np.all(sol.price >= out.sell - 1e-6)
    for i, p in enumerate(pros):
        r = best_response(p, Tariff(buy=sol.price, curvature=c, reference=reference[i]))
        assert np.allclose(r.q, sol.q[i], atol=1e-4)


def test_position_cost_is_convex():
    """Lemma 0: f(q) is convex (midpoint check between best responses to two tariffs)."""
    m, load, pv, _ = _market(n=3)
    pros = sample_prosumers(load, pv, m.population.battery, seed=2)
    t = load.shape[1]
    rng = np.random.default_rng(3)
    for p in pros:
        a = best_response(p, Tariff(buy=0.1 + 0.5 * rng.random(t), curvature=0.05)).q
        b = best_response(p, Tariff(buy=0.1 + 0.5 * rng.random(t), curvature=0.05)).q
        fa, fb, fm = position_cost(p, a), position_cost(p, b), position_cost(p, 0.5 * (a + b))
        assert fm <= 0.5 * (fa + fb) + 1e-6
