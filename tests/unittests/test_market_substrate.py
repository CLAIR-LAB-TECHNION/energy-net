"""Tests of the multi-prosumer market substrate (energy_net.market)."""

import ast
import pathlib

import numpy as np
import pytest

from energy_net.grid_entities.prosumer.prosumer_classes import BatteryLimits
from energy_net.grid_entities.prosumer.prosumer_dynamics import prosumer_transition
from energy_net.grid_entities.storage.battery_dynamics import DeterministicBattery
from energy_net.market import (
    BatteryFleet,
    LPBestResponse,
    PassiveResponse,
    PersonalTariffs,
    cvar,
    economic_dispatch,
    gini,
    jain,
    make_synthetic_market,
    summarize,
)
from energy_net.market import physics
from energy_net.market.planner import PlannerInfeasible

PACKAGE = pathlib.Path(__file__).resolve().parents[2] / "energy_net"


# ------------------------------------------------------------------ physics

def test_vectorized_step_matches_scalar_prosumer_transition():
    rng = np.random.default_rng(0)
    n = 400
    cap = rng.uniform(1.0, 20.0, n)
    rate_c = rng.uniform(0.5, 5.0, n)
    rate_d = rng.uniform(0.5, 5.0, n)
    eta_c = rng.uniform(0.8, 1.0, n)
    eta_d = rng.uniform(0.8, 1.0, n)
    level = rng.uniform(0, 1, n) * cap
    fleet = BatteryFleet.build(cap, rate_c, rate_d, eta_c, eta_d, level)
    command = rng.uniform(-6, 6, n) * (rng.random(n) > 0.1)
    load = rng.uniform(0, 5, n)
    pv = rng.uniform(0, 5, n) * (rng.random(n) > 0.3)

    out = physics.step(level, command, load, pv, fleet, self_balance=True)
    for i in range(n):
        ref = prosumer_transition(
            level[i], BatteryLimits(0.0, cap[i], rate_c[i], rate_d[i]),
            DeterministicBattery({"charge_efficiency": eta_c[i],
                                  "discharge_efficiency": eta_d[i]}),
            command[i], load[i], pv[i])
        assert out.level[i] == pytest.approx(ref.storage_after, abs=1e-9)
        assert out.applied[i] == pytest.approx(ref.applied_command, abs=1e-9)
        assert out.net[i] == pytest.approx(ref.grid_exchange, abs=1e-9)
        assert out.losses[i] == pytest.approx(ref.losses, abs=1e-9)


def test_step_rejects_non_finite_commands():
    fleet = BatteryFleet.build([10.0], [2.0])
    with pytest.raises(ValueError):
        physics.step(np.array([5.0]), np.array([np.nan]), np.array([1.0]), np.array([0.0]), fleet)


# ------------------------------------------------------------------ fixtures

@pytest.fixture(scope="module")
def market():
    return make_synthetic_market(n_prosumers=12, days=2, seed=3)


@pytest.fixture(scope="module")
def capacity(market):
    return market.scenarios(0, 8, seed=1)


def _random_tariffs(n, t, seed, sell_gap=0.05):
    rng = np.random.default_rng(seed)
    buy = rng.uniform(0.1, 1.0, (n, t))
    return PersonalTariffs.individual(buy, buy - sell_gap)


# ------------------------------------------------------------------ response

def test_best_response_is_feasible(market):
    load, pv, _ = market.day_inputs(0)
    fleet = market.population.battery
    tariffs = _random_tariffs(market.n, load.shape[1], 0)
    r = LPBestResponse().respond(load, pv, fleet, tariffs)
    np.testing.assert_allclose(r.net, load - pv + r.charge - r.discharge, atol=1e-8)
    expected_soc = (r.soc[:, :-1] + fleet.charge_efficiency[:, None] * r.charge
                    - r.discharge / fleet.discharge_efficiency[:, None])
    np.testing.assert_allclose(r.soc[:, 1:], expected_soc, atol=1e-6)
    assert np.all(r.charge <= fleet.charge_rate[:, None] + 1e-7)
    assert np.all(r.discharge <= fleet.discharge_rate[:, None] + 1e-7)
    assert np.all(r.soc >= -1e-7) and np.all(r.soc <= fleet.capacity[:, None] + 1e-7)
    assert np.all(r.soc[:, -1] >= fleet.initial - 1e-6)


def test_best_response_beats_passive_and_random_schedules(market):
    load, pv, _ = market.day_inputs(0)
    fleet = market.population.battery
    tariffs = _random_tariffs(market.n, load.shape[1], 1)
    model = LPBestResponse(degradation_cost=0.01, tie_break="none")
    best = model.respond(load, pv, fleet, tariffs)

    def cost(net, charge, discharge):
        return tariffs.bills(net) + 0.01 * (charge.sum(axis=1) + discharge.sum(axis=1))

    best_cost = cost(best.net, best.charge, best.discharge)
    passive = PassiveResponse().respond(load, pv, fleet, tariffs)
    assert np.all(best_cost <= cost(passive.net, passive.charge, passive.discharge) + 1e-6)
    rng = np.random.default_rng(0)
    for _ in range(5):  # random commands rolled through the physics are feasible
        cmd = rng.uniform(-1, 1, load.shape) * fleet.charge_rate[:, None]
        net, soc = physics.simulate(cmd, load, pv, fleet)
        ok = soc[:, -1] >= fleet.initial - 1e-9
        stored = np.diff(soc, axis=1)
        ch = np.where(stored > 0, stored / fleet.charge_efficiency[:, None], 0.0)
        dis = np.where(stored < 0, -stored * fleet.discharge_efficiency[:, None], 0.0)
        assert np.all(best_cost[ok] <= cost(net, ch, dis)[ok] + 1e-6)


def test_joint_solve_equals_separate_solves(market):
    load, pv, _ = market.day_inputs(1)
    fleet = market.population.battery
    tariffs = _random_tariffs(market.n, load.shape[1], 2)
    joint = LPBestResponse(joint=True).respond(load, pv, fleet, tariffs)
    separate = LPBestResponse(joint=False).respond(load, pv, fleet, tariffs)
    np.testing.assert_allclose(joint.net, separate.net, atol=1e-6)


def _identical_fleet(n):
    return BatteryFleet.build(np.full(n, 10.0), np.full(n, 2.5), np.full(n, 2.5), 0.95, 0.95,
                              np.full(n, 5.0))


def test_identical_tie_breaking_makes_identical_prosumers_herd():
    n, t = 6, 48
    load = np.full((n, t), 0.5)
    pv = np.zeros((n, t))
    price = np.full(t, 0.5)
    price[:16] = 0.1   # a flat cheap window: prosumers are indifferent inside it
    price[34:42] = 1.0
    tariffs = PersonalTariffs.uniform(price, price, n)
    herd = LPBestResponse(tie_break="identical").respond(load, pv, _identical_fleet(n), tariffs)
    assert np.allclose(herd.charge, herd.charge[0])
    spread = LPBestResponse(tie_break="random", seed=4).respond(load, pv, _identical_fleet(n), tariffs)
    assert not np.allclose(spread.charge, spread.charge[0])
    # Both are optimal for each prosumer: same total cost.
    assert np.allclose(tariffs.bills(herd.net), tariffs.bills(spread.net), atol=1e-3)


def test_quadratic_tariff_makes_response_interior():
    n, t = 3, 48
    load = np.full((n, t), 0.5)
    pv = np.zeros((n, t))
    price = np.full(t, 0.5)
    price[:16] = 0.1
    price[34:42] = 1.0
    fleet = _identical_fleet(n)
    linear = LPBestResponse().respond(load, pv, fleet, PersonalTariffs.uniform(price, price, n))
    curved = LPBestResponse().respond(load, pv, fleet,
                                      PersonalTariffs.uniform(price, price, n, quadratic=0.5))
    assert linear.charge.max() == pytest.approx(2.5, abs=1e-6)  # bang-bang at full rate
    assert curved.charge.max() < 2.0                            # spread over more intervals


# ------------------------------------------------------------------ dispatch / planner

def test_merit_order_dispatch_and_shedding():
    capacity = np.array([[[5.0, 5.0], [3.0, 3.0]]])  # S=1, U=2, T=2
    result = economic_dispatch(np.array([4.0, 10.0]), capacity, np.array([1.0, 2.0]), voll=50.0)
    np.testing.assert_allclose(result.unit_output[0], [[4.0, 5.0], [0.0, 3.0]])
    np.testing.assert_allclose(result.shed[0], [0.0, 2.0])
    np.testing.assert_allclose(result.marginal_price[0], [1.0, 50.0])
    np.testing.assert_allclose(result.generation_cost[0], [4.0, 11.0])


def test_planner_is_consistent_and_first_best(market, capacity):
    solution = market.plan(0, capacity)
    optimum = market.outcome(0, market.planner_response(0, solution), capacity)
    assert optimum.system_cost == pytest.approx(solution.expected_cost, rel=1e-6)
    load, pv, _ = market.day_inputs(0)
    passive = market.outcome(0, PassiveResponse().respond(load, pv, market.population.battery,
                                                          None), capacity)
    assert solution.expected_cost <= passive.system_cost + 1e-6
    for seed in range(3):
        tariffs = _random_tariffs(market.n, load.shape[1], seed)
        design = market.evaluate(0, tariffs, LPBestResponse(), capacity)
        assert solution.expected_cost <= design.system_cost + 1e-6


def test_uniform_marginal_cost_price_supports_the_optimum(market, capacity):
    """First welfare theorem: each prosumer's planner schedule is a best response to p*."""
    solution = market.plan(0, capacity)
    load, pv, _ = market.day_inputs(0)
    price = solution.marginal_cost
    tariffs = PersonalTariffs.uniform(price, price, market.n)
    best = LPBestResponse(tie_break="none").respond(load, pv, market.population.battery, tariffs)
    planner = market.planner_response(0, solution)

    def private_cost(r):
        return tariffs.bills(r.net) + market.degradation_cost * (r.charge.sum(1) + r.discharge.sum(1))

    np.testing.assert_allclose(private_cost(planner), private_cost(best), atol=1e-5)


def test_cvar_constrained_planner_respects_the_cap(market, capacity):
    free = market.plan(0, capacity)
    free_cvar = cvar(free.shed.sum(axis=1), 0.9)
    if free_cvar < 1e-6:
        pytest.skip("no shedding in this instance")
    same = market.plan(0, capacity, cvar_alpha=0.9, cvar_limit=free_cvar + 1e-6)
    assert same.expected_cost == pytest.approx(free.expected_cost, rel=1e-6)
    for factor in (0.99, 0.95, 0.8):
        limit = factor * free_cvar
        try:
            capped = market.plan(0, capacity, cvar_alpha=0.9, cvar_limit=limit)
        except PlannerInfeasible:
            continue  # the cap is below the least achievable tail risk
        assert cvar(capped.shed.sum(axis=1), 0.9) <= limit + 1e-6
        assert capped.expected_cost >= free.expected_cost - 1e-6


# ------------------------------------------------------------------ metrics / tariffs

def test_risk_and_fairness_metrics():
    assert cvar([0, 0, 0, 10], 0.75) == pytest.approx(10.0)
    assert cvar([1, 2, 3, 4], 0.5) == pytest.approx(3.5)
    assert jain([1, 1, 1]) == pytest.approx(1.0)
    assert jain([1, 0, 0, 0]) == pytest.approx(0.25)
    assert gini([1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 1]) == pytest.approx(0.75)


def test_tariff_validation_and_granularity():
    with pytest.raises(ValueError):
        PersonalTariffs.uniform(np.ones(4), 2 * np.ones(4), 3)
    grouped = PersonalTariffs.grouped(np.array([[1.0, 2.0], [2.0, 1.0]]),
                                      np.zeros((2, 2)), [0, 1, 1])
    assert grouped.granularity == 2
    assert PersonalTariffs.uniform(np.ones(2), np.zeros(2), 5).granularity == 1
    bills = grouped.bills(np.array([[1.0, -1.0], [1.0, 1.0], [0.0, 0.0]]))
    np.testing.assert_allclose(bills, [1.0, 3.0, 0.0])


def test_summary_keys(market, capacity):
    load, pv, _ = market.day_inputs(0)
    tariffs = _random_tariffs(market.n, load.shape[1], 5)
    outcome = market.evaluate(0, tariffs, LPBestResponse(), capacity)
    metrics = summarize(outcome, reference_bills=outcome.bills)
    for key in ("system_cost", "eue", "lolp", "cvar_shed", "par", "iso_surplus",
                "jain_effective_price", "share_worse_off"):
        assert np.isfinite(metrics[key])


def test_personal_reference_bill_and_per_prosumer_curvature():
    from energy_net.market import designs
    rng = np.random.default_rng(0)
    lam, ref, q = rng.random(6), rng.normal(size=(3, 6)), rng.normal(size=(3, 6))
    curvature = np.array([0.0, 0.5, 2.0])
    tariffs = designs.personal_reference(lam, ref, curvature)
    expected = q @ lam + 0.5 * curvature * ((q - ref) ** 2).sum(axis=1)
    np.testing.assert_allclose(tariffs.bills(q), expected, atol=1e-12)
    np.testing.assert_allclose(tariffs.buy[0], lam)  # c = 0: just the uniform price


@pytest.mark.parametrize("curvature", [0.003, 0.1, 3.0])
def test_exact_qp_personal_reference_implements_the_optimum(market, capacity, curvature):
    """D2-P5(a): with lambda* and q* posted, the exact best response is q* itself."""
    from energy_net.market import designs
    load, pv, _ = market.day_inputs(0)
    battery = market.population.battery
    plan = market.plan(0, capacity)
    q_star = load - pv + plan.battery
    tariffs = designs.personal_reference(plan.marginal_cost, q_star, curvature)
    response = LPBestResponse(degradation_cost=market.degradation_cost, tie_break="none",
                              quadratic="exact").respond(load, pv, battery, tariffs)
    np.testing.assert_allclose(response.net, q_star, atol=1e-4)


def test_pwl_quadratic_converges_to_exact_qp(market):
    """The piecewise-linear approximation is within its resolution bound w*sqrt(T)/2 of the
    exact QP response, and the error shrinks as segments are added."""
    from energy_net.market import designs
    load, pv, _ = market.day_inputs(0)
    battery = market.population.battery
    rng = np.random.default_rng(4)
    lam = 0.3 + 0.1 * rng.random(load.shape[1])
    tariffs = designs.personal_reference(lam, load - pv, 0.5)
    exact = LPBestResponse(tie_break="none").respond(load, pv, battery, tariffs).net
    errors = []
    for segments in (8, 64):
        pwl = LPBestResponse(tie_break="none", quadratic="pwl",
                             segments=segments).respond(load, pv, battery, tariffs).net
        width = np.maximum(load.max(axis=1) + battery.charge_rate,
                           pv.max(axis=1) + battery.discharge_rate) / segments
        err = np.linalg.norm(pwl - exact, axis=1)
        assert np.all(err <= width * np.sqrt(load.shape[1]) / 2 + 1e-4)
        errors.append(err.max())
    assert errors[1] < errors[0]


def test_mixed_linear_and_quadratic_tariffs(market):
    """Zero-curvature prosumers are still solved as an LP (vertex, tie-breaking) when others
    face a quadratic charge in the same call."""
    from energy_net.market import designs
    load, pv, _ = market.day_inputs(0)
    battery = market.population.battery
    lam = np.linspace(0.2, 0.6, load.shape[1])
    curvature = np.where(np.arange(market.n) % 2 == 0, 0.0, 0.5)
    mixed = LPBestResponse().respond(load, pv, battery,
                                     designs.personal_reference(lam, load - pv, curvature))
    linear = LPBestResponse().respond(load, pv, battery,
                                      PersonalTariffs.uniform(lam, lam, market.n))
    zero = curvature == 0
    np.testing.assert_allclose(mixed.net[zero], linear.net[zero], atol=1e-7)


def test_forecast_noise_plans_on_forecast_but_meets_true_load(market):
    load, pv, _ = market.day_inputs(0)
    battery = market.population.battery
    tariffs = _random_tariffs(market.n, load.shape[1], 2)
    response = LPBestResponse(forecast_noise=0.2, seed=1).respond(load, pv, battery, tariffs)
    np.testing.assert_allclose(response.net, load - pv + response.charge - response.discharge,
                               atol=1e-9)
    assert np.all(response.charge <= battery.charge_rate[:, None] + 1e-7)
    assert np.all(response.discharge <= battery.discharge_rate[:, None] + 1e-7)
    exact = LPBestResponse().respond(load, pv, battery, tariffs)
    assert not np.allclose(response.battery, exact.battery)  # the plan used the forecast


def test_population_misspecification_knobs():
    from energy_net.market import make_synthetic_population
    pop = make_synthetic_population(200, 2, seed=1, battery_sizes=None, efficiency_spread=0.05)
    owners = pop.battery.capacity > 0
    sizes = pop.battery.capacity[owners]
    assert np.all((sizes >= 4.0) & (sizes <= 15.0))
    assert not np.any(np.isin(np.round(sizes, 6), [5.0, 10.0, 13.5]))
    eff = pop.battery.charge_efficiency
    assert np.all((eff >= 0.9 - 1e-12) & (eff <= 1.0)) and eff.std() > 0.01
    default = make_synthetic_population(20, 2, seed=1)
    assert np.allclose(default.battery.charge_efficiency, 0.95)


# ------------------------------------------------------------------ architecture

def test_market_layer_has_no_gym_or_rl_dependency():
    for path in sorted((PACKAGE / "market").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            for name in names:
                assert not name.startswith(("gymnasium", "gym", "stable_baselines3",
                                            "energy_net.gym_envs", "torch")), (path, name)
