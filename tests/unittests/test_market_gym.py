"""Gym adapters of the multi-prosumer market (learned prosumers, learning ISO)."""

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from energy_net.gym_envs.market_iso_env import (
    COST_NAMES,
    DayContext,
    MarketISOEnv,
    VectorLagrangian,
    dual_ascent,
)
from energy_net.gym_envs.market_prosumer_env import MarketProsumerEnv, PolicyResponse
from energy_net.market import LPBestResponse, PassiveResponse, designs, make_synthetic_market


@pytest.fixture(scope="module")
def market():
    return make_synthetic_market(n_prosumers=6, days=2, seed=5)


@pytest.fixture(scope="module")
def context(market):
    capacity = market.scenarios(0, 4, seed=0)
    sol = market.plan(0, capacity)
    load, pv, _ = market.day_inputs(0)
    passive = market.outcome(0, PassiveResponse().respond(load, pv, market.population.battery, None),
                             capacity).system_cost
    optimal = market.outcome(0, market.planner_response(0, sol), capacity).system_cost
    return DayContext(market=market, day=0, base_price=sol.marginal_cost,
                      reference=load - pv + sol.battery, capacity=capacity,
                      features=np.zeros(3), cost_passive=passive, cost_optimal=optimal)


def test_prosumer_env_passes_gym_checks(market):
    pool = [(0, designs.time_of_use(market.n, market.steps_per_day))]
    env = MarketProsumerEnv(market, pool, lookahead=12, seed=0)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=1)
    total, done = 0.0, False
    while not done:
        obs, reward, done, _, _ = env.step(env.action_space.sample())
        total += reward
    assert np.isfinite(total)


def test_policy_response_idle_policy_is_passive(market):
    load, pv, _ = market.day_inputs(0)
    battery = market.population.battery
    tariffs = designs.time_of_use(market.n, market.steps_per_day)
    idle = PolicyResponse(lambda obs: np.zeros((obs.shape[0], 1)), lookahead=12)
    response = idle.respond(load, pv, battery, tariffs)
    np.testing.assert_allclose(response.net, load - pv)
    greedy = PolicyResponse(lambda obs: np.ones((obs.shape[0], 1)), lookahead=12)
    charged = greedy.respond(load, pv, battery, tariffs)
    assert np.all(charged.soc <= battery.capacity[:, None] + 1e-9)
    np.testing.assert_allclose(charged.net, load - pv + charged.charge - charged.discharge)


def test_iso_env_vector_interface_and_lagrangian(context):
    env = MarketISOEnv(lambda rng: [context, context], LPBestResponse(), n_features=3,
                       fairness=False, seed=0)
    check_env(env, skip_render_check=True)
    wrapped = VectorLagrangian(env)
    wrapped.set_multipliers(np.ones(len(COST_NAMES)))
    wrapped.reset(seed=0)
    _, r1, done, _, info = wrapped.step(np.array([0.0, 0.0]))
    assert info["cost_vector"].shape == (len(COST_NAMES),)
    expected = info["reward_vector"].sum() - (info["cost_vector"] - info["budgets"]).sum()
    assert r1 == pytest.approx(expected)
    _, _, done, _, info = wrapped.step(np.array([0.0, 0.0]))
    assert done and "episode_costs" in info


def test_dual_ascent_raises_multiplier_only_when_violated():
    lam = dual_ascent([0.0, 1.0], episode_costs=[2.0, 0.0], budgets=[1.0, 0.5], lr=1.0)
    np.testing.assert_allclose(lam, [1.0, 0.5])
    assert np.all(dual_ascent([0.0], [0.0], [1.0]) == 0.0)
