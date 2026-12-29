"""The learner's environment against the exact accounts of h7."""

import numpy as np
import pytest

from research.h5_strategic.core import P0, T, Design, prices
from research.h7_checked_days.model import Checks, CheckedWorld, realized, whole
from research.h8_learning_prosumers.learner import Daily, Prosumer, run
from research.h8_learning_prosumers.patience import RULES, judge
from research.h8_learning_prosumers.planner import patient


@pytest.fixture(scope="module", params=[False, True], ids=["history", "new"])
def market(request):
    w = CheckedWorld(2, days=20, n=4, profile=0.5, new=request.param)
    return w, prices(w, Design(), w.frozen.sum(0)), int(np.argmax(w.bat.cap))


@pytest.mark.parametrize("name", RULES)
def test_rewards_are_the_saving_against_an_idle_battery(market, name):
    w, v, i = market
    rule = RULES[name]
    ck, rng = Checks(w, rule, 5), np.random.default_rng(0)
    env = Prosumer(w, rule, ck, i, v, 3, spread=False)
    env.reset()
    total = np.zeros(3)
    for _ in range(20 * T):
        env.step_async(rng.uniform(-1, 1, (3, 1)))
        _, r, done, info = env.step_wait()
        total += r
    assert done.all()
    for e in range(3):
        b, wear = info[e]["b"], info[e]["wear"]
        level = w.s0[i] + (np.maximum(b, 0) * w.bat.eta_c[i] - np.maximum(-b, 0) / w.bat.eta_d[i]).sum()
        refill = max(w.s0[i] - level, 0) * (P0 + w.bat.wear[i]) / w.bat.eta_c[i]
        assert total[e] == pytest.approx(-20 * judge(w, rule, ck, i, v, b, wear)["regret"] - refill, abs=1e-2)


@pytest.mark.parametrize("name", RULES)
def test_copies_that_start_later_have_the_right_baselines(market, name):
    w, v, i = market
    rule = RULES[name]
    ck, rng = Checks(w, rule, 5), np.random.default_rng(1)
    env = Prosumer(w, rule, ck, i, v, 4, spread=True)
    env.reset()
    for _ in range(7 * T):
        env.step_async(rng.uniform(-1, 1, (4, 1)))
        env.step_wait()
    for e in range(4):
        m = env.t[e] // (5 * T)
        want = realized(w, rule, ck, i, env.b[e] * (np.arange(20) < m * 5)[:, None], v)[0]
        assert np.allclose(env.base[e, m * 5:(m + 1) * 5], want[m * 5:(m + 1) * 5])


def test_a_day_is_24_hours(market):
    w, v, i = market
    ck = Checks(w, RULES["combined"], 5)
    hour, day = (c(w, RULES["combined"], ck, i, v, 2, spread=False) for c in (Prosumer, Daily))
    a, b = hour.reset(), day.reset()
    x = np.random.default_rng(3).uniform(-1, 1, (3, 2, T))
    for d in range(3):
        day.step_async(x[d])
        b, total, _, _ = day.step_wait()
        parts = 0
        for h in range(T):
            hour.step_async(x[d, :, h])
            a, r, _, _ = hour.step_wait()
            parts = parts + r
        assert np.allclose(a, b) and np.allclose(parts, total, atol=1e-4)


@pytest.mark.parametrize("name", RULES)
def test_no_policy_beats_the_planner(market, name):
    w, v, i = market
    rule = RULES[name]
    ck, rng = Checks(w, rule, 5), np.random.default_rng(2)
    best = judge(w, rule, ck, i, v, *patient(w, rule, ck, i, v, 1.0))["regret"]
    env = Prosumer(w, rule, ck, i, v, 1, spread=False)
    for scale in (0.0, 0.3, 1.0):
        b, wear = run(env, lambda o: scale * rng.uniform(-1, 1, (1, 1)))
        assert judge(w, rule, ck, i, v, b, wear)["regret"] >= best - 0.05
    assert best <= 1e-6


@pytest.mark.parametrize("gamma", [0.9, 0.7])
@pytest.mark.parametrize("name", RULES)
def test_rolling_planner_is_the_discounted_optimum(market, name, gamma):
    """patient() replans every few days, whole() solves everything at once."""
    w, v, i = market
    rule = RULES[name]
    ck, weight = Checks(w, rule, 5), gamma ** np.arange(20)

    def cost(b, wear):
        z = w.net[i] + b - realized(w, rule, ck, i, b, v)[0]
        return weight @ (P0 * b.sum(1) + ((v * z + 0.5 * rule.c * z * z) * ck.on[i][:, None]).sum(1) + wear)

    one = cost(*whole(w, rule, ck, i, v, gamma)[:2])
    assert cost(*patient(w, rule, ck, i, v, gamma, cut=1e-4)) == pytest.approx(one, abs=5e-3)
