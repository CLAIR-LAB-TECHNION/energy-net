"""The planners and the noisy runs of diagnose.py."""

import copy

import numpy as np
import pytest

from research.h5_strategic.core import P0, T, Design, prices
from research.h7_checked_days.model import Checks, CheckedWorld, realized
from research.h8_learning_prosumers.diagnose import PLANNERS, account, coming, rollout, seen, shares
from research.h8_learning_prosumers.learner import Daily
from research.h8_learning_prosumers.patience import RULES
from research.h8_learning_prosumers.planner import patient


@pytest.fixture(scope="module", params=[False, True], ids=["history", "new"])
def market(request):
    w = CheckedWorld(2, days=20, n=4, profile=0.5, new=request.param)
    return w, prices(w, Design(), w.frozen.sum(0)), int(np.argmax(w.bat.cap))


@pytest.mark.parametrize("name", RULES)
def test_seen_is_the_best_plan_when_every_day_is_alike(market, name):
    """Then its guess about later days is right, so replanning must not lose anything."""
    w, v, i = market
    rule, w, v = RULES[name], copy.copy(w), np.repeat(v[3:4], w.days, 0)
    w.net = w.frozen + (w.net - w.frozen)[:, 3:4]
    ck = Checks(w, rule, 5)
    assert np.allclose(coming(ck, i, v), v)
    a, b = (account(w, rule, ck, i, v, *f(w, rule, ck, i, v, 1.0))["saving"] for f in (seen, patient))
    assert a == pytest.approx(b, abs=2e-3)


@pytest.mark.parametrize("kind", ["seen", "today"])
@pytest.mark.parametrize("name", RULES)
def test_planners_do_not_look_into_the_future(market, name, kind):
    """Other net loads after day 7, and other prices after the next block, change no plan up to day 7."""
    w, v, i = market
    rule, other = RULES[name], copy.copy(w)
    ck, rng = Checks(w, rule, 5), np.random.default_rng(0)
    other.net, u = w.net.copy(), v.copy()
    other.net[:, 8:] += rng.normal(size=other.net[:, 8:].shape)
    u[15:] += rng.normal(size=u[15:].shape)
    a, b = (PLANNERS[kind](x, rule, ck, i, p, 0.99)[0] for x, p in ((w, v), (other, u)))
    assert np.allclose(a[:8], b[:8], atol=2e-2) and not np.allclose(a[15:], b[15:], atol=2e-2)


@pytest.mark.parametrize("name", RULES)
def test_more_knowledge_never_costs(market, name):
    w, v, i = market
    rule = RULES[name]
    ck = Checks(w, rule, 5)
    s = {k: account(w, rule, ck, i, v, *f(w, rule, ck, i, v, 1.0))["saving"] for k, f in PLANNERS.items()}
    assert s["foresight"] >= max(s["seen"], s["today"]) - 1e-3 and s["foresight"] > 0


@pytest.mark.parametrize("name", RULES)
def test_energy_left_at_the_end(market, name):
    """seen may use the battery freely in between, but ends with the energy it had at the start."""
    w, v, i = market
    rule = RULES[name]
    b, _ = seen(w, rule, Checks(w, rule, 5), i, v, 1.0)
    level = w.s0[i] + np.cumsum(np.maximum(b, 0) * w.bat.eta_c[i] - np.maximum(-b, 0) / w.bat.eta_d[i])
    assert level[-1] >= w.s0[i] - 1e-3 and level.min() >= -1e-3 and level.max() <= w.bat.cap[i] + 1e-3


@pytest.mark.parametrize("name", RULES)
def test_rollout(market, name):
    """Without noise a plan comes out as it went in. With noise the copies differ, and the reward of the
    environment is the saving that account() reports."""
    w, v, i = market
    rule = RULES[name]
    ck = Checks(w, rule, 5)
    b, wear = patient(w, rule, ck, i, v, 1.0)
    plan = shares(w, i, b)
    mean = lambda obs, d: np.tile(plan[d], (len(obs), 1))
    env = Daily(w, rule, ck, i, v, 3, spread=False)
    for x, y in rollout(env, mean, 0.0):
        assert np.allclose(x, b, atol=1e-2)
        assert account(w, rule, ck, i, v, x, y)["saving"] == pytest.approx(
            account(w, rule, ck, i, v, b, wear)["saving"], abs=2e-2)
    total, step = np.zeros(3), env.step_wait
    env.step_wait = lambda: [out := step(), total.__iadd__(out[1])][0]
    noisy = rollout(env, mean, 0.3)
    assert not np.allclose(noisy[0][0], noisy[1][0])
    for e, (x, y) in enumerate(noisy):
        assert account(w, rule, ck, i, v, x, y)["saving"] * w.days == pytest.approx(total[e], abs=2e-2)
