"""The start from a planner in bootstrap.py."""

import json

import numpy as np
import pytest

from research.h5_strategic.core import T, Design, prices
from research.h7_checked_days.model import Checks, CheckedWorld, one_day
from research.h8_learning_prosumers import bootstrap
from research.h8_learning_prosumers.diagnose import rollout
from research.h8_learning_prosumers.learner import Daily
from research.h8_learning_prosumers.patience import RULES


@pytest.fixture(scope="module", params=[False, True], ids=["history", "new"])
def market(request):
    w = CheckedWorld(2, days=20, n=4, profile=0.5, new=request.param)
    return w, prices(w, Design(), w.frozen.sum(0)), int(np.argmax(w.bat.cap))


@pytest.mark.parametrize("name", RULES)
def test_day_plan_is_the_day_by_day_planner(market, name):
    w, v, i = market
    rule = RULES[name]
    ck = Checks(w, rule, 5)
    env = Daily(w, rule, ck, i, v, 2, spread=False)
    want = one_day(w, rule, ck, i, v)[0]
    for b, _ in rollout(env, lambda obs, d: bootstrap.day_plan(env), 0.0):
        assert np.allclose(b, want, atol=2e-2)


def small(monkeypatch, market):
    monkeypatch.setattr(bootstrap, "market", lambda *a: (market[0], 5, market[1]))


@pytest.mark.parametrize("start", bootstrap.STARTS)
def test_training_and_restart(market, start, monkeypatch, tmp_path):
    """The start is what it says, only the critic learns at first, and a second call continues."""
    small(monkeypatch, market)
    monkeypatch.setattr(bootstrap, "WARM", 2)
    seen, roll = [], 20 * 4
    old = bootstrap.actor_learns

    def spy(policy, yes):
        seen.append((yes, policy.action_net.weight.detach().numpy().copy(), policy.value_net.weight.detach().numpy().copy()))
        old(policy, yes)

    monkeypatch.setattr(bootstrap, "actor_learns", spy)
    go = lambda steps: bootstrap.train("x", 0.3, 0, "combined", 0, 0.9, "low", start, 0, steps, out=tmp_path, n=4)
    r = go(3 * roll)
    assert r["steps"] == 3 * roll
    curve = lambda: [json.loads(x) for x in next(tmp_path.glob("*/curve.jsonl")).read_text().splitlines()]
    c = curve()
    assert c[0]["steps"] == 0 and c[0]["sigma"] == pytest.approx(0.05, abs=1e-6)
    if start == "planner":
        assert not seen[0][0] and np.array_equal(seen[0][1], seen[1][1])        # the actor rests
        assert not np.array_equal(seen[0][2], seen[1][2])                       # the critic does not
        assert c[1]["steps"] == 2 * roll and c[1]["saving"] == pytest.approx(c[0]["saving"])
    assert seen[-2][0] and not np.array_equal(seen[-2][1], seen[-1][1])         # then the actor learns
    assert go(4 * roll)["steps"] == 4 * roll and len(curve()) == len(c) + 1


def test_imitation_saves_what_the_planner_saves(monkeypatch, tmp_path):
    """Before PPO starts, the policy is close to the day-by-day planner."""
    from research.h8_learning_prosumers.diagnose import account
    w = CheckedWorld(2, days=20, n=4, profile=0.5, new=True)
    v, i, rule = prices(w, Design(), w.frozen.sum(0)), 0, RULES["combined"]
    i = int(np.flatnonzero(w.bat.cap > 0)[0])
    small(monkeypatch, (w, v))
    r = bootstrap.train("x", 0.3, 0, "combined", 0, 0.9, "low", "planner", 0, 0, out=tmp_path, n=4)
    want = account(w, rule, Checks(w, rule, 5), i, v, *one_day(w, rule, Checks(w, rule, 5), i, v))["saving"]
    assert r["learned"]["saving"] == pytest.approx(want, abs=0.15 * abs(want))
