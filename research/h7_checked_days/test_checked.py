"""The planner's cost against the real bills, limits, accounts, and the theory of README.md."""

from copy import copy

import numpy as np
import pytest

from research.h5_strategic import core
from research.h5_strategic.core import P0, T, Design, prices
from research.h7_checked_days.model import (Checks, CheckedWorld, Rule, fines, one_day, play,
                                            realized, whole)

L = 5
RULES = {
    "announced": Rule(checks=0),
    "announced, growing trust, raw fine": Rule(checks=0, grow=2, raw=0.05),
    "secret, all days": Rule(source="secret", trust=0.6, checks=0),
    "all days, none off": Rule(source="secret", trust=0.6, checks=0, rest=False),
    "level and all days": Rule(source="secret", level=True, trust=0.6, checks=0, rest=False),
    "regression": Rule(source="regression", checks=0, rest=False),
    "level only": Rule(source="none", level=True, checks=0),
    "level, gap and fine": Rule(level=True, fine=1.0, tol=0.05, checks=0),
    "split, no fine": Rule(level=True, split=True, checks=0),
    "split and fine": Rule(level=True, split=True, fine=1.0, tol=0.05, checks=0),
}


@pytest.fixture(scope="module", params=[False, True], ids=["history", "new"])
def world(request):
    return CheckedWorld(2, days=20, n=4, profile=0.5, new=request.param)


@pytest.fixture(scope="module")
def v(world):
    return prices(world, Design(), world.frozen.sum(0))


def cost(world, rule, ck, i, v, b, wear):
    """Bills, fines and wear of one prosumer, without P0 times the net load."""
    nhat, shift = realized(world, rule, ck, i, b, v)
    z, on = world.net[i] + b - nhat, ck.on[i]
    f = rule.raw * np.abs(z).sum(1) + rule.fine * np.maximum((shift * v).sum(1) - rule.tol, 0)
    y = z + shift if rule.split else z
    return P0 * b.sum() + wear.sum() + (((z * v).sum(1) + rule.c / 2 * (y ** 2).sum(1)) * on).sum() \
        + (f * ck.checked[i]).sum() / ck.rate


@pytest.mark.parametrize("name", RULES)
def test_planned_cost_is_the_real_cost_when_all_days_are_checked(world, v, name):
    rule = RULES[name]
    ck = Checks(world, rule, L)
    for i in range(world.n):
        b, wear, value = whole(world, rule, ck, i, v)
        assert np.isclose(cost(world, rule, ck, i, v, b, wear), value, atol=2e-3)
        day = one_day(world, rule, ck, i, v)
        assert value <= cost(world, rule, ck, i, v, *day) + 2e-3       # planning never costs more


@pytest.mark.parametrize("rule", [Rule(source="secret", trust=0.6, checks=2),
                                  Rule(source="secret", trust=0.6, checks=2, rest=False),
                                  Rule(checks=1, raw=0.1),
                                  Rule(checks=2, fine=1.0, tol=0.02),
                                  Rule(checks=2, fine=1.0, tol=0.02, split=True)])
def test_expected_cost_over_secret_days(world, v, rule):
    """Mean over many draws of the secret days (exact in the model when level is off)."""
    ck, rng = Checks(world, rule, L), np.random.default_rng(0)
    i = 1
    b, wear, value = whole(world, rule, ck, i, v)
    costs = []
    for _ in range(1500):
        for k in range(ck.blocks):
            days = k * L + np.flatnonzero(ck.on[i, k * L:(k + 1) * L])
            ck.checked[i, k * L:(k + 1) * L] = False
            ck.checked[i, rng.permutation(days)[:rule.checks]] = True
        costs.append(cost(world, rule, ck, i, v, b, wear))
    assert abs(np.mean(costs) - value) < 4 * np.std(costs) / np.sqrt(len(costs)) + 2e-3


def test_split_and_fine_leave_announced_days_at_most_the_tolerance(world, v):
    """Proposition 4, for any battery schedule, and for the best one."""
    totals, tol, rng = Rule(source="none", level=True, checks=0), 0.05, np.random.default_rng(3)
    split = Rule(level=True, split=True, fine=1.0, tol=tol, checks=0)
    ck = Checks(world, split, L)
    for i in range(world.n):
        room = tol * ck.on[i].sum()
        zero = np.zeros(world.days)
        for size in (0.5, 3.0):
            b = size * rng.standard_normal((world.days, T))
            assert cost(world, split, ck, i, v, b, zero) >= cost(world, totals, ck, i, v, b, zero) - room - 1e-9
        assert whole(world, split, ck, i, v)[2] >= whole(world, totals, ck, i, v)[2] - room - 2e-3


@pytest.mark.parametrize("split", [False, True])
@pytest.mark.parametrize("behaviour", ["day", "whole"])
def test_accounts_and_battery(world, behaviour, split):
    r = play(world, Rule(level=True, fine=1.0, checks=2, split=split), behaviour, L, rounds=2)
    assert np.isclose(r["gain"], r["profit"] - r["extra"].mean(), atol=1e-8)
    for i in range(world.n):
        x, bat = r["b"][i].ravel(), world.bat
        s = world.s0[i] + np.cumsum(np.maximum(x, 0) * bat.eta_c[i] - np.maximum(-x, 0) / bat.eta_d[i])
        assert s.min() > -1e-3 and s.max() < bat.cap[i] + 1e-3 and s[-1] > world.s0[i] - 1e-3


def test_raw_linear_fine_is_a_smaller_price_difference(world, v):
    """Proposition 1: a signed fine f per kWh, charged with chance pi, equals v - pi f."""
    rule, i = Rule(checks=2), 0
    ck, rng = Checks(world, rule, L), np.random.default_rng(1)
    b, wear, _ = whole(world, rule, ck, i, v)
    z = world.net[i] + b - realized(world, rule, ck, i, b, v)[0]
    on, f = ck.on[i], 0.3 * v                               # a fine that takes 30% / pi back
    every_day = ((z * (v - f)).sum(1) * on).sum()
    draws = [((z * v).sum(1) * on).sum()
             - ((z * f).sum(1) * on * (rng.random(world.days) < 0.2)).sum() / 0.2 for _ in range(4000)]
    assert abs(np.mean(draws) - every_day) < 4 * np.std(draws) / np.sqrt(4000)


def test_a_battery_cannot_raise_the_level(world, v):
    """The daily totals move by the losses and by energy carried between days only."""
    rule = Rule(source="none", level=True, checks=0)
    ck = Checks(world, rule, L)
    for i in range(world.n):
        b, _, _ = whole(world, Rule(checks=0), ck, i, v)
        lost = world.bat.cap[i] + 0.12 * np.abs(b).sum()
        assert abs(b.sum()) <= lost + 1e-6


PAIR = RULES | {"split, fine, secret checks": Rule(level=True, fine=1.25, tol=0.02, checks=2, split=True),
                "secret": Rule(source="secret", trust=0.6, checks=2)}


@pytest.mark.parametrize("name", PAIR)
def test_no_rule_can_tell_the_pair_apart(world, v, name):
    """Proposition 6. P: net load n, moves its battery by g on announced days only. H: net load
    n + g, moves it by -g on every program day. Same readings, so the same bills and fines."""
    rule, i, zero = PAIR[name], 1, np.zeros(world.days)
    ck = Checks(world, rule, L)
    g = np.zeros(T)
    g[18], g[3] = 2.0, -2.0                                 # 2 kWh into the evening, out of the night
    other = copy(world)
    other.net = world.net.copy()
    other.net[i] += g
    on = ck.on[i][:, None]
    planner, honest = np.where(on, 0.0, g), np.where(on, -g, 0.0)
    a, b = cost(world, rule, ck, i, v, planner, zero), cost(other, rule, ck, i, v, honest, zero)
    assert np.isclose(a, b, atol=1e-9)
    moved = abs(a - cost(world, rule, ck, i, v, 0 * planner, zero))
    if name in ("announced", "split, no fine"):
        assert moved > 0.1                                  # the announced days do matter here
    if rule.source != "announced":
        assert moved < 1e-9                                 # and here they are ignored


def test_no_day_off_and_no_update_is_the_frozen_baseline_of_h5(world):
    a = play(world, Rule(source="none", checks=0, rest=False), "whole", L)
    b = core.play(world, Design(), ["whole"] * world.n)
    assert all(np.isclose(a[k], b[k], atol=2e-3) for k in ("profit", "gain", "eue"))


def test_all_days_have_the_same_linear_value_as_one_random_day(world, v):
    """README 5b: for any battery schedule, the expected payment v'(q - nhat) is the same."""
    rng, zero, bills = np.random.default_rng(5), np.zeros(world.days), []
    b = rng.standard_normal((world.days, T))
    every = Rule(source="secret", trust=0.6, checks=0, rest=False, c=0.0)
    one = Rule(source="secret", trust=0.6, checks=1, rest=False, c=0.0)
    ck = Checks(world, one, L)
    for _ in range(3000):
        for k in range(ck.blocks):
            ck.checked[0, k * L:(k + 1) * L] = np.arange(L) == rng.integers(L)
        bills.append(cost(world, one, ck, 0, v, b, zero))
    exact = cost(world, every, Checks(world, every, L), 0, v, b, zero)
    assert abs(np.mean(bills) - exact) < 4 * np.std(bills) / np.sqrt(len(bills))


def test_regression_removes_a_response_that_follows_the_price(world):
    """If usage = constant + slope * price, the baseline goes to the constant (the model of
    Muthirayan and Khargonekar), and an average of the same readings does not."""
    rng, w = np.random.default_rng(6), copy(world)
    v = rng.normal(0.1, 0.1, (w.days, T))
    w.net, i = w.frozen + 1.5, 0                            # every hour is 1.5 above the estimate
    reg, avg = RULES["regression"], Rule(source="secret", trust=1.0, checks=0, rest=False)
    last = slice(w.days - L, w.days)
    off = lambda rule: np.abs(realized(w, rule, Checks(w, rule, L), i, -4.0 * v, v)[0][last]
                              - w.net[i][last]).mean()
    w.known = 1e-3 * w.known                                # an almost empty first estimate
    assert off(reg) < 0.02 < 0.2 < off(avg)


def test_regression_is_least_squares_on_all_days(world, v):
    rng, i = np.random.default_rng(7), 2
    b, rule = rng.standard_normal((world.days, T)), RULES["regression"]
    nhat = realized(world, rule, Checks(world, rule, L), i, b, v)[0]
    d, t = 13, 18                                           # block 2 uses the days before 10
    R = np.linalg.cholesky(world.known).T                   # the first estimate as extra rows
    X = np.vstack([np.c_[R, np.zeros(2)], np.c_[np.ones(10), world.sun[:10], v[:10, t]]])
    y = np.r_[R @ [world.alpha[i, t], world.beta[i, t]], (world.net[i] + b)[:10, t]]
    th = np.linalg.lstsq(X, y, rcond=None)[0]
    assert np.isclose(nhat[d, t], th[0] + th[1] * world.sun[d], atol=1e-5)


def test_days(world):
    ck = Checks(world, Rule(checks=2), L)
    assert (ck.checked.reshape(world.n, -1, L).sum(2) == 2).all() and not (ck.checked & ~ck.on).any()
    assert np.allclose(ck.W[1:].sum(1), 1) and fines(world, Rule(), ck, 0, 0 * world.net, world.net,
                                                     0 * world.net).sum() == 0
