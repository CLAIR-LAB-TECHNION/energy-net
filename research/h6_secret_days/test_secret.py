"""The planner's expected cost against a full enumeration, limits and accounts."""

from itertools import product

import numpy as np
import pytest

from research.h5_strategic import core
from research.h5_strategic.core import P0, T, Design, World
from research.h6_secret_days.secret import baselines, draw, follow, plan, play

L = 4


@pytest.fixture(scope="module")
def world():
    return World(seed=2, n=4, days=12)


@pytest.fixture(scope="module")
def v(world):
    return core.prices(world, Design(), world.frozen.sum(0))


def cost(world, design, i, v, b, wear, J):
    """Bills plus wear, without P0 times the net load, for measuring days J."""
    u = world.net[i] - world.frozen[i]
    R = (u + b)[list(J)]
    z = u + b - (baselines(world, design, R[None], L)[0] - world.frozen[0])
    return P0 * b.sum() + wear.sum() + design.power * ((z * v).sum() + design.c / 2 * (z ** 2).sum())


def enumerate_days():
    return list(product(*[range(k * L, (k + 1) * L) for k in range(3)]))


@pytest.mark.parametrize("design", [Design(window=2), Design(w=0.4, window=2, power=0.6),
                                    Design(window=5, c=0.3)])
def test_expected_cost_is_exact(world, v, design):
    for i in range(world.n):
        b, wear, _, value = plan(world, design, i, v, [], 0, world.s0[i], "whole", L)
        mean = np.mean([cost(world, design, i, v, b, wear, J) for J in enumerate_days()])
        assert np.isclose(mean, value, atol=1e-4)


def test_told_cost_is_exact_and_information_helps(world, v):
    d = Design(window=2)
    for i in range(world.n):
        secret = plan(world, d, i, v, [], 0, world.s0[i], "whole", L)[3]
        told = []
        for J in enumerate_days()[::7]:
            b, wear, _, value = plan(world, d, i, v, [], 0, world.s0[i], "whole", L, J)
            assert np.isclose(cost(world, d, i, v, b, wear, J), value, atol=1e-4)
            told.append(value)
            other = plan(world, d, i, v, [], 0, world.s0[i], "whole", L)
            assert value <= cost(world, d, i, v, other[0], other[1], J) + 1e-4
        assert np.mean(told) < secret + 0.5


def test_the_planner_beats_day_by_day_in_expected_cost(world, v):
    d, J = Design(window=2), draw(world, L)
    for i in range(world.n):
        b, wear, _ = follow(world, d, i, v, J[i], "day", L)
        mean = np.mean([cost(world, d, i, v, b, wear, K) for K in enumerate_days()])
        assert plan(world, d, i, v, [], 0, world.s0[i], "whole", L)[3] <= mean + 1e-4


def test_no_trust_is_the_frozen_baseline(world):
    a = play(world, Design(w=0.0), "day", L)
    b = core.play(world, Design(), ["day"] * world.n)
    for k in ("profit", "gain", "eue"):
        assert np.isclose(a[k], b[k], atol=1e-3)
    assert np.allclose(a["extra"], b["extra"], atol=1e-3) and a["moved"] == 0


@pytest.mark.parametrize("behaviour", ["day", "secret", "told"])
def test_accounts_and_battery_limits(world, behaviour):
    r = play(world, Design(w=0.7, window=2, power=0.8), behaviour, L)
    assert np.isclose(r["gain"], r["profit"] - r["extra"].mean(), atol=1e-8)
    bat = world.bat
    for i in range(world.n):
        x = r["b"][i].ravel()
        s = world.s0[i] + np.cumsum(np.maximum(x, 0) * bat.eta_c[i] - np.maximum(-x, 0) / bat.eta_d[i])
        assert s.min() > -1e-3 and s.max() < bat.cap[i] + 1e-3 and s[-1] > world.s0[i] - 1e-3


def test_one_secret_day_per_block(world):
    J = draw(world, L)
    assert (J // L == np.arange(3)).all()
