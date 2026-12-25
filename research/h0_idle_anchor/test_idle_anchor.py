"""Theorem H0.1, Propositions H0.2 and H0.3, and the known limits of the anchored tariff."""

import numpy as np
import pytest

from research.h0_idle_anchor.core import (DayOutcome, World, plan_price, respond,
                                          status_quo_price)
from research.n0_prosumer_model.response import Tariff, best_response


@pytest.fixture(scope="module", params=[("flat", False), ("tou", True)])
def scored(request):
    status, general = request.param
    p0 = status_quo_price(status)
    day = World(seed=3, n=8, days=2, general=general).day(1)
    return day, p0, DayOutcome(day, p0)


def test_joint_response_equals_single_best_responses(scored):
    day, p0, out = scored
    lam = p0 + 0.1 * np.sin(np.arange(48))
    Q, f = respond(day.prosumers, lam, 0.2, out.Q0)
    for i, p in enumerate(day.prosumers):
        r = best_response(p, Tariff(lam, curvature=0.2, reference=out.Q0[i]))
        assert np.allclose(Q[i], r.q, atol=1e-4) and abs(f[i] - r.private) < 1e-3


def test_theorem_holds_for_arbitrary_prices(scored):
    day, p0, out = scored
    rng = np.random.default_rng(0)
    for scale in (0.0, 0.05, 0.5):
        for c in (0.05, 0.5):
            r = out.score(p0 + scale * rng.standard_normal(48), c)
            assert r["worst_prosumer"] <= 1e-5                         # (a)
            assert r["profit"] >= r["profit_bound"] - 1e-2              # (b)
            assert r["loss"] <= r["bound"] + 1e-2                       # (c)
            if r["certificate"] == r["certificate"]:
                assert r["loss"] <= r["certificate"] + 1e-2             # H0.2


def test_exact_price_reaches_the_optimum_as_curvature_vanishes(scored):
    day, p0, out = scored
    losses = []
    for c in (1.0, 0.1, 0.003):
        r = out.score(plan_price(day.prosumers, day.grid, c, p0), c)
        losses.append(r["loss"])
        assert r["profit"] >= -1e-2                                     # (d)
        assert r["loss"] <= 0.25 * c * ((out.star.q - out.Q0) ** 2).sum() + 1e-2
    assert losses[0] >= losses[-1] - 1e-6 and losses[-1] < 0.02 * out.gain


def test_wrong_anchor_breaks_individual_rationality():
    """(H4) is needed: with a wrong anchor some prosumer pays more than under the status quo."""
    p0 = status_quo_price("flat")
    day = World(seed=3, n=8, days=2).day(1)
    out = DayOutcome(day, p0)
    lam = plan_price(day.prosumers, day.grid, 0.1, p0)
    wrong = out.Q0 * (1 + 0.5 * np.random.default_rng(1).standard_normal((8, 1)))
    Q, f = respond(day.prosumers, lam, 0.1, wrong)
    bills = Q @ lam + 0.05 * ((Q - wrong) ** 2).sum(1) + wrong @ (p0 - lam)
    assert (bills + f - out.Q0 @ p0 - out.f0).max() > 0.05


@pytest.mark.parametrize("c", [1.5, 3.0, 10.0])
def test_yesterdays_price_is_worse_than_idle_when_the_peak_alternates(c):
    beta, idle, yesterday = 1.0, 0.0, 0.0
    cost = lambda z: 0.5 * ((beta + z) ** 2 + z ** 2)
    for _ in range(400):
        idle = (beta + 2 * idle) / (2 * c)
        yesterday = -yesterday * (1 - 1 / c) + beta / (2 * c)
    assert np.isclose(idle, beta / (2 * (c - 1)))
    assert np.isclose(yesterday, beta / (2 * (2 * c - 1)))
    assert cost(idle) > cost(0.0) and cost(yesterday) > cost(0.0) > cost(-beta / 2)


def test_a_common_reference_only_shifts_the_linear_price(scored):
    """lam . y + c/2 |y - r|^2 and (lam - c r) . y + c/2 |y|^2 give the same responses."""
    day, p0, out = scored
    c, lam = 0.1, p0 + 0.1 * np.sin(np.arange(48) / 6)
    r = np.tile(out.Q0.mean(0), (len(out.Q0), 1))
    Q, _ = respond(day.prosumers, lam, c, r)
    same, _ = respond(day.prosumers, lam - c * r[0], c, np.zeros_like(r))
    assert np.allclose(Q, same, atol=1e-4)
