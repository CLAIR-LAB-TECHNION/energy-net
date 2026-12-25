"""Theorem H3.1, Proposition H3.2 and the limits of the tariff with an estimated baseline."""

import numpy as np
import pytest

from research.h3_unknown_baseline.core import P0, Baseline, Outcome, World, respond
from research.n0_prosumer_model.response import Tariff, best_response


@pytest.fixture(scope="module")
def day():
    ps, grid, _ = World(seed=3, n=8, history=2, days=1).day(2)
    return Outcome(ps, grid)


def bill(y, lam, c, A):
    return y @ lam + 0.5 * c * ((y - A) ** 2).sum(-1) + A @ (P0 - lam)


@pytest.mark.parametrize("scale", [0.0, 0.2, 1.0])
@pytest.mark.parametrize("c", [0.1, 0.5])
def test_accounting_of_baseline_errors(day, scale, c):
    rng = np.random.default_rng(4)
    E = scale * rng.standard_normal(day.D.shape)
    lam = P0 + 0.1 * rng.standard_normal(48)
    r = day.score(lam, c, day.D + E, margin=0.05)
    X = r["Q"] - day.D
    s = E @ (P0 - lam) + 0.5 * c * (E ** 2).sum(1)
    assert (r["excess"] <= s - 0.05 + 1e-5).all()                              # (a)
    g = day.grid.price(r["Q"].sum(0))
    floor = (lam - g) @ X.sum(0) + (E @ (P0 - lam)).sum() \
        + 0.5 * c * ((X - E) ** 2).sum() - 0.05 * len(E)
    assert r["profit"] >= floor - 1e-2                                          # (b)
    from research.n0_prosumer_model.social import solve_social
    star = solve_social(day.ps, day.grid).q - day.D
    bound = (g - lam) @ (X - star).sum(0) + 0.25 * c * ((star - E) ** 2).sum()
    assert day.gain - r["captured"] <= bound + 1e-2                             # (c)


def test_exact_baseline_protects_everyone_and_a_wrong_one_does_not(day):
    lam = P0 + 0.15 * np.sin(np.arange(48) / 8)      # slow, so load errors do not average out
    assert day.score(lam, 0.1, day.D)["excess"].max() <= 1e-5
    wrong = day.D * (1 + 0.5 * np.random.default_rng(1).standard_normal((8, 1)))
    assert day.score(lam, 0.1, wrong)["excess"].max() > 0.01


def test_free_choice_protects_everyone_but_pays_inactive_prosumers(day):
    """Theorem H3.1 for the menu min(bill, old bill): the reading of a prosumer that moved,
    shown by an inactive one, is charged at least r less than under the old tariff."""
    lam = P0 + 0.15 * np.sin(np.arange(48) / 8)
    r = day.score(lam, 0.1, day.D, opt_out=True)
    assert r["excess"].max() <= 1e-9
    Q, f = respond(day.ps, lam, 0.1, day.D)
    moved = np.abs(Q - day.D).sum(1) > 0.5
    assert moved.any()
    for i in np.flatnonzero(moved):
        rent = f[i] + P0 @ (Q[i] - day.D[i])
        tau = min(bill(Q[i], lam, 0.1, day.D[i]), P0 @ Q[i])
        assert rent > 0 and tau <= P0 @ Q[i] - rent + 1e-5


def test_opt_out_turns_cancelling_errors_into_a_loss():
    z = np.random.default_rng(0).normal(0, 1, (400, 200))
    assert abs(z.sum(1).mean()) < 3
    assert np.isclose(np.minimum(z, 0).sum(1).mean(), -200 / np.sqrt(2 * np.pi), rtol=0.03)


def test_response_and_baseline_estimator(day):
    lam = P0 + 0.1 * np.cos(np.arange(48))
    Q, _ = respond(day.ps, lam, 0.2, day.D + 0.1)
    r = best_response(day.ps[0], Tariff(lam, curvature=0.2, reference=day.D[0] + 0.1))
    assert np.allclose(Q[0], r.q, atol=1e-4)
    b, load, solar = Baseline(1), np.linspace(1, 2, 48), np.linspace(0, 1, 48)
    for k in range(30):
        sun = 0.5 + 0.5 * np.sin(k)
        b.observe(0, k, sun, load - sun * solar)
    assert np.abs(b.predict(30, 0.3)[0] - (load - 0.3 * solar)).max() < 0.02
