"""Theorem H2.1 (penalties have mean zero), Proposition H2.2 and Lemma H2.3."""

import numpy as np
from scipy.optimize import minimize_scalar

from research.h1_sliding_window.bound import AHEAD, penalties
from research.h1_sliding_window.core import (P0, Policy, World, respond, simulate, stored_value)
from research.h1_sliding_window.test_sliding_window import BAT, S0, V


def test_forecast_revisions_have_mean_zero():
    w = World(5, n=3, days=2, noise=0.0, outage_scale=3.0)
    t, load = 7, np.linspace(-1, 1, AHEAD)
    before = w.forecast(t, t + 1, AHEAD).price(load)
    now = w.forecast(t, t, 1)
    # exact average over the next hour's unit states, one unit up or down at a time
    p = np.where(w.down[:, t], w.stay, w.fail)
    total, live = np.zeros(AHEAD), np.flatnonzero(p > 0)
    for bits in range(2 ** live.size):
        state = np.zeros(p.size, bool)
        state[live] = [(bits >> j) & 1 for j in range(live.size)]
        prob = np.prod(np.where(state[live], p[live], 1 - p[live]))
        w.down[:, t + 1] = state
        total += prob * w.forecast(t + 1, t + 1, AHEAD).price(load)
    assert np.allclose(total, before, atol=1e-9)
    assert np.allclose(now.weights.sum(0), 1)


def test_penalties_vanish_without_news():
    w = World(5, n=3, days=2, noise=0.0, outage_scale=0.0)
    use, hold = penalties(w, simulate(w, Policy(c=0.03), stored_value(w)))
    assert np.abs(use).max() < 1e-9 and np.abs(hold).max() < 1e-9


def test_penalized_bound_is_tight_for_one_commitment():
    slope, load, prob = np.array([0.5, 1.0, 4.0]), np.array([3.0, 2.0, 5.0]), np.array([.5, .3, .2])
    wear = 0.8
    cost = lambda x, w: 0.5 * slope[w] * (load[w] + x) ** 2 + wear * abs(x)
    fit = lambda f: minimize_scalar(f, bounds=(-4, 4), method="bounded", options=dict(xatol=1e-10))
    best = fit(lambda x: sum(prob[w] * cost(x, w) for w in range(3)))
    g = slope * (load + best.x)
    m = g - prob @ g
    free = sum(prob[w] * fit(lambda x: cost(x, w)).fun for w in range(3))
    paid = sum(prob[w] * fit(lambda x: cost(x, w) - m[w] * x).fun for w in range(3))
    assert free < best.fun - 0.1 and np.isclose(paid, best.fun, atol=1e-6)


def test_free_references_implement_a_given_schedule():
    """Interior schedule: wear enters with a known sign, stored energy with value V."""
    c, lam = 0.4, P0 + 0.1 * np.sin(np.arange(6))
    x_hat = np.array([[0.5, 0.4, -0.3, 0.2, -0.4, -0.2], [0.6, 0.3, 0.2, -0.2, -0.3, 0.1],
                      [-0.5, 0.3, -0.4, 0.2, -0.3, 0.1]])
    # marginal private cost: wear, minus the value of the energy that reaches the battery
    s = np.where(x_hat > 0, BAT.wear[:, None] - V * BAT.eta_c[:, None],
                 -BAT.wear[:, None] - V / BAT.eta_d[:, None])
    start = np.array([5.0, 5.0, 3.0])
    x, _, _ = respond(BAT, start, lam, c, V, reference=x_hat + (lam + s) / c)
    assert np.abs(x - x_hat).max() < 1e-4 and S0.shape == start.shape
