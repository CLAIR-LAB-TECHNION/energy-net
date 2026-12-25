"""Theorems H1.1 and H1.2, Proposition H1.3, and the limits of the sliding window."""

import numpy as np
import pytest

from research.h1_sliding_window.core import (Batteries, Policy, World, clairvoyant, respond,
                                             score, simulate, stored_value)

L, C, V = 12, 0.05, 0.25
BAT = Batteries(cap=np.array([10.0, 13.5, 6.0]), rate_c=np.array([5.0, 5.0, 2.0]),
                rate_d=np.array([5.0, 6.0, 2.0]), eta_c=np.array([0.95, 0.9, 1.0]),
                eta_d=np.array([0.95, 0.92, 1.0]), wear=np.array([0.01, 0.02, 0.005]))
S0 = np.array([5.0, 0.0, 6.0])


def hours_cost(x, wear, price):
    return price * x + 0.5 * C * x ** 2 + wear


def value(s, price):
    """V(s): [N] least cost of the window with stored energy worth V at its end."""
    x, wear, level = respond(BAT, s, price, C, V)
    return hours_cost(x, wear, price).sum(1) - V * level[:, -1]


def closed_loop(price, hours, revise=None):
    s, cost, levels, xs = S0.copy(), [], [S0.copy()], []
    for t in range(hours):
        window = price[t:t + L].copy()
        x, wear, level = respond(BAT, s, window, C, V)
        paid = price[t] if revise is None else revise(t, window[0])
        cost.append(paid * x[:, 0] + 0.5 * C * x[:, 0] ** 2 + wear[:, 0])
        s = level[:, 0]
        levels.append(s); xs.append(x[:, 0])
    return np.array(cost), np.array(levels), np.array(xs)


@pytest.mark.parametrize("seed", [0, 1])
def test_losses_never_accumulate(seed):
    price = np.random.default_rng(seed).choice([-0.2, 0.1, 0.3, 1.5], 80 + L)
    cost, levels, _ = closed_loop(price, 80)
    total = np.cumsum(cost, axis=0)
    for k in range(1, 81, 8):
        promise = -V * S0 - value(levels[k], price[k:k + L])
        assert (total[k - 1] <= promise + 1e-5).all()                 # Theorem H1.1


def test_revised_prices_break_the_bound():
    """(S1) is needed: high prices that are cancelled just before use make losses grow."""
    price = np.tile([0.3] * 4 + [1.5] * 2, 40)
    honest = np.cumsum(closed_loop(price, 180)[0], axis=0)
    broken = np.cumsum(closed_loop(price, 180, lambda t, p: min(p, 0.3))[0], axis=0)
    assert honest[-1].max() < 0
    assert (broken[179] - broken[89] > 1.0).all() and (broken[89] > 1.0).all()


def slope_change(new_price):
    """kappa of each battery: largest slope of phi_plus - phi on a grid of levels."""
    out = []
    for i in range(3):
        one = Batteries(**{k: v[[i]] for k, v in vars(BAT).items()})
        grid = np.linspace(0, one.cap[0], 60)
        diff = []
        for s in grid:
            x, wear, level = respond(one, np.array([s]), np.array([new_price]), C, V)
            diff.append(float(hours_cost(x, wear, new_price).sum() - V * level[0, -1] + V * s))
        out.append((np.abs(np.diff(diff) / np.diff(grid)).max(), np.ptp(diff)))
    return np.array(out).T


@pytest.mark.parametrize("new_price", [-0.2, 0.1, 0.25, 1.5])
def test_a_new_price_moves_old_plans_by_a_bounded_amount(new_price):
    price = np.random.default_rng(5).uniform(0, 0.6, L)
    kappa, _ = slope_change(new_price)
    x, _, level = respond(BAT, S0, price, C, V)
    y, _, after = respond(BAT, S0, np.append(price, new_price), C, V)
    moved = ((y[:, :L] - x) ** 2).sum(1)
    ends = np.abs(after[:, L - 1] - level[:, -1])
    assert (moved <= kappa * ends / C + 1e-4).all()                    # Theorem H1.2
    assert (ends <= BAT.cap + 1e-6).all()


def test_regret_of_the_window_is_bounded():
    """Proposition H1.3, second display, against the best plan with all prices known."""
    hours = 36
    price = np.random.default_rng(2).choice([0.1, 0.3, 0.8], hours + L)
    cost, levels, _ = closed_loop(price, hours)
    x, wear, best = respond(BAT, S0, price[:hours], C, V)
    regret = cost.sum(0) - hours_cost(x, wear, price[:hours]).sum(1)
    osc = {p: slope_change(p)[1] for p in np.unique(price)}
    bound = (value(best[:, -1], price[hours:hours + L]) - value(levels[-1], price[hours:hours + L])
             + sum(osc[price[t + L]] for t in range(hours)))
    assert (regret <= bound + 1e-3).all()


@pytest.fixture(scope="module")
def world():
    w = World(2, n=4, days=2)
    return w, stored_value(w)


def test_no_policy_beats_full_foresight(world):
    w, v = world
    idle = w.realized(0, w.hours).cost(np.zeros(w.hours))
    best = idle - clairvoyant(w, v)
    for pol in (Policy(1, 24, "value", 0.03), Policy(24, 24, "value", 0.03),
                Policy(1, 6, "keep", 0.03)):
        assert score(w, simulate(w, pol, v), v)["saving"] <= best + 1e-3


def test_forecast_probabilities_match_the_outage_chain(world):
    w, _ = world
    rng = np.random.default_rng(0)
    down = np.repeat(w.down[:, [5]], 40000, axis=1)
    for _ in range(4):
        down = rng.random(down.shape) < np.where(down, w.stay[:, None], w.fail[:, None])
    lead = 4
    long_run = np.where(w.stay > 0, w.rate, 0.0)
    p = long_run + (w.down[:, 5] - long_run) * (w.stay - w.fail) ** lead
    assert np.abs(down.mean(1) - p).max() < 0.01
    grid = w.forecast(5, 8, 1)
    exact = w.realized(8, 1)
    assert np.allclose(grid.weights.sum(0), 1) and np.allclose(exact.weights.max(0), 1)
