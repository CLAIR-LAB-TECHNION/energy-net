"""Fast checks of the practice market and of the yardstick."""

from dataclasses import replace

import numpy as np
import pytest

from research.s2_continuous_game.game import BASE, C0, M0, P0, SOL, U, WEAR, X, Policy, crowd, hats, make, memory
from research.s2_continuous_game.prosumers import ETA, T
from research.s3_prosumer_network import computed
from research.s3_prosumer_network.market import (DAYS, N, OWNERS, PAST, SCALE, STEP, STORED, STRONG, UA, XA, Market, case,
                                                 designed, fit, people)

PEAK = 70.0


@pytest.fixture(scope="module")
def grid():
    return make(0, N)[0]


def one(seed=0, days=40, **kw):
    return case(np.random.default_rng(seed), PEAK, days, **kw)


def run(w, rule):
    """Plays all days. rule(w) gives the decisions. Returns energy of the batteries, trades, posted prices."""
    out = [], [], []
    for _ in range(w.days * T):
        price = w.now.copy()
        w.play(rule(w))
        for x, y in zip(out, (w.last.copy(), w.trade.copy(), price)):
            x.append(y)
    return [np.array(x) for x in out]


def test_bills_follow_the_formula_of_the_proposal():
    """Costs of one prosumer, added up again with simple loops."""
    k = one(1, reaction=False)
    w, rng = Market(0, PEAK, cases=[k]), np.random.default_rng(2)
    b, g, lam = run(w, lambda w: rng.uniform(-1, 1, w.E))
    i, total = 3, 0.0
    sums = [k.net[i, d].sum() for d in range(PAST)] + [g[d * T:(d + 1) * T, i].sum() for d in range(w.days)]
    bill = lambda x, l, m: l * x if x > 0 else m * x
    for d in range(w.days):
        x = k.xs[d:d + PAST]
        level, size = fit(np.array(sums[d:d + PAST])[None], x[None], np.array([k.kw[i] > 0]))
        for t in range(T):
            n = level[0] * k.shape[i, t] - size[0] * SOL[t] * k.xs[PAST + d]
            y, l = g[d * T + t, i], lam[d * T + t, 0]
            cost = bill(n, P0, M0) + bill(y, l, l - k.gap) - bill(n, l, l - k.gap) + k.c / 2 * (y - n) ** 2
            total += (d >= PAST) * (cost + WEAR * abs(b[d * T + t, i]))
    assert w.cost[i] == pytest.approx(total, rel=1e-9)


def test_batteries_obey_their_limits():
    k = one(3)
    w, rng, level = Market(0, PEAK, cases=[k]), np.random.default_rng(1), []
    b = run(w, lambda w: (level.append(w.s.copy()), rng.choice([-5.0, 5.0], w.E))[1])[0]
    level = np.array(level)
    assert (level >= -1e-9).all() and (level <= k.cap + 1e-9).all() and (np.abs(b) <= w.rate + 1e-12).all()
    after = level[:-1] + np.where(b[:-1] > 0, b[:-1] * ETA, b[:-1] / ETA)
    assert np.allclose(after, level[1:])


def test_an_idle_battery_earns_nothing_and_changes_nothing():
    w = Market(0, PEAK, cases=[one(4)])
    run(w, lambda w: np.zeros(w.E))
    assert np.abs(w.saved).max() < 1e-9 and np.allclose(w.sums, w.idle)


def test_prices_are_those_of_stage_1_and_react_to_demand_only_if_they_should():
    k = one(5, reaction=False)
    w, rng = Market(0, PEAK, cases=[k]), np.random.default_rng(0)
    lam = run(w, lambda w: rng.uniform(-1, 1, w.E))[2][:, 0]
    xs, us = k.xs[PAST:-1], k.us[PAST:-1]
    want = np.einsum("dx,du,txu->dt", hats(xs, X), np.zeros((xs.size, U.size)), k.lam)          # shape only
    for d in range(xs.size):
        want[d] = np.einsum("x,tu,txu->t", hats(xs[d:d + 1], X)[0], hats(us[d], U), k.lam)
    assert np.allclose(lam, want.ravel())
    hot = replace(k, react=np.array([STRONG, 0.0]))
    w = Market(0, PEAK, cases=[hot])
    move = run(w, lambda w: np.full(w.E, 1.0 if w.t % 12 < 6 else -1.0) * (w.day[0] >= PAST))[2][:, 0] - want.ravel()
    assert np.abs(move[:PAST * T]).max() < 1e-12 and np.abs(move[PAST * T:]).max() > 0.01


def test_demand_above_usual_raises_the_price_by_the_agreed_amount():
    w = Market(0, PEAK, cases=[replace(one(6), react=np.array([STRONG, 0.0]))])
    w.day[:] = PAST + 2
    w._night()
    calm = w.now[0]
    w.recent[:] = STEP
    w._post()
    assert w.now[0] - calm == pytest.approx(STRONG)


def test_the_value_of_stored_energy_cancels_out_over_time():
    """With discount 1, the extra reward of a whole stretch is the value of the energy at its end minus its start."""
    a, b = (Market(3, PEAK, markets=1, days=40, gamma=g) for g in (None, 1.0))
    rng, total = np.random.default_rng(0), np.zeros(OWNERS)
    start = b.s.copy()
    for _ in range(100):
        x = rng.uniform(-1, 1, (OWNERS, 1))
        out = []
        for w in (a, b):
            w.step_async(x)
            out.append(w.step_wait()[1])
        total += out[1] - out[0]
    assert np.allclose(total / SCALE, STORED * (b.s - start), atol=1e-4)


def test_what_prosumers_see_does_not_contain_the_shortage_or_the_demand():
    """Two markets with other shortages and demand but the same price look the same, apart from the price."""
    k = one(7)
    flat = replace(k, lam=np.full_like(k.lam, 0.7), react=np.zeros(2))
    other = replace(flat, us=-flat.us, rest=flat.rest + 1.0)
    a, b = (Market(0, PEAK, cases=[c]) for c in (flat, other))
    for w in (a, b):
        for _ in range(60):
            w.play(np.full(w.E, 0.2))
    assert np.array_equal(a.look(), b.look())


def test_answers_are_right_at_the_points_of_the_questions():
    w = Market(0, PEAK, cases=[one(8)])
    at = np.einsum("tij,xi,uj->txu", w.lam[0], hats(XA, X), hats(UA, U))
    assert np.allclose(w.ask[0], at) and np.isfinite(w.look()).all() and w.look().dtype == np.float32


def test_learning_algorithms_get_valid_episodes():
    """Time limits are marked as such, rewards are the scaled savings, and markets do not all end at once."""
    w = Market(1, PEAK, markets=3, days=35)
    obs, ends = w.reset(), 0
    for k in range(36 * T):
        was = w.day.copy()
        w.step_async(np.zeros((w.E, 1)))
        obs, r, done, info = w.step_wait()
        assert np.abs(r).max() < 1e-6 and obs.shape == (w.E, w.observation_space.shape[0])
        if done.any():
            e = int(np.flatnonzero(done)[0])
            assert info[e]["TimeLimit.truncated"] and info[e]["terminal_observation"].shape == obs[0].shape
            assert done.sum() % OWNERS == 0 and (w.day < w.days).all() and was.max() == w.days - 1
            ends += done.sum() // OWNERS
    assert ends >= 3 and SCALE > 0


def test_half_an_hour_of_a_computed_plan(grid):
    """The computed plan saves money, costs what the old game says, and its replay keeps to the limits."""
    rng = np.random.default_rng(9)
    p, cap = people(rng)
    p = replace(p, cap=cap)
    k = case(rng, grid.peak, 168, who=(p, cap), reaction=False, change=0.0)
    b, use = computed.best(k, grid, p)
    w, still = (computed.replay([k], [x], grid.peak) for x in (b, 0 * b))
    saved = (still.cost - w.cost).mean() / (w.days - PAST)
    assert saved > 0.3 and use.shape == (T, X.size, U.size)
    path = replace(grid, xs=k.xs[PAST:-1], us=k.us[PAST:-1])
    who = np.arange(8)
    old = crowd(path, p, Policy(k.lam, k.lam - k.gap, k.c), memory(p), who=who, noise=0.0)["cost"]
    assert (w.cost[who] / (w.days - PAST)).mean() == pytest.approx(old.mean(), abs=0.25)
    assert designed(0).c == pytest.approx(C0) and BASE.c > 0 and DAYS == 112


def test_the_noise_of_td3_really_changes():
    from research.s3_prosumer_network.train import build, quieter
    m = build("td3", Market(1, PEAK, markets=1, gamma=0.99), 0.99, 0)
    m.learn(OWNERS * 2)
    quieter(m, 0.0)
    assert np.abs(m.action_noise()).max() == 0
    quieter(m, 0.1)
    assert 0.05 < m.action_noise().std() < 0.2
