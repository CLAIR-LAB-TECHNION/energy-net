"""Fast checks of the continuous game."""

from dataclasses import replace

import numpy as np
import pytest

from research.s2_continuous_game import iso
from research.s2_continuous_game.check_solver import foresight
from research.s2_continuous_game.game import (BASE, COSTS, GAP_MAX, GAP_MIN, M0, P0, PU, PW, RESERVE, SOL, U,
                                              UNSERVED, UQ, VOLL, WQ, X, Policy, believed, crowd, demand, draw,
                                              expected_supply, grow, hats, locate, make, measured_supply, memory,
                                              net_mean, on_path)
from research.s2_continuous_game.planner import best_plan, cheapest
from research.s2_continuous_game.prosumers import T, _best, _value


@pytest.fixture(scope="module")
def small():
    mkt, p = make(0, 12)
    return mkt, replace(p, ev=np.where(np.arange(12) == 2, 10.0, 0.0))


def prices(seed, size=0.15):
    """Random smooth prices."""
    rng = np.random.default_rng(seed)
    hour = 2 * np.pi * np.arange(T) / T
    day = sum(rng.normal(0, size) * f(k * hour) for k in (1, 2, 3) for f in (np.sin, np.cos))
    return P0 + day[:, None, None] + rng.normal(0, size) * (X[:, None] - 0.8) + 0.05 * U


def test_decisions_are_the_best_of_a_fine_grid():
    """Golden section against trying many amounts, for a battery and a car, with random convex values."""
    rng = np.random.default_rng(0)
    for _ in range(60):
        level, need = np.linspace(0, 1, 21), np.linspace(0, 1, 6)
        row = (rng.uniform(0, 3) * (1 - level) ** 2)[:, None] + rng.uniform(0, 4) * need ** 2 - rng.uniform(0, 3) * level[:, None]
        lam = rng.uniform(0, 1.5)
        args = (0, lam, lam - rng.uniform(0, 0.16), rng.uniform(-2, 2), rng.uniform(-2, 2), rng.uniform(0, 0.4),
                rng.uniform(-0.3, 0.3), rng.uniform(0.01, 0.15), 10.0)
        s, r, left = rng.uniform(0, 10), rng.uniform(0, 8), 8.0
        b, e = _best(*args, 2.5, s, r, True, left, row, 3.5)
        got = _value(b, e, *args, s, r, left, row)
        lo, hi = max(-2.5, -s * 0.95), min(2.5, (10 - s) / 0.95)
        tried = min(_value(x, y, *args, s, r, left, row) for x in np.linspace(lo, hi, 61)
                    for y in np.linspace(max(r - left, 0), min(3.5, r), 41))
        assert got <= tried + 2e-3


def test_shortages_are_calibrated(small):
    mkt, p = small
    first = replace(p, ev=np.zeros(p.n))                    # before anybody has a car
    ref = iso.base(mkt, first)
    assert ref["supply"]["eue"] / demand(mkt, first) == pytest.approx(UNSERVED, rel=0.05)


def test_power_plants_grow_with_demand(small):
    """With many cars, the old plants fail. After growing, the base tariff meets the limit again."""
    mkt, p = small
    q = replace(p, ev=np.full(p.n, 10.0))
    trade = net_mean(q)[:, :, None] + crowd(mkt, q, path=False)["use"].sum(0)
    big = grow(mkt, q, trade)
    share = lambda m: expected_supply(m, trade)["eue"] / demand(m, q)
    assert big.fleet > mkt.fleet and share(mkt) > 2 * UNSERVED and share(big) <= UNSERVED * 1.01
    assert grow(big, p, net_mean(p)[:, :, None] + 0 * trade).fleet == big.fleet


def test_the_weight_rises_with_the_failure():
    from research.s2_continuous_game.changes import raised
    assert raised(VOLL, 0.05) == pytest.approx(100 * VOLL)                  # 5% not served
    assert raised(VOLL, 2 * UNSERVED) == pytest.approx(2 * VOLL) and raised(VOLL, 0.0) == VOLL
    assert 40 * P0 == pytest.approx(VOLL)


def test_every_tariff_has_the_penalty_and_a_gap():
    assert BASE.c > 0 and (BASE.lam - BASE.mu == pytest.approx(GAP_MAX)) and GAP_MIN > 0
    with pytest.raises(AssertionError):
        Policy(BASE.lam, BASE.mu, 0.0)


def test_the_plan_is_the_cheapest(small):
    """Against a fine grid of plans for one step and one weather point."""
    mkt, p = small
    trade = np.repeat(net_mean(p)[:, :, None], U.size, 2)
    plan, t, w = expected_supply(mkt, trade)["plan"], 24, 2
    need = trade[t, w, 0] + mkt.others[t] - mkt.utility[t] * X[w] + mkt.shock(UQ)
    edge = np.concatenate([[0], np.cumsum(mkt.sizes)])

    def cost(D):
        gap = np.maximum(need - D, 0)
        lost = np.maximum(gap - 0.1 * mkt.fleet, 0)
        return (COSTS * np.clip(D - edge[:-1], 0, mkt.sizes)).sum() + (RESERVE * (gap - lost) + VOLL * lost) @ WQ
    assert cost(plan[t, w]) <= min(map(cost, np.linspace(0, edge[-1], 3000))) + 1e-3


def test_more_caution_never_serves_less(small):
    mkt, p = small
    trade = np.repeat(net_mean(p)[:, :, None], U.size, 2)
    lost = [expected_supply(mkt, trade, g)["eue"] for g in (10.0, 30.0, 100.0, 1000.0)]
    assert all(a >= b - 1e-12 for a, b in zip(lost, lost[1:])) and lost[-1] < lost[0]


def test_nobody_expects_to_pay_more(small):
    """Protection: whatever the prices, choosing by expected cost never makes anybody worse off on average."""
    mkt, p = small
    know = mkt.path(5, 730)
    ref = iso.base(mkt, p, know), iso.base(mkt, p, know)
    for seed in range(3):
        lam = prices(seed, 0.3)
        out, _ = iso.judge(know, know, p, Policy(lam, lam - 0.05, 0.1, 0.1), ref)
        assert out["worse"] == 0 and out["saving"] >= 0


def test_a_common_price_shift_changes_nothing_if_panels_are_known(small):
    mkt, p = small
    path = replace(mkt, panels="size").path(5, 200)
    a, b = (crowd(path, p, Policy(prices(1) + s, prices(1) + s - GAP_MIN, 0.2), rounds=15)["cost"] for s in (0.0, 0.5))
    assert a == pytest.approx(b, abs=0.03)


def test_best_responses_are_close_to_the_bound(small):
    """Never below the bound that knows the future. Above it by at most 20% of what the tariff saves, because
    knowing 25 days of weather in advance is worth something."""
    mkt, p = small
    path, pol = mkt.path(5, 25), Policy(prices(3), prices(3) - GAP_MIN, 0.2)
    for i in (0, 2, 4):
        got = crowd(path, p, pol, rounds=20, who=[i], noise=0.0)["cost"][0]
        low = foresight(path, p, i, pol)
        now = crowd(path, p, who=[i], noise=0.0)["cost"][0]
        assert low - 1e-3 <= got <= low + 0.2 * max(now - low, 0.5)


def test_bound_and_planner(small):
    mkt, p = small
    short = mkt.path(5, 30)
    q, ref = best_plan(mkt, p, short), iso.base(mkt, p, short)
    g, wear = q["control"](short)
    cost = measured_supply(short, g + hats(short.xs, X) @ net_mean(p).T, q["plan"])["cost"] + wear
    now = ref["measured"]["cost"] + ref["wear"].sum()
    assert q["bound"] <= cost + 1e-6 and cost < now


def test_tracking_brings_the_group_to_its_target(small):
    mkt, p = small
    goal = best_plan(mkt, p, mkt.path(5, 30))["use"]
    _, miss, _ = iso.track(mkt, p, 0.2, goal, rounds=20)
    assert min(miss) < 0.35 * miss[0]


def test_new_people_and_cars():
    from research.s2_continuous_game.changes import CAR, change, history
    _, p = make(1, 40)
    kinds = np.full(40, "", object)
    kinds[:3] = ["car", "panels", "move"]
    q = change(np.random.default_rng(0), p, kinds)
    assert q.ev[0] == CAR and 5 <= q.kw[1] <= 15 and not np.allclose(q.load[2], p.load[2])
    assert np.allclose(q.load[3:], p.load[3:])
    assert len(history(0, p, 6, "fast electrification")) == 6


def test_real_production_is_random_but_right_on_average(small):
    mkt, p = small
    path = mkt.path(5, 400)
    i = int(np.argmax(p.kw * (p.cap == 0))) if (p.kw * (p.cap == 0)).max() > 0 else int(np.argmax(p.kw))
    a, b = (crowd(path, replace(p, cap=np.zeros(p.n), ev=np.zeros(p.n)), who=[i], noise=v)["trade"][0] for v in (0.0, 0.15))
    assert np.abs(a - b).max() > 0.05 and a.mean() == pytest.approx(b.mean(), abs=0.01)
    assert (SOL >= 0).all() and M0 < P0 and memory(p).fit.shape == (p.n, 2) and draw(np.random.default_rng(0), 5).n == 5
    assert PW.sum() == pytest.approx(1) and PU.sum() == pytest.approx(1) and cheapest is not None


def test_prices_with_the_same_level_on_every_day():
    lam = iso.same_level(prices(3))
    day = (lam @ PU).mean(0)
    assert day == pytest.approx(np.full(X.size, day[0])) and PW @ day == pytest.approx(PW @ (prices(3) @ PU).mean(0))


def test_cheap_training_episodes_agree_with_the_full_search(small):
    """PPO (learn.py) starts each search from the answers to the fixed tariff. Three rounds have to be enough."""
    pytest.importorskip("gymnasium")
    from research.s2_continuous_game import learn
    mkt, p = small
    base = Policy(prices(1), prices(1) - GAP_MIN, 0.2)
    ground = learn.Leader(0, mkt, base, p.n, days=60, years=1)
    home = ground.prepare(p, 3)
    pol = learn.tariff(base, 0.1 * np.random.default_rng(0).standard_normal(learn.SIZE))
    cheap, full = ground.quick(home, pol), ground.quick(dict(home, mem=memory(p)), pol, rounds=12)
    assert cheap[0] == pytest.approx(full[0], abs=0.03) and learn.SIZE == 25
    assert home["facts"].shape == (4,) and np.abs(home["facts"]).max() < 10


def test_prosumers_see_prices_and_not_shortages(small):
    """With other shortages but the same prices, they do the same. Prices that rise with the shortage show it."""
    mkt, p = small
    a = mkt.path(5, 20)
    b = replace(a, us=a.us[::-1].copy())
    x, y = (crowd(q, p, BASE, rounds=3)["trade"] for q in (a, b))
    assert np.array_equal(x, y)
    wi, wf = locate(a.xs, X)
    true = hats(a.us, U).reshape(*a.us.shape, U.size)
    rising = np.broadcast_to(P0 + 0.05 * U, (T, X.size, U.size)).copy()
    got = believed(rising, wi, wf, on_path(rising, wi, wf, *locate(a.us, U)))
    assert np.allclose(got, true, atol=1e-6)


def test_a_price_that_fits_several_shortages_leaves_doubt(small):
    """The true value always stays possible, and earlier prices decide between the others."""
    mkt, _ = small
    a = mkt.path(6, 60)
    lam = prices(2) + 0.05 * np.array([0.0, 2.0, 1.0, 2.5, 3.0, 4.0]) - 0.05 * U      # falls between -0.5 and 1
    wi, wf = locate(a.xs, X)
    got = believed(lam, wi, wf, on_path(lam, wi, wf, *locate(a.us, U)))
    true = hats(a.us, U).reshape(*a.us.shape, U.size)
    right = np.minimum(got, true).sum(2)
    assert np.allclose(got.sum(2), 1, atol=1e-5) and right.min() > 0 and right.mean() > 0.9
