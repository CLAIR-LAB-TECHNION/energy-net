"""Fast checks of the price game: bills, best responses, supply, and every theorem of THEORY.md."""

from dataclasses import replace

import numpy as np
import pytest

from research.s1_price_game import iso
from research.s1_price_game.certificate import cheapest
from research.s1_price_game.game import (M0, P0, SHOCK, SOL, T, People, Policy, baseline, make, net_load,
                                         new, old, respond, supply)
from research.s1_price_game.planner import planner
from research.s1_price_game.prosumers import LEVELS, average, moves, solve


@pytest.fixture(scope="module")
def small():
    mkt, p = make(3, n=5)
    return mkt.path(1, 60), replace(p, cap=np.array([5.0, 10.0, 13.5, 0.0, 10.0]),
                                    ev=np.array([0, 0, 0, 0, 10]))


def prices(seed, size=0.4):
    rng = np.random.default_rng(seed)
    return P0 + size * rng.standard_normal((T, 3, 5))


@pytest.fixture(scope="module")
def ref(small):
    return iso.today(*small)


def test_protection_under_random_prices(small, ref):
    """Theorem 1: with today's tariff as an option nobody pays more, whatever the ISO posts."""
    for seed in range(4):
        lam = prices(seed, 1.0)
        r = iso.evaluate(*small, Policy(lam, lam - 0.05, ((0.05, 0.3), (0.5, -0.2))), ref)
        assert (r["saving"] >= -1e-9).all()


def test_certificate_is_an_upper_bound(small, ref):
    """Theorem 3: no policy earns more than sum of today's costs - S (S on the same path)."""
    mkt, p = small
    top = ref["cost"].sum() - cheapest(mkt, p)
    found = [iso.evaluate(mkt, p, Policy(prices(s, x), prices(s, x), ((c, 0.0),)), ref)["profit"]
             for s, x, c in ((0, 0.1, 0.1), (1, 0.3, 0.2), (2, 0.05, 0.05))]
    found.append(iso.evaluate(mkt, p, iso.design(mkt, mkt, p, (0.2,), steps=1), ref)["profit"])
    assert max(found) < top and found[-1] > ref["profit"]


def test_savings_are_at_most_what_the_meter_shows(small, ref):
    """Lemma 1."""
    lam = prices(5)
    r = iso.evaluate(*small, Policy(lam, lam, ((0.1, 0.1),)), ref)
    assert (r["saving"] <= r["meter"] + 1e-9).all()


@pytest.mark.parametrize("i", [0, 2, 4])
def test_a_common_price_shift_changes_nothing(small, i):
    """Corollary 1: only price differences matter, because the baseline follows the daily sums."""
    lam = prices(i, 0.2)
    a, b = (respond(*small, i, lam + s, lam + s, 0.1, rounds=6) for s in (0.0, 1.0))
    assert a["cost"] == pytest.approx(b["cost"], abs=2e-3)
    assert a["use"] == pytest.approx(b["use"], abs=1e-6)


def test_bill_at_the_baseline_is_todays_bill(small):
    """A prosumer without a battery whose first estimate is right pays exactly today's bill."""
    mkt, p = small
    p = replace(p, shape=p.load / p.load.sum(1, keepdims=True))
    lam = prices(1)
    assert respond(mkt, p, 3, lam, lam, 0.3)["cost"] == pytest.approx(respond(mkt, p, 3)["cost"], abs=1e-9)


def test_bill_is_convex_only_within_todays_spread():
    """Section 5: 0 <= lam - mu <= p0 - mu0."""
    rng = np.random.default_rng(0)
    n = 100_000
    f = lambda g, b, l, m, c: old(b) + new(g, l, m) - new(b, l, m) + c / 2 * (g - b) ** 2
    lam, c = rng.uniform(0, 3, n), rng.uniform(0, 0.3, n)
    x, y = rng.normal(0, 2, (2, n)), rng.normal(0, 2, (2, n))
    bad = {}
    for name, gap in (("inside", rng.uniform(0, P0 - M0, n)), ("outside", rng.uniform(0.3, 1.0, n))):
        g = (lam, lam - gap, c)
        bad[name] = (f(*((x + y) / 2), *g) > (f(*x, *g) + f(*y, *g)) / 2 + 1e-9).mean()
    assert bad["inside"] == 0 and bad["outside"] > 0.01


def test_best_response_beats_other_policies(small):
    """The dynamic program is at least as good as the best responses to other prices."""
    mkt, p = small
    net, lam = net_load(mkt, p, 1), prices(7)
    down, up = moves(10.0, 2.5)
    nhat, zero = baseline(mkt, p, 1, 0.0), np.zeros((5, LEVELS))

    def cost(tables):
        g1, g2, gp, pr, wear, _ = average(*tables, net, 10.0, 0, mkt.Pz, mkt.pz, mkt.pw)
        n = nhat[:, :, None]
        return float(((lam * g1 + 0.05 * (g2 - 2 * n * g1 + n ** 2 * pr)) * mkt.pw[:, None]).sum()) + wear

    best = solve(lam, lam, net, nhat, 0.0, 0.1, 10.0, down, up, 0, mkt.Pz, mkt.pw, zero)
    assert best[2] == pytest.approx(cost(best[:2]), abs=1e-3)                # the average cost is right
    for s in range(3):
        q = prices(20 + s)
        other = solve(q, q, net, nhat, 0.0, 0.1, 10.0, down, up, 0, mkt.Pz, mkt.pw, zero)
        assert cost(other[:2]) >= best[2] - 1e-3


def test_the_car_gets_its_energy(small):
    mkt, p = small
    r = respond(mkt, p, 4, prices(2), prices(2), 0.1)
    losses = respond(mkt, replace(p, ev=np.zeros(5, np.int64)), 4, prices(2), prices(2), 0.1)["extra"]
    assert r["extra"] == pytest.approx(10 + losses, abs=0.7)
    away = respond(mkt, replace(p, cap=np.zeros(5)), 4, prices(2), prices(2), 0.1)["use"]
    assert away[:22] == pytest.approx(0) and (away * mkt.pw[:, None] * mkt.pz).sum() == pytest.approx(10)


def test_supply_uses_the_cheapest_plan(small):
    """Against a fine grid of plans for one step."""
    mkt, p = small
    trade = sum(net_load(mkt, p, i) for i in range(p.n))[:, mkt.ws].T
    s = supply(mkt, trade)
    t, w = 22, 1
    need = (trade + mkt.base[:, mkt.ws].T + SHOCK[mkt.zs] * mkt.peak)[mkt.ws == w, t]
    sizes, costs = mkt.blocks
    edge = np.concatenate([[0], np.cumsum(sizes)])

    def cost(D):
        y = np.maximum(need - D, 0)
        return (costs * np.clip(D - edge[:-1], 0, sizes)).sum() \
            + (1.8 * np.minimum(y, 0.1 * mkt.peak) + 10 * np.maximum(y - 0.1 * mkt.peak, 0)).mean()
    assert cost(s["plan"][t, w]) <= min(cost(D) for D in np.linspace(0, edge[-1], 2000)) + 1e-9


def test_planner_lies_between_today_and_the_bound(small, ref):
    q = planner(*small)
    now = ref["supply"]["cost"] + sum(o["wear"] for o in ref["out"])
    assert q["bound"] <= q["cost"] + 1e-6 and q["cost"] < now


def test_equal_batteries_need_the_penalty():
    """Ten equal batteries follow a target together. Without the penalty they all jump at once."""
    mkt, _ = make(0)
    mkt = mkt.path(5, 40)
    load = np.full((10, T), 0.25)
    p = People(load, load / 12.0, np.zeros(10), np.full(10, 10.0), np.zeros(10, np.int64), np.arange(10))
    target = planner(mkt, p)["use"]
    hit = [min(iso.tracking_prices(mkt, p, c, target, rounds=15)[1]) for c in (0.0, 0.2)]
    assert hit[1] < 0.5 * hit[0]


def test_rent_or_buy_rule_is_at_most_twice_the_best():
    """Theorem 6. Training any time between two changes is never better than right after the first of
    them, so the best schedule is found exactly by trying the times of the changes."""
    rng, worst = np.random.default_rng(0), 0.0
    for _ in range(300):
        n, M = 12, rng.uniform(0.5, 20)
        at, rate = np.sort(rng.uniform(0, 10, n)), rng.exponential(1.0, n)
        paid, since, clock = 0.0, 0.0, 0.0                  # the rule: loss since the last training
        active, k, end = 0.0, 0, 0.0
        while k < n or active > 0:
            nxt = at[k] if k < n else np.inf
            if active > 0 and since + active * (nxt - clock) >= M:
                clock += (M - since) / active               # the loss reaches M: train
                paid, since, active, end = paid + 2 * M, 0.0, 0.0, clock
            else:
                since += active * (nxt - clock)
                clock, active, k = nxt, active + rate[k], k + 1
        # best[j]: cheapest cost until time at[j] if it trains right after change j
        use = at <= end
        a, r = at[use], rate[use]
        loss = lambda i, stop: sum(r[q] * (stop - a[q]) for q in range(i, a.size) if a[q] < stop)
        best = []
        for q in range(a.size):
            best.append(M + min([loss(0, a[q])] + [best[i] + loss(i + 1, a[q]) for i in range(q)]))
        total = min([loss(0, end)] + [best[i] + loss(i + 1, end) for i in range(a.size)])
        assert paid <= 2 * total + 1e-9
        worst = max(worst, paid / total)
    assert worst > 1.5                                      # the bound is nearly reached


def test_day_starts_at_seven_and_the_sun_shines_at_noon():
    assert np.argmax(SOL) in (10, 11) and SOL[-1] < 0.05


def test_a_menu_is_never_worse_than_one_of_its_tariffs(small, ref):
    """The ISO can always close a tariff with a very high fee."""
    mkt, p = small
    lam = iso.design(mkt, mkt, p, (0.2,), steps=1).lam
    one = [iso.best_menu(mkt, p, Policy(lam, lam, ((c, 0.0),)), ref) for c in (0.05, 0.2, 0.8)]
    three = iso.best_menu(mkt, p, Policy(lam, lam, ((0.05, 0.0), (0.2, 0.0), (0.8, 0.0))), ref)
    worth = lambda x: iso.settle(mkt, p, x[0], ref, x[1])["profit"]
    assert worth(three) >= max(map(worth, one)) - 1e-6


def test_more_caution_never_serves_less(small, ref):
    """Lemma 2, and the ISO's search for the smallest caution that meets the limit."""
    mkt, _ = small
    lost = [supply(mkt, ref["trade"], g)["eue"] for g in (10.0, 20.0, 50.0, 200.0)]
    assert all(a >= b - 1e-12 for a, b in zip(lost, lost[1:]))
    cost = [supply(mkt, ref["trade"], g)["cost"] for g in (10.0, 20.0, 50.0)]
    assert cost[0] <= min(cost[1:]) + 1e-9                                  # 10 is the true cost
    limit = 0.5 * (lost[0] + lost[-1])                                      # can be reached
    assert supply(mkt, ref["trade"], iso.caution(mkt, ref["trade"], limit))["eue"] <= limit + 1e-12
    assert iso.caution(mkt, ref["trade"], 0.0) == 300.0                     # too few generators


def tiny(seed):
    """Two steps, two or three prosumers with batteries without losses, supply cost a * load^2 per step.
    A prosumer moves x kWh from step 2 to step 1. Its baseline is its net load, so with the penalty c the
    answer to the price difference d is x = d / (2 c), within its battery. Policies: (d, discount m)."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 4))
    net, cap, c = rng.uniform(1, 4, (n, 2)), rng.uniform(0, 1.5, n), rng.uniform(0.05, 0.3)
    net[:, 1] += 1.5                                        # evening peak
    a = 0.06

    def outcome(d, m):
        """(ISO profit, savings, supply cost) when everybody may keep today's tariff (x = 0)."""
        x = np.clip(d / (2 * c), -cap, cap)
        save = d * x - c * x ** 2 + m
        x, save = np.where(save > 1e-12, x, 0.0), np.maximum(save, 0.0)
        load = net.sum(0) + np.array([1, -1]) * x.sum()
        g = a * (load ** 2).sum()
        return P0 * net.sum() - save.sum() - g, save.sum(), g

    X = np.linspace(-cap.sum(), cap.sum(), 4001)
    S = min(a * ((net.sum(0) + np.array([1, -1]) * v) ** 2).sum() for v in X)
    return outcome, S


def test_certificate_against_the_true_distance_in_tiny_markets():
    """Theorem 3: the certificate is never below the true distance. Full search over all policies."""
    ratio = []
    for seed in range(12):
        outcome, S = tiny(seed)
        all_policies = [(d, m) for d in np.linspace(-1, 1, 81) for m in np.linspace(-0.5, 0.3, 81)]
        found = [outcome(*x) for x in all_policies]
        best = max(f[0] for f in found)
        for k in np.random.default_rng(seed).integers(0, len(found), 40):
            profit, save, g = found[k]
            assert best - profit <= save + g - S + 1e-9
        k = int(np.argmax([f[0] for f in found]))
        ratio.append(found[k][1] + found[k][2] - S)         # certificate of the best policy itself
    assert max(ratio) < 1.0 and min(ratio) >= -1e-9
    print("certificate of the best policy, NIS:", np.round(ratio, 3))
