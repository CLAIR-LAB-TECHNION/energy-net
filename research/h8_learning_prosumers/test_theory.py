"""The three theorems of THEORY.md on the simulator: python -m pytest research/h8_learning_prosumers"""

import numpy as np
import pytest

from research.h5_strategic.core import P0, T, Design, prices
from research.h7_checked_days.model import CheckedWorld, Checks, Rule, realized, whole
from research.h8_learning_prosumers.adjusted import adjusted, fixed_price_cost, full_days, later

RULES = {
    "announced": Rule(trust=1.0),
    "all days": Rule(source="secret", trust=0.37, checks=0, rest=False),
    "daily totals": Rule(source="none", trust=0.0, level=True, checks=0, rest=False),
    "combined": Rule(source="secret", trust=0.37, level=True, checks=0, rest=False),
    "regression": Rule(source="regression", checks=0, rest=False),
}
L, DAYS = 5, 20


@pytest.fixture(scope="module", params=[False, True], ids=["history", "new"])
def market(request):
    w = CheckedWorld(2, days=DAYS, n=4, profile=0.5, new=request.param)
    return w, prices(w, Design(), w.frozen.sum(0)), int(np.argmax(w.bat.cap))


@pytest.mark.parametrize("name", RULES)
def test_later_is_the_transposed_map(market, name):
    """later() against one unit step in every hour of a day."""
    w, v, i = market
    rule, rng = RULES[name], np.random.default_rng(0)
    ck, y = Checks(w, rule, L), rng.normal(size=(DAYS, T))
    zero = np.zeros((DAYS, T))
    base = realized(w, rule, ck, i, zero, v)[0]
    for gamma in (1.0, 0.8):
        back = later(w, rule, ck, i, v, y, gamma)
        for d in (0, 3, int(ck.announced[i, 1]), 12):
            for t in (0, 11, 19):
                e = zero.copy()
                e[d, t] = 1
                moved = realized(w, rule, ck, i, e, v)[0] - base
                want = (gamma ** (np.arange(DAYS) - d) * (moved * y).sum(1))[d:].sum()
                assert back[d, t] == pytest.approx(want, abs=1e-9)


@pytest.mark.parametrize("gamma", [1.0, 0.9, 0.5])
@pytest.mark.parametrize("name", RULES)
def test_theorem_1(market, name, gamma):
    """The best plan is also best at its own adjusted prices, and an idle battery is not."""
    w, v, i = market
    rule = RULES[name]
    ck = Checks(w, rule, L)
    b, wear, cost = whole(w, rule, ck, i, v, gamma)
    price, _ = adjusted(w, rule, ck, i, v, b, gamma)
    mine, best = fixed_price_cost(w, i, price, b, wear, gamma)
    assert mine == pytest.approx(best, abs=2e-3 * max(1, abs(best)))
    idle = 0 * b
    mine, best = fixed_price_cost(w, i, adjusted(w, rule, ck, i, v, idle, gamma)[0], idle, 0 * wear, gamma)
    assert mine > best + 1e-3


def test_daily_totals_change_no_difference_between_hours(market):
    """Corollaries 1c and 1d."""
    w, v, i = market
    y = np.random.default_rng(1).normal(size=(DAYS, T))
    part = {k: later(w, RULES[k], Checks(w, RULES[k], L), i, v, y) for k in RULES}
    assert np.ptp(part["daily totals"], axis=1).max() < 1e-12
    difference = part["combined"] - part["all days"]
    assert np.ptp(difference, axis=1).max() < 1e-12


def test_average_of_all_days_keeps_the_share(market):
    """Corollary 1b: constant prices and no quadratic charge."""
    w, v, i = market
    rule = RULES["all days"]
    ck, same = Checks(w, rule, L), np.tile(v[3], (DAYS, 1))
    kappa = full_days(rule, ck, i)
    assert np.allclose(later(w, rule, ck, i, v, same), kappa[:, None] * same)


def test_first_readings_count_more():
    """1.91 times the trust with decay 0.65."""
    s = sum(0.65 ** k / sum(0.65 ** a for a in range(k + 1)) for k in range(200))
    assert s == pytest.approx(1.907, abs=1e-3)


@pytest.mark.parametrize("name", RULES)
def test_theorem_2(market, name):
    """A (battery) and B (changed habits) have equal readings, so equal baselines."""
    w, v, i = market
    rule = RULES[name]
    ck = Checks(w, rule, L)
    shift = np.zeros(T)
    shift[19], shift[12] = -2.0, 2.0
    move = np.tile(shift, (DAYS, 1))
    a = realized(w, rule, ck, i, move, v)[0]                # A: net load n, battery move
    keep = w.net
    try:
        w.net = keep.copy()
        w.net[i] = keep[i] + move                           # B: net load n + move, battery idle
        bb = realized(w, rule, ck, i, 0 * move, v)[0]
    finally:
        w.net = keep
    assert np.allclose(a, bb)
    ea, eb = a - keep[i], bb - keep[i] - move
    size = np.linalg.norm(move, axis=1)
    assert (np.linalg.norm(ea, axis=1) + np.linalg.norm(eb, axis=1) >= size - 1e-9).all()


def test_theorem_2c_combined_rule_is_on_the_line(market):
    w, v, i = market
    rule, keep = RULES["combined"], w.net
    ck, shift = Checks(w, rule, L), np.zeros(T)
    shift[19], shift[12] = -2.0, 2.0
    move = np.tile(shift, (DAYS, 1))
    try:
        w.net = w.frozen.copy()                             # the first estimate is right for A
        error = realized(w, rule, ck, i, move, v)[0] - w.net[i]
    finally:
        w.net = keep
    assert np.allclose(error[:L], 0) and np.allclose(error[L:], 0.37 * shift)
