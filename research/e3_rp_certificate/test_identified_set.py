"""Tests of the revealed-preference identified sets (run: python -m pytest research -q).

Synthetic device: h(b) = 1/2 sum_t w_t b_t^2 (w > 0). Under a tariff with device-space
marginal price a + c b the response is b = -a / (c + w), and the logged effective price is
pi = a + c b = -w b (so -pi is the gradient of h, as Lemma C3.0 requires).
"""

import numpy as np

from research.e3_rp_certificate.identified_set import IdentifiedSet, afriat_slack

T = 6
RNG = np.random.default_rng(11)
W = RNG.uniform(0.5, 2.0, T)


def respond(a, c):
    return -a / (c + W)


def history(k_count, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0.0, 1.0, (k_count, T))
    c = rng.choice([0.0, 0.5, 1.0], k_count)
    b = np.stack([respond(a[k], c[k]) for k in range(k_count)])
    return a, c, b, a + c[:, None] * b


def test_convex_data_is_rationalizable_and_a_violation_is_detected():
    _, _, b, pi = history(6)
    assert afriat_slack(b, pi) <= 1e-8
    bad_b = np.array([np.zeros(T), np.ones(T)])
    bad_pi = np.array([np.zeros(T), np.ones(T)])   # price and quantity rise together
    assert afriat_slack(bad_b, bad_pi) > 1e-3


def test_true_response_is_inside_and_bounds_sit_inside_the_ball_box():
    _, _, b, pi = history(6)
    ident = IdentifiedSet(b, pi)
    a_new, c_new = RNG.normal(0.0, 1.0, T), 0.7
    truth = respond(a_new, c_new)
    assert ident.contains(truth, a_new, c_new)
    lo, hi = ident.bounds(a_new, c_new)
    box_lo, box_hi = ident.ball_box(a_new, c_new)
    assert np.all(lo <= truth + 1e-5) and np.all(truth <= hi + 1e-5)
    assert np.all(box_lo <= lo + 1e-9) and np.all(hi <= box_hi + 1e-9)


def test_a_logged_tariff_collapses_the_set():
    """Proposition C3.3: posting a logged tariff again leaves only the logged response."""
    a, c, b, pi = history(6)
    k = int(np.argmax(c))                            # a day with c > 0
    lo, hi = IdentifiedSet(b, pi).bounds(a[k], c[k])
    assert np.all(hi - lo <= 2e-3)
    assert np.all(np.abs(0.5 * (lo + hi) - b[k]) <= 2e-3)


def test_more_data_never_widens_the_set():
    """Theorem #4.1(b): nested histories give nested sets."""
    _, _, b, pi = history(8, seed=3)
    a_new, c_new = RNG.normal(0.0, 1.0, T), 0.5
    widths = []
    for k_count in (3, 5, 8):
        lo, hi = IdentifiedSet(b[:k_count], pi[:k_count]).bounds(a_new, c_new)
        widths.append(hi - lo)
    assert np.all(widths[1] <= widths[0] + 1e-4)
    assert np.all(widths[2] <= widths[1] + 1e-4)
