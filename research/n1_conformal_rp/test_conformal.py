"""Assertions for THEORY.md N1.1-N1.2 on a synthetic quadratic household (fast, exact)."""

import numpy as np
import pytest

from ..e3_rp_certificate.identified_set import afriat_slack
from .conformal import RPSet, calibration_scores, conformal_quantile, score_new

T = 4


def household(seed=0):
    rng = np.random.default_rng(seed)
    m = rng.standard_normal((T, T))
    return m @ m.T / T + 0.2 * np.eye(T), rng.standard_normal(T)   # h(b) = b'Hb/2 + g'b


def respond(hg, a, c, noise, rng):
    """Optimum of h(b) + a'b + c/2||b||^2 plus a random perturbation; returns (b, eps)."""
    h, g = hg
    k = h + c * np.eye(T)
    b_star = -np.linalg.solve(k, g + a)
    d = noise * rng.standard_normal(T)
    return b_star + d, 0.5 * d @ k @ d


def days(hg, count, noise, rng, c_range=(0.05, 0.3)):
    a = rng.standard_normal((count, T))
    c = rng.uniform(*c_range, count)
    b = np.array([respond(hg, a[j], c[j], noise, rng)[0] for j in range(count)])
    return a, c, b, a + c[:, None] * b


def test_split_conformal_coverage():
    """N1.1(a): average coverage over many splits >= 1 - alpha (binomial tolerance)."""
    hg, alpha, hits = household(1), 0.2, []
    rng = np.random.default_rng(0)
    for _ in range(150):
        a, c, b, pi = days(hg, 10 + 9 + 1, noise=0.15, rng=rng)
        cal = calibration_scores(b[:10], pi[:10], b[10:19], pi[10:19])
        r = conformal_quantile(cal, alpha)
        hits.append(score_new(b[:10], pi[:10], b[19], a[19], c[19]) <= r + 1e-6)
    assert np.mean(hits) >= 1 - alpha - 3 * np.sqrt(alpha * (1 - alpha) / len(hits))


def test_exact_model_threshold_zero_and_shift_valid():
    """Exact optimizers: r-hat = 0 and the set contains the truth even for shifted tariffs."""
    hg = household(2)
    rng = np.random.default_rng(1)
    a, c, b, pi = days(hg, 20, noise=0.0, rng=rng)
    cal = calibration_scores(b[:10], pi[:10], b[10:], pi[10:])
    assert conformal_quantile(cal, 0.1) <= 1e-6
    rp = RPSet(b[:10], pi[:10], 0.0)
    for _ in range(10):                       # curvature far outside the logged range
        a_new, c_new = 3 * rng.standard_normal(T), rng.uniform(2.0, 5.0)
        b_new, _ = respond(hg, a_new, c_new, 0.0, rng)
        assert rp.contains(b_new, a_new, c_new)


def test_set_is_convex():
    """N1.1(b): the midpoint of two members is a member."""
    hg = household(3)
    rng = np.random.default_rng(2)
    a, c, b, pi = days(hg, 12, noise=0.1, rng=rng)
    thr = afriat_slack(b, pi) + 0.05
    rp = RPSet(b, pi, thr)
    a_new, c_new = rng.standard_normal(T), 0.2
    lo, hi = rp.ranges(a_new, c_new, intervals=range(T))
    members = []
    for _ in range(200):
        x = lo + (hi - lo) * rng.random(T)
        if rp.contains(x, a_new, c_new):
            members.append(x)
    assert len(members) >= 4
    for i in range(len(members) - 1):
        assert rp.contains(0.5 * (members[i] + members[i + 1]), a_new, c_new)


@pytest.mark.parametrize("c", [0.0, 0.3, 2.0])
def test_lemma_slack_bound(c):
    """Lemma N1.2: h(y) >= h(b_k) - pi_k'(y - b_k) - eps - sqrt(2 eps c) ||y - b_k||."""
    hg = household(4)
    h, g = hg
    rng = np.random.default_rng(3)
    hfun = lambda x: 0.5 * x @ h @ x + g @ x
    for _ in range(50):
        a = rng.standard_normal(T)
        b_k, eps = respond(hg, a, c, 0.2, rng)
        pi_k = a + c * b_k
        y = 3 * rng.standard_normal(T)
        rhs = hfun(b_k) - pi_k @ (y - b_k) - eps - np.sqrt(2 * eps * c) * np.linalg.norm(y - b_k)
        assert hfun(y) >= rhs - 1e-9
