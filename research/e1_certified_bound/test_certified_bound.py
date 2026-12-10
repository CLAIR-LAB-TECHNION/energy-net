"""Tests of the E1 certified bound (run: python -m pytest research -q)."""

import numpy as np

from research.e1_certified_bound import bound as b

P = b.Params()


def test_weak_duality_holds_path_by_path():
    """Theorem C1.1 / Proposition C1.4: the clairvoyant Lagrangian value dominates every
    non-anticipative policy on every path, so J <= mu * EUE + mean clairvoyant value."""
    scen = b.sample(P, 25, seed=5)
    mu = 1.0
    oracle, _ = b.inner_values(P, scen, mu)
    for policy, knob in (("rule", 10.0), ("mpc", 2.0), ("dp", 1.0), ("plan", 10.0)):
        reward, shed, path = b.run_policy(P, scen, policy, knob)
        assert np.all(path >= -1e-9) and np.all(path <= P.energy + 1e-9)
        gap = oracle - (reward - mu * shed)
        assert gap.min() >= -1e-6, (policy, gap.min())
        assert reward.mean() <= mu * shed.mean() + oracle.mean() + 1e-9


def test_fitted_penalty_matches_in_sample_value_and_stays_dual_feasible():
    """Proposition C1.6: the coupled LP's value equals the clairvoyant value under the
    recovered penalty; with the penalty, the path-wise gap of a policy is still >= 0."""
    lags = (1, 2, 4)
    train = b.sample(P, 30, seed=6)
    theta, in_sample = b.fit_penalty(P, train, 2.0, block=12, lags=lags)
    again, _ = b.inner_values(P, train, 2.0, theta, lags)
    assert abs(again.mean() - in_sample) < 1e-5
    test = b.sample(P, 30, seed=7)
    pen, kappa = b.inner_values(P, test, 2.0, theta, lags)
    reward, shed, path = b.run_policy(P, test, "rule", 10.0)
    gap = pen - (reward - 2.0 * shed - (kappa * path).sum(axis=1))
    assert gap.min() >= -1e-6


def test_lagged_surprise_penalty_has_mean_zero_under_a_policy():
    """Lemma C1.5: E[sum_t kappa_t s_t] = 0 for a non-anticipative policy (Monte Carlo)."""
    lags = (1, 3, 6)
    scen = b.sample(P, 4000, seed=8)
    rng = np.random.default_rng(0)
    theta = rng.normal(size=(P.horizon, 3 * len(lags)))
    _, _, path = b.run_policy(P, scen, "rule", 10.0)
    z = (b.kappa_of(theta, b.features(P, scen, lags)) * path).sum(axis=1)
    assert abs(z.mean()) <= 4.0 * z.std(ddof=1) / np.sqrt(len(z))


def test_frontier_bound_is_concave_in_the_limit():
    """Proposition C1.3: d -> min_mu (mu d + value(mu)) is concave and non-decreasing."""
    scen = b.sample(P, 20, seed=9)
    values = {mu: b.inner_values(P, scen, mu)[0].mean() for mu in (0.3, 1.0, 3.0)}
    d = np.linspace(0.0, 30.0, 13)
    u = np.array([min(mu * x + v for mu, v in values.items()) for x in d])
    assert np.all(np.diff(u) >= -1e-9)
    assert np.all(np.diff(u, 2) <= 1e-9)
