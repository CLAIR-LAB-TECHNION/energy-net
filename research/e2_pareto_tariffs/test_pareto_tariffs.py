"""Tests of Theorem C2.1 on a small market (run: python -m pytest research -q)."""

import numpy as np
import pytest

from research.e2_pareto_tariffs.prox_social import expected_dispatch
from research.e2_pareto_tariffs.rounds import Context, adaptive, constant, run_sequence


@pytest.fixture(scope="module")
def ctx():
    return Context(seed=0, day=0, n_prosumers=8, n_scenarios=4)


@pytest.mark.parametrize("status", ["tou", "flat"])
def test_exact_rounds_satisfy_theorem(ctx, status):
    out = run_sequence(ctx, constant(0.3), rounds=4, status=status)
    rec = out["records"]
    for r in rec[1:]:
        assert r["ir_max_increase"] <= 1e-7                     # (a) nobody worse off
        assert r["profit_slack"] >= -1e-6                       # (b) with a subgradient
        assert r["profit_slack_dual"] >= -1e-6                  # (b) with lambda = equilibrium
        assert r["reproduction_error"] <= 1e-3                  # (c) responses = prox step
        assert r["welfare_identity_error"] <= 1e-6              # Corollary C2.2
        assert r["gap"] <= r["gueler_bound"] + 1e-6             # Gueler's rate
        assert r["gap"] >= -1e-6                                # never below the planner
    w = np.array([r["W"] for r in rec])
    assert np.all(np.diff(w[1:]) <= 1e-6)                       # monotone welfare


def test_price_errors_keep_individual_rationality(ctx):
    """(a) needs only best responses: it survives any price error."""
    out = run_sequence(ctx, constant(0.1), rounds=3, price_noise=0.05, noise_seed=1)
    assert max(r["ir_max_increase"] for r in out["records"][1:]) <= 1e-7
    assert min(r["profit_slack"] for r in out["records"][1:]) >= -1e-6


def test_adaptive_curvature_stays_in_band_and_keeps_guarantees(ctx):
    """Proposition #9.1: a clipped curvature schedule keeps (a) and (b)."""
    out = run_sequence(ctx, adaptive(c0=0.1, c_min=0.03, c_max=3.0), rounds=4,
                       price_noise=0.02, noise_seed=2)
    for r in out["records"][1:]:
        assert 0.03 - 1e-12 <= r["curvature"] <= 3.0 + 1e-12
        assert r["ir_max_increase"] <= 1e-7
        assert r["profit_slack"] >= -1e-6


def test_piecewise_cost_is_the_expected_dispatch_cost(ctx):
    """G as a sum of one-dimensional piecewise-linear functions: values, slopes, prox, G*."""
    pw = ctx.pw
    rng = np.random.default_rng(3)
    top = max(bp[-1] for bp in pw.bp)
    for _ in range(20):
        demand = rng.uniform(-10.0, top + 10.0, size=len(pw.bp))
        cost, price = expected_dispatch(demand, ctx.capacity, ctx.costs, ctx.voll)
        assert abs(pw.value(demand).sum() - cost) <= 1e-8 * max(1.0, abs(cost))
        left, right = pw.slopes_at(demand)
        assert np.allclose(right, price, atol=1e-9)           # merit-order price = right slope
        assert np.all(left <= right + 1e-12)
        # prox is exact: (v - x) / sigma is a subgradient at x
        sigma = rng.uniform(0.1, 50.0)
        x = pw.prox(demand, sigma)
        lo, hi = pw.slopes_at(x)
        g = (demand - x) / sigma
        assert np.all(g >= lo - 1e-7) and np.all(g <= hi + 1e-7)
        # Fenchel-Young: zero gap at a subgradient, non-negative gap elsewhere
        theta = rng.uniform(size=len(pw.bp))
        assert np.all(pw.fy_gap(left + theta * (right - left), demand) <= 1e-8)
        assert np.all(pw.fy_gap(rng.uniform(0.0, ctx.voll, size=len(pw.bp)), demand) >= 0.0)
    assert np.all(np.isinf(pw.conjugate(np.full(len(pw.bp), -1.0))))


def test_bid_prices_give_certified_rounds(ctx):
    """Proposition C2.4: eps-equilibrium prices from bids keep (a) and the eps forms."""
    out = run_sequence(ctx, constant(1.0), rounds=2, status="tou", price_source="bids",
                       bid_tol=1e-6, bid_queries=400)
    for r in out["records"][1:]:
        assert r["bid_queries"] <= 400
        assert r["ir_max_increase"] <= 1e-7                       # (a)
        assert r["profit_slack_eps"] >= -1e-6                     # (b) loses at most eps
        assert r["welfare_slack_eps"] <= 1e-6                     # W falls by c||dq||^2 - eps
        assert r["prox_distance_excess"] <= 1e-3                  # within sqrt(eps/c) of prox
