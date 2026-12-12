"""Tests of certified Pareto rounds (THEORY.md, Theorem CPR.1). Run: python -m pytest research -q"""

import numpy as np
import pytest

from research.e2_pareto_tariffs.rounds import Context
from research.e3_rp_certificate.identified_set import IdentifiedSet
from research.e4_certified_rounds.cpr import Certifier, GridCost, run


@pytest.fixture(scope="module")
def ctx():
    return Context(seed=0, day=0, n_prosumers=8, n_scenarios=4)


def _check_theorem(out, certified):
    recs = out["records"][1:]
    for r in recs:
        assert r["ir_max_increase"] <= 1e-7                       # (a)
        assert r["profit_identity_error"] <= 1e-6                 # (b)
        assert r["conv_lhs"] <= r["conv_rhs"] + 1e-6              # (c)
        if r["rate_bound"] is not None:
            assert r["best_gap"] <= r["rate_bound"] + 1e-6
        if not r["held"]:
            assert r["ir_strong_slack"] <= 1e-6                   # (a), strict form
            assert r["bregman"] >= -1e-9
            assert r["bregman"] <= r["loss_bound"] + 1e-6         # Corollary CPR.3
            assert r["box_containment"] == 1.0
            assert r["aggregate_inside"]
            assert r["eue"] <= r["eue_bound"] + 1e-6
            if certified:
                assert r["eue"] <= r["limit"] + 1e-9              # (r)


@pytest.mark.parametrize("status", ["flat", "tou"])
def test_certified_rounds_keep_every_guarantee(ctx, status):
    out = run(ctx, "cpr-ball", rounds=3, status=status, margin=1.0, verbose=False)
    _check_theorem(out, certified=True)
    assert not any(r["held"] for r in out["records"][1:])        # (s): limit above EUE(Q^0)


def test_uncertified_rounds_keep_the_accounting(ctx):
    """(a), (b) and (c) hold for any curvature; only (r) needs the certificate."""
    out = run(ctx, "fixed:0.3", rounds=3, status="tou", margin=1.0, verbose=False)
    _check_theorem(out, certified=False)


def test_closed_form_curvature_passes_the_ball_certificate(ctx):
    """Theorem CPR.1(s): c_bar is certified by the monotonicity balls alone."""
    out = run(ctx, "cpr-ball", rounds=1, status="flat", margin=0.5, verbose=False,
              grid=())                                            # only c_bar is tried
    rec = out["records"][1]
    assert not rec["held"] and "c_bar" in rec["method"]
    assert rec["eue_bound"] <= out["limit"] + 1e-9


def test_single_log_contains_the_logged_schedule():
    """Proposition CPR.4: with one logged pair, the logged schedule stays in every set."""
    rng = np.random.default_rng(5)
    t = 12
    for _ in range(5):
        b0 = rng.uniform(-1.0, 1.0, t)
        pi0 = rng.normal(0.3, 0.2, t)
        ident = IdentifiedSet(b0[None], pi0[None], lower=-1.5, upper=1.5, energy=None)
        a_new, c_new = rng.normal(0.0, 1.0, t), rng.choice([0.1, 1.0, 10.0])
        lo, hi = ident.bounds(a_new, c_new)
        assert ident.contains(b0, a_new, c_new)
        assert np.all(lo <= b0 + 1e-6) and np.all(b0 <= hi + 1e-6)


def test_left_and_right_prices_bracket_the_merit_order_price(ctx):
    gc = GridCost(ctx)
    demand = ctx.base + ctx.net.sum(axis=0)
    for shift in (-30.0, 0.0, 15.0, 60.0):
        cost, right, left = gc.evaluate(demand + shift)
        assert np.all(left <= right + 1e-12)
        # the slopes are the one-sided difference quotients of the expected cost
        up, _, _ = gc.evaluate(demand + shift + 1e-4)
        down, _, _ = gc.evaluate(demand + shift - 1e-4)
        assert np.allclose((up - cost) / 1e-4, right, atol=1e-6)
        assert np.allclose((cost - down) / 1e-4, left, atol=1e-6)
    assert isinstance(Certifier(ctx, gc).has_battery, np.ndarray)
