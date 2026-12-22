"""Theorem 6 (billed-day certified Pareto rounds) on identical and drifting days.

Run: python -m pytest research/r2_rp_shield -q
"""

import numpy as np
import pytest

from research.r2_rp_shield.billed_rounds import Days, run

IR_TOL = 1e-6        # cu: solver precision on posted days
FALLBACK_TOL = 1e-3  # cu: the status-quo LP breaks ties by a 1e-4 cu/kWh preference
MONEY_TOL = 1e-6


def _check(rounds, certified_only=True):
    for r in rounds.records[1:]:
        tol = FALLBACK_TOL if r["fallback"] else IR_TOL
        # (a) no prosumer worse off than yesterday (moving reference), strict form
        assert r["ir_strong_slack"] <= tol, r
        # (a) hence no prosumer worse off than the same day's status quo
        assert r["ir_vs_status_quo"] <= FALLBACK_TOL, r
        if r["posted"]:
            # (b) exact profit identity on posted days
            assert r["identity_error"] <= MONEY_TOL * max(1.0, abs(r["profit"])), r
            assert r["bregman"] >= -1e-9
            # Theorem 4: the true responses lie in the certified ranges
            assert r["containment"] == 1.0, r
            if certified_only:
                assert r["certified"]
        else:
            # (B6): a fallback day reproduces the status-quo schedule
            assert r["fallback_schedule_error"] <= 1e-6, r
        if certified_only or r["fallback"]:
            # (c) reliability up to the forecast error
            assert r["eue"] <= r["guarantee"] + 1e-6, r
        if "conv_lhs" in r:
            # (d) convergence inequality on calm stretches
            assert r["conv_lhs"] <= r["conv_rhs"] + 1e-6, r


@pytest.mark.parametrize("drift", [False, True])
@pytest.mark.parametrize("status", ["flat", "tou"])
def test_cpr_keeps_theorem_6(drift, status):
    days = Days(seed=0, n_prosumers=8, n_days=6, drift=drift, planner=True)
    _check(run(days, "cpr", status=status))


def test_forecast_error_enters_the_bound():
    days = Days(seed=1, n_prosumers=8, n_days=6, drift=True, forecast_noise=0.05)
    rounds = run(days, "cpr")
    _check(rounds)
    assert any(r["forecast_error_plus"] > 0 for r in rounds.records[1:])


def test_unreliable_status_quo_falls_back_every_day():
    """With one log no curvature beats the status quo (Section 5.4), so a limit below the
    status quo's EUE gives fallbacks, which keep (a) and (c) and reproduce the status quo."""
    days = Days(seed=0, n_prosumers=8, n_days=4, drift=True)
    rounds = run(days, "cpr", limit=0.0)
    if rounds.records[0]["eue"] <= 0:
        pytest.skip("this market's status quo sheds no load")
    assert all(r["fallback"] for r in rounds.records[1:])
    _check(rounds)


def test_uncertified_curvature_keeps_ir_and_accounting():
    """(a) and (b) hold for any curvature; only (c) needs the certificate."""
    days = Days(seed=0, n_prosumers=8, n_days=5, drift=True, planner=True)
    _check(run(days, "fixed:0.03"), certified_only=False)


def test_drifting_days_change_the_inputs():
    days = Days(seed=0, n_prosumers=4, n_days=3, drift=True)
    assert not np.allclose(days.net[1], days.net[2])
    assert not np.allclose(days.base[1], days.base[2])
