"""Assertions for THEORY.md N3.1-N3.3 on a small general-prosumer market."""

import numpy as np
import pytest

from ..n0_prosumer_model.response import Tariff, best_response
from ..n0_prosumer_model.social import solve_social
from .rounds import make_instance, run

pytest.importorskip("clarabel")


@pytest.fixture(scope="module")
def inst():
    return make_instance(n=6, seed=1, scenarios=4)


@pytest.mark.parametrize("rule", ["plain", "fista", "budget", "backtrack", "restart"])
def test_households_protected_and_profit_identity(inst, rule):
    tr = run(inst, rule, c=3.0, rounds=10)
    assert min(tr.min_gain) >= -1e-6                      # N3.1(a)
    assert max(abs(e) for e in tr.identity_error) < 1e-6   # N3.1(b), exact identity
    if rule == "budget":                                   # N3.3(a), B = 0
        assert min(tr.profit) >= -1e-6
    if rule == "backtrack":                                # N3.3(b): per-round monotone
        assert np.all(np.diff([0.0] + tr.profit) >= -1e-6)


def test_extrapolated_round_is_implemented_by_posted_price(inst):
    """N3.1(c): with an arbitrary reference y, posting lambda reproduces prox_{W/c}(y)."""
    rng = np.random.default_rng(0)
    y = inst.q0 + 0.3 * rng.standard_normal(inst.q0.shape)
    c = 2.0
    sol = solve_social(inst.prosumers, inst.outside, curvature=c, reference=y)
    for i, p in enumerate(inst.prosumers):
        r = best_response(p, Tariff(buy=sol.price, curvature=c, reference=y[i]))
        assert np.allclose(r.q, sol.q[i], atol=1e-4)


def test_fista_rate_bound(inst):
    """N3.2(b): W(q^k) - W* <= 2 c dist(q0, q*)^2 / (k+1)^2 (dist to one optimum >= dist)."""
    c = 3.0
    tr = run(inst, "fista", c=c, rounds=10)
    d2 = float(((inst.q0 - inst.q_star) ** 2).sum())
    for k, g in enumerate(tr.gap, start=1):
        assert g <= 2 * c * d2 / (k + 1) ** 2 + 1e-6
