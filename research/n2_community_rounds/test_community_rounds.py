"""Assertions for THEORY.md N2.1-N2.2 on small communities of general prosumers."""

import numpy as np
import pytest

from ..n0_prosumer_model.response import Tariff, best_response
from ..n0_prosumer_model.social import Dispatch, NetBilling, solve_social
from .communities import make_prosumers, partec_rounds, three_level_rounds, tou

pytest.importorskip("clarabel")


@pytest.fixture(scope="module")
def community():
    _, pros, _ = make_prosumers(5, seed=3)
    t = pros[0].t_steps
    outside = NetBilling(buy=tou(t), sell=0.5 * tou(t))
    return pros, outside, solve_social(pros, outside)


def test_partec_rounds_guarantees(community):
    pros, outside, central = community
    tr = partec_rounds(pros, outside, c_a=0.05, rounds=12, w_central=central.social_cost)
    assert tr.a0 >= -1e-9                                     # N2.1(b): netting value
    assert min(tr.min_gain) >= -1e-6                          # N2.1(a)
    assert np.all(np.diff([tr.a0] + tr.profit) >= -1e-6)      # N2.1(b): no deficit, growing
    assert max(abs(e) for e in tr.identity_error) < 1e-6      # exact identity
    assert all(g >= -1e-6 for g in tr.gap)                    # never below the central plan
    assert tr.gap[-1] < 0.05 * tr.gap[0]                      # converging
    # welfare split: W0 - W^k = members' gains + (A^k - A^0)
    w_k = central.social_cost + tr.gap[-1]
    assert abs((tr.w0 - w_k) - (tr.member_gain[-1] + tr.profit[-1] - tr.a0)) < 1e-5


def test_community_round_is_implemented_by_posted_price(community):
    pros, outside, _ = community
    ref = np.stack([p.scheduled for p in pros])
    sol = solve_social(pros, outside, curvature=0.05, reference=ref)
    assert np.all(sol.price <= outside.buy + 1e-6) and np.all(sol.price >= outside.sell - 1e-6)
    for i, p in enumerate(pros):
        r = best_response(p, Tariff(buy=sol.price, curvature=0.05, reference=ref[i]))
        assert np.allclose(r.q, sol.q[i], atol=1e-4)


def test_three_level_identities_and_threshold():
    market, pros, base = make_prosumers(7, seed=4)
    outside = Dispatch(market.scenarios(0, 4, seed=4), market.fleet.costs, market.fleet.voll, base)
    groups = [[0, 1, 2], [3, 4]]
    w_star = solve_social(pros, outside).social_cost
    c_i = 0.03
    tr = three_level_rounds(pros, outside, groups, c_a=3 * c_i, c_i=c_i, c_alone=0.1,
                            rounds=6, w_star=w_star)
    assert min(tr.min_gain) >= -1e-6                                   # N2.2(a)
    assert max(tr.agg_identity_error) < 1e-6                           # N2.2(b) identity
    assert max(abs(e) for e in tr.iso_identity_error) < 1e-6           # N2.2(c) identity
    steps = np.diff(np.vstack([np.zeros(2), np.array(tr.agg_profit)]), axis=0)
    assert steps.min() >= -1e-6                                        # c_A >= |C| c_I
    assert np.all(np.diff([0.0] + tr.iso_profit) >= -1e-6)            # ISO never loses
