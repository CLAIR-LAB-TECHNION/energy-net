"""Assertions for THEORY.md N7.1-N7.4 (exact: finite option sets, enumerated best responses)."""

import numpy as np
import pytest

from .onoff import (TIE, best_response, diameters, dual, herd_instance, make_instance, model_free_weights,
                    pair_instance, perturbation_route, positions, price, regrets, rounding_variance,
                    run_rounds, sf_round, social_cost, solve_hull)


def test_herd_lower_bounds_and_sf():
    """N7.3(a)-(b) on identical indifferent households; N7.2 gives the optimum."""
    n, a = 10, 1.0
    inst = herd_instance(n, a)
    hull = solve_hull(inst)
    assert hull.lower == pytest.approx(a * n * n / 4)
    assert social_cost(inst, best_response(inst, hull.lam, tol=TIE)) - hull.lower == pytest.approx(a * n * n / 4)
    rng = np.random.default_rng(0)
    sf = [social_cost(inst, ch) for ch in sf_round(inst, hull.weights, rng, 20)]
    assert max(sf) - hull.lower < 1e-8                       # N even: no fractional household
    herd = np.zeros(n, int)                                  # everyone in slot 1
    bill0 = np.zeros(n)
    stuck = run_rounds(inst, herd, bill0, n * a, "sync")     # profit-safe sync: frozen
    assert stuck.rounds == 1 and social_cost(inst, stuck.choice) - hull.lower == pytest.approx(a * n * n / 4)
    c = 0.5 * n * a                                          # below the safe curvature: oscillation
    osc = run_rounds(inst, herd, bill0, c, "sync", max_rounds=6)
    assert not osc.converged
    assert osc.min_step_profit == pytest.approx(n * (c - a * n))
    asyn = run_rounds(inst, herd, bill0, a, "async")         # async resolves the symmetric herd
    assert social_cost(inst, asyn.choice) - hull.lower <= a / 4 + 1e-9


def test_pairs_trap_async_and_bound():
    """N7.3(c): profit-safe async rounds stay at gap N b; N7.1(e) bound c/2 sum D^2 = N a."""
    n, a, b = 20, 1.0, 0.9
    inst, start = pair_instance(n, a, b)
    hull = solve_hull(inst)
    tr = run_rounds(inst, start, np.zeros(n), a, "async")
    gap = social_cost(inst, tr.choice) - hull.lower
    assert tr.rounds == 1 and gap == pytest.approx(n * b * a)
    lam = price(inst, positions(inst, tr.choice).sum(0))
    assert regrets(inst, tr.choice, lam).sum() <= 0.5 * a * (diameters(inst) ** 2).sum() + 1e-9
    assert np.array_equal(best_response(inst, hull.lam, tol=TIE), np.where(np.arange(n) < n // 2, 0, 1))


@pytest.fixture(scope="module")
def random_case():
    inst = make_instance(60, seed=3, types=4)
    return inst, solve_hull(inst)


def test_shapley_folkman_rounding(random_case):
    """N7.2(a)-(b): at most T fractional households; E[W(q)] - d(lambda_hat) = a/2 sum V (+ hull gap)."""
    inst, hull = random_case
    assert hull.fractional.size <= inst.t
    assert hull.value - hull.lower < 1e-6
    rng = np.random.default_rng(1)
    vals = np.array([social_cost(inst, ch) for ch in sf_round(inst, hull.weights, rng, 3000)]) - hull.lower
    predicted = 0.5 * inst.a * rounding_variance(inst, hull) + (hull.value - hull.lower)
    assert abs(vals.mean() - predicted) <= 4 * vals.std(ddof=1) / np.sqrt(vals.size) + 1e-9
    assert predicted <= 0.25 * inst.a * inst.t * diameters(inst, hull.tied).max() ** 2 + 1e-9


def test_personal_reference_implements_and_is_ir(random_case):
    """N7.2(c): unique best response q_i°, household gain >= c/2 ||q0 - q°||^2, profit identity."""
    inst, hull = random_case
    rng = np.random.default_rng(2)
    choice = sf_round(inst, hull.weights, rng, 1)[0]
    q_sf = positions(inst, choice)
    c = inst.a
    assert np.array_equal(best_response(inst, hull.lam, c=c, ref=q_sf, tol=0.0), choice)
    sq = best_response(inst, inst.tou)
    q0 = positions(inst, sq)
    bill0 = q0 @ inst.tou
    k = bill0 - q0 @ hull.lam - 0.5 * c * ((q0 - q_sf) ** 2).sum(1)
    bill = q_sf @ hull.lam + k
    idx = np.arange(inst.n)
    gain = (inst.cost[idx, sq] + bill0) - (inst.cost[idx, choice] + bill)
    assert np.all(gain >= 0.5 * c * ((q0 - q_sf) ** 2).sum(1) - 1e-9)
    g = lambda x: 0.5 * inst.a * ((inst.base + x) ** 2).sum()
    breg = lambda x: g(x) - g(hull.agg) - hull.lam @ (x - hull.agg)
    d_profit = (bill - bill0).sum() - (g(q_sf.sum(0)) - g(q0.sum(0)))
    assert d_profit == pytest.approx(breg(q0.sum(0)) - breg(q_sf.sum(0))
                                     - 0.5 * c * ((q0 - q_sf) ** 2).sum(), abs=1e-9)


@pytest.mark.parametrize("mode,scale", [("sync", "n"), ("async", "1")])
def test_rounds_guarantees(random_case, mode, scale):
    """N7.1(a)-(e) without convexity: IR, profit identity and monotonicity, monotone W,
    finite termination, regret identity and the fixed-point bound."""
    inst, hull = random_case
    c = inst.a * (inst.n if scale == "n" else 1)
    sq = best_response(inst, inst.tou)
    tr = run_rounds(inst, sq, positions(inst, sq) @ inst.tou, c, mode)
    assert tr.converged
    assert tr.min_gain >= -1e-12 or not np.isfinite(tr.min_gain)
    assert tr.min_step_profit >= -1e-10 or not np.isfinite(tr.min_step_profit)
    assert tr.w_increase <= 1e-10 and tr.identity_error < 1e-9
    lam = price(inst, positions(inst, tr.choice).sum(0))
    reg = regrets(inst, tr.choice, lam)
    w = social_cost(inst, tr.choice)
    assert w - dual(inst, lam) == pytest.approx(reg.sum(), abs=1e-9)
    assert dual(inst, lam) <= hull.value + 1e-9
    assert reg.sum() <= 0.5 * c * (diameters(inst) ** 2).sum() + 1e-9


def test_perturbation_route():
    """N7.3(d): random personal tilts + the tilted hull price give at most T tied households and a gap
    within the bound on the herd, where tilts at the untilted price behave like coin flips."""
    n = 200
    inst = herd_instance(n)
    hull = solve_hull(inst)
    rng = np.random.default_rng(5)
    runs = [perturbation_route(inst, hull, rng) for _ in range(10)]
    for r in runs:
        assert r["tied"] <= inst.t
        assert r["tilted_gap"] <= r["bound_tilted"] + 1e-7 and r["gap"] <= r["bound"] + 1e-7
        assert abs(r["tilt_realized"]) <= r["tilt_worst"] + 1e-9
    # Gap O(T^2 L D^2) = at most 4 here, versus coin flips with mean N/4 = 50.
    assert max(r["gap"] for r in runs) <= 4 + 1e-6
    assert np.mean([r["control_gap"] for r in runs]) > 10


def test_perturbation_route_random(random_case):
    inst, hull = random_case
    r = perturbation_route(inst, hull, np.random.default_rng(6))
    assert r["tied"] <= inst.t
    assert r["tilted_gap"] <= r["bound_tilted"] + 1e-7 and r["gap"] <= r["bound"] + 1e-7


def test_model_free_construction(random_case):
    """N7.4: weights from best responses at lambda_hat + eps v only; same accuracy."""
    inst, hull = random_case
    w, resid, _ = model_free_weights(inst, hull.lam, np.random.default_rng(4))
    assert resid < 1e-4 and ((w > 0).sum(1) > 1).sum() <= inst.t
    assert np.allclose(w.sum(1), 1)
    tilt = inst.cost + inst.opts @ hull.lam
    used = w > 0
    assert np.all(tilt[used] <= np.broadcast_to(tilt.min(1, keepdims=True), tilt.shape)[used] + 1e-6)
