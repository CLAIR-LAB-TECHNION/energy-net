"""R1 (THEORY.md): Lemma 1, Proposition 1 and the two-battery contrast.

Run: python -m pytest research/r1_learnable_leader -q
"""

import numpy as np
import pytest

from research.r1_learnable_leader.gap import (
    best_response,
    first_best_tie,
    prt_extreme,
    prt_gap,
    prt_objective,
    random_instance,
    tie_instance,
    uniform_pessimistic_tie,
)

CURVATURES = (0.1, 1.0, 10.0)
EPS = (1e-6, 1e-4, 1e-2, 1e-1)


def _setup(seed):
    inst = random_instance(seed, n=5, t=6)
    rng = np.random.default_rng(seed)
    lam = inst.cost.grad(inst.S + inst.energy.sum() / inst.t)
    refs = np.clip(rng.normal(0, 0.5, (inst.n, inst.t)), inst.lo, inst.hi)
    return inst, lam, refs, rng


def test_best_response_is_optimal():
    inst, lam, refs, rng = _setup(0)
    for c in CURVATURES:
        for i in range(inst.n):
            b = best_response(lam, c, refs[i], inst.lo[i], inst.hi[i], inst.energy[i])
            assert abs(b.sum() - inst.energy[i]) < 1e-9
            assert np.all(b >= inst.lo[i] - 1e-12) and np.all(b <= inst.hi[i] + 1e-12)
            f = prt_objective(lam, c, refs[i], b)
            # every feasible point of the eps-set's extreme points is no better
            for d in rng.standard_normal((5, inst.t)):
                other = prt_extreme(lam, c, refs[i], inst.lo[i], inst.hi[i], inst.energy[i], 0.5, d)
                assert prt_objective(lam, c, refs[i], other) >= f - 1e-9


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_eps_optimal_responses_stay_in_the_ball_and_the_bound_holds(seed):
    """Lemma 1: ||b - b_hat|| <= sqrt(2 eps / c); Proposition 1: loss <= L N sqrt(2 eps / c)."""
    inst, lam, refs, rng = _setup(seed)
    for c in CURVATURES:
        for eps in EPS:
            out = prt_gap(inst, lam, c, refs, eps, rng)
            # computed points meet the eps-constraint exactly (gap.prt_extreme repairs the
            # solver's 1e-8 cu); the daily energy holds to the solver's 1e-10 kWh
            assert out["dist"] <= out["radius"] * (1 + 1e-6) + 1e-9, (c, eps, out)
            assert 0.0 <= out["loss"] + 1e-9
            assert out["loss"] <= out["bound"] + 1e-9, (c, eps, out)


def test_gap_vanishes_with_suboptimality():
    inst, lam, refs, rng = _setup(3)
    losses = [prt_gap(inst, lam, 1.0, refs, eps, rng)["loss"] for eps in (1e-1, 1e-3, 1e-5, 1e-7)]
    assert all(a >= b - 1e-9 for a, b in zip(losses, losses[1:]))
    assert losses[-1] < 1e-2 * max(losses[0], 1e-9)


@pytest.mark.parametrize("eps", [0.0, 1e-3, 1e-1])
def test_uniform_prices_stay_below_the_first_best(eps):
    """Two identical batteries: every linear price leaves the pessimistic value 2 cu below
    the first best, even against exact best responders (Proposition 1(b) of the proposal)."""
    tie = tie_instance()
    assert uniform_pessimistic_tie(tie, eps) <= first_best_tie(tie) - 2.0 + 1e-9


@pytest.mark.parametrize("eps", [1e-4, 1e-2, 0.1])
def test_personal_reference_loss_is_exactly_8_eps_over_c_on_the_example(eps):
    tie = tie_instance()
    rng = np.random.default_rng(0)
    lam = tie.cost.grad(tie.S + 1.0)
    out = prt_gap(tie, lam, 1.0, np.full((2, 2), 0.5), eps, rng)
    assert out["value_exact"] == pytest.approx(first_best_tie(tie))
    assert out["loss"] == pytest.approx(8.0 * eps, rel=1e-4)
    assert out["loss"] <= out["bound"]
