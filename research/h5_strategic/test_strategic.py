"""Accounting, limits and the proved statements of THEORY.md."""

import numpy as np
import pytest

from energy_net.market.exact_outages import ExactOutages
from research.h5_strategic.core import (P0, T, Design, Response, World, baseline, play, prices,
                                        respond, score, start)
from research.n0_prosumer_model.batteries import add_batteries
from research.n0_prosumer_model.qp import QP


@pytest.fixture(scope="module")
def world():
    return World(seed=2, n=6, days=24)


def feasible(world, i, b, plan="day"):
    """Does battery i produce schedule b (recomputed from its charge and discharge)?"""
    bat = world.bat
    x = b.ravel()
    level = world.s0[i] + np.cumsum(np.maximum(x, 0) * bat.eta_c[i] - np.maximum(-x, 0) / bat.eta_d[i])
    return level.min() > -1e-3 and level.max() < bat.cap[i] + 1e-3 and level[-1] > world.s0[i] - 1e-3


def test_known_baseline_protects_everyone(world):
    r = play(world, Design(known=True), ["day"] * world.n)
    assert r["extra"].max() <= 1e-5 and r["profit"] > 0 and r["error"] < 1e-9
    assert all(feasible(world, i, r["b"][i]) for i in range(world.n))


def test_accounts_add_up(world):
    """Welfare gain = ISO profit change + what prosumers save."""
    r = play(world, Design(every=6, w=0.7, group=3, power=0.6), ["whole"] * world.n, rounds=2)
    assert np.isclose(r["gain"], r["profit"] - r["extra"].mean(), atol=1e-8)
    assert all(feasible(world, i, r["b"][i]) for i in range(world.n))


def test_planning_ahead_only_matters_with_a_measured_baseline(world):
    """A frozen baseline cannot be moved. The planner may still carry energy over days."""
    frozen = [play(world, Design(), [k] * world.n) for k in ("day", "whole")]
    assert all(r["moved"] == 0 for r in frozen)
    assert np.allclose(frozen[0]["nhat"], frozen[1]["nhat"])
    own = [play(world, Design(every=6), [k] * world.n) for k in ("day", "rule", "whole")]
    assert own[0]["moved"] < 1e-3 < 0.5 < min(own[1]["moved"], own[2]["moved"])


def test_a_planner_never_does_worse_than_day_by_day_at_the_same_prices(world):
    d = Design(every=6)
    sched, own, v = start(world, d)
    zero = np.zeros((world.days, T))
    total = {}
    for plan in ("day", "rule", "whole"):
        rs = [respond(world, d, sched, i, v, zero, plan, None, v) for i in range(world.n)]
        total[plan] = score(world, d, sched, v, rs, np.stack([r.own for r in rs]))["extra"]
    assert (total["whole"] <= total["day"] + 1e-4).all()
    assert (total["whole"] <= total["rule"] + 1e-4).all()
    assert (total["whole"] < total["day"] - 0.05).any()


def random_policy(world, i, rng):
    """A feasible schedule with no purpose at all."""
    bat, s = world.bat, world.s0[i]
    b = np.zeros((world.days, T))
    for h in range(world.days * T):
        x = rng.uniform(-bat.rate_d[i], bat.rate_c[i]) * (rng.random() < 0.5)
        x = min(x, (bat.cap[i] - s) / bat.eta_c[i]) if x > 0 else max(x, -s * bat.eta_d[i])
        s += max(x, 0) * bat.eta_c[i] - max(-x, 0) / bat.eta_d[i]
        b[h // T, h % T] = x
    return b


@pytest.mark.parametrize("design", [Design(), Design(every=5), Design(every=5, w=0.3, group=3, power=0.5)])
def test_revenue_bound_holds_for_any_policy(world, design):
    """Theorem H5.1: no assumption on how prosumers choose."""
    rng = np.random.default_rng(0)
    sched, _, v = start(world, design)
    rs = []
    for i in range(world.n):
        b = random_policy(world, i, rng)
        own = sched.own(i, world.net[i] - world.frozen[i] + b, design) if design.every else 0 * b
        rs.append(Response(b, np.abs(b).sum(1) * world.bat.wear[i], own))
    own = np.stack([r.own for r in rs])
    r = score(world, design, sched, v, rs, own)
    e = baseline(world, design, sched, own) - world.net
    b, on = r["b"], r["on"][:, :, None]
    load = world.net.sum(0) + b.sum(0)
    g = np.stack([gr.price(x) for gr, x in zip(world.grids, load)])
    a, c = design.power, design.c
    floor = ((P0 + a * v * on - g) * b).sum() - (a * v * e * on).sum() \
        + (0.5 * a * c * (b - e) ** 2 * on).sum()
    assert r["profit"] * world.n * world.days >= floor - 1e-6


def test_keeping_the_old_behaviour_is_a_safe_option(world):
    """Theorem H5.1(b): the optimum costs at most the baseline error seen by an idle device."""
    d = Design(every=6, power=0.8)
    sched, own, v = start(world, d)
    e = baseline(world, d, sched, own) - world.net
    on = sched.measured == False                                              # noqa: E712
    idle = (d.power * ((-e * v).sum(2) + 0.5 * d.c * (e ** 2).sum(2)) * on).sum(1) / world.days
    zero = np.zeros((world.days, T))
    rs = [respond(world, d, sched, i, v, zero, "whole") for i in range(world.n)]
    r = score(world, d, sched, v, rs, np.stack([x.own for x in rs]))
    assert (r["extra"] <= idle + 1e-5).all()


def test_two_prosumers_with_the_same_readings_pay_the_same(world):
    """Theorem H5.2: a prosumer whose net load already looks like a moved one is paid for b
    without moving, whatever the rule."""
    d = Design(every=6)
    sched, own, v = start(world, d)
    zero = np.zeros((world.days, T))
    A = respond(world, d, sched, 0, v, zero, "day")
    r = score(world, d, sched, v, [A] + [Response(zero, zero[:, 0], own[i]) for i in range(1, world.n)],
              np.concatenate([A.own[None], own[1:]]))
    bill_A = r["extra"][0] * world.days - A.wear.sum() + P0 * world.net[0].sum()
    reading = world.net[0] + A.b
    mimic = World(seed=2, n=6, days=24)                    # same readings, device never moves
    mimic.net = world.net.copy()
    mimic.net[0] = reading
    still = Response(zero, zero[:, 0], sched.own(0, reading - world.frozen[0], d))
    s = score(mimic, d, sched, v, [still] + [Response(zero, zero[:, 0], own[i])
                                             for i in range(1, world.n)],
              np.concatenate([still.own[None], own[1:]]))
    bill_M = s["extra"][0] * world.days + P0 * mimic.net[0].sum()
    assert np.isclose(bill_A, bill_M)
    rent = A.wear.sum() + P0 * A.b.sum()
    assert rent > 0
    if r["extra"][0] <= 0:                                  # A is protected
        assert s["extra"][0] * world.days <= -rent + 1e-6


def test_prices_are_those_of_the_full_grid_model(world):
    """Dropping unreachable pieces of the grid cost changes nothing."""
    d, total = Design(power=0.7), world.frozen.sum(0)
    v = prices(world, d, total, days=range(4))
    bat = world.bat.pooled()
    for day in range(4):
        full = ExactOutages(world.fleet, 0, T, world.base_forecast[day] + total[day],
                            world.p_down[day], world.nominal[day])
        qp = QP()
        x, ch, dis, _ = add_batteries(qp, bat, 0.5 * bat.cap, T, 0.0, keep_level=True)
        qp.linear(np.concatenate([ch, dis], 1).ravel(), world.wear_guess / 0.7 - bat.wear[0])
        qp.linear(x.ravel(), (1 / 0.7 - 1) * P0)
        qp.square(x.ravel(), d.c / world.n)
        full.add(qp, [x[0]])
        assert np.abs(qp.solve().sensitivity["balance"] - P0 - v[day]).max() < 2e-3


def test_learning_environment_pays_the_same_bills(world):
    """The hourly rewards add up to the extra cost that core.score computes."""
    from research.h5_strategic.rl_prosumer import LearningProsumer, Market
    design = Design(every=5, window=2)
    m = Market(2, design, 12, 4)
    env, rng = LearningProsumer([m], who=(0, 1)), np.random.default_rng(1)
    obs, done, total = env.reset()[0], False, 0.0
    while not done:
        assert env.observation_space.contains(obs)
        a = rng.uniform(-1, 1, 1) if env.t < 200 else np.ones(1)      # ends full: nothing to buy
        obs, r, done, _, _ = env.step(a)
        total -= r
    zero = np.zeros((12, T))
    rs = [Response(zero, zero[:, 0], m.sched.own(i, m.world.net[i] - m.world.frozen[i], design))
          for i in range(4)]
    rs[1] = Response(env.b, env.wear, m.sched.own(1, env.reading + env.b, design))
    s = score(m.world, design, m.sched, m.v, rs, np.stack([r.own for r in rs]))
    assert np.isclose(s["extra"][1] * 12, total)
