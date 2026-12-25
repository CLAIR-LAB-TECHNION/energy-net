"""The block-wise market equals core.World, and the statements about many prosumers (THEORY.md 7)."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from research.h5_strategic import core
from research.h5_strategic import large_market as lm
from research.h5_strategic.core import P0, T, Design, World, play


@pytest.fixture(scope="module")
def pool():
    with ThreadPoolExecutor(2) as p:
        yield p


@pytest.mark.parametrize("case,design,plan", [("frozen:whole", Design(), "whole"),
                                              ("own30:day", Design(every=30), "day"),
                                              ("known:day", Design(known=True), "day")])
def test_same_market_as_the_small_simulator(pool, case, design, plan):
    r = play(World(3, n=6, days=35), design, [plan] * 6)
    meta, extra = lm.LargeMarket((6, 35, 3, 0, 0.3, "stay", "tight"), pool).play(case)
    assert np.allclose(extra, r["extra"], atol=1e-4)
    assert np.isclose(meta["profit"], r["profit"], atol=1e-4)
    assert np.isclose(meta["gain"], r["gain"], atol=1e-4)
    assert np.isclose(meta["eue"] * 6, r["eue"], atol=1e-4)


@pytest.fixture(scope="module")
def market(pool):
    return lm.LargeMarket((70, 40, 1, 0, 0.3, "move", "standard"), pool)      # two blocks


@pytest.mark.parametrize("case", ["learn:whole", "wait:whole", "own30:mix", "learn:c10*0.5"])
def test_accounts_add_up(market, case):
    meta, extra = market.play(case, rounds=2)
    assert extra.size == 70
    assert np.isclose(meta["gain"], meta["profit"] - extra.mean(), atol=1e-8)


def test_moving_prosumers_wait_on_the_old_tariff(monkeypatch):
    monkeypatch.setattr(lm, "MOVE_RATE", 9.0)                      # nearly everybody moves
    b = lm.Block((50, 60, 1, 0, 0.3, "move", "standard"), 0, sun=np.ones(60 + lm.HISTORY))
    m = lm.Meters(b, "wait")
    movers = np.flatnonzero(b.moved_in < b.days)
    assert movers.size > 40
    for i in movers:
        d = b.moved_in[i]
        assert m.measured[i].sum() == min(lm.WAIT, b.days - d) and m.measured[i, d]
    stay = lm.Block((50, 60, 1, 0, 0.3, "stay", "tight"), 0, sun=np.ones(60 + lm.HISTORY))
    assert not lm.Meters(stay, "wait").measured.any()


def test_a_coalition_gains_nothing_with_a_frozen_baseline(pool):
    """Theorem H5.6(a): the best joint plan is everybody's own best plan. Any other joint plan,
    here a common exaggeration of prices, costs the coalition more."""
    w = World(5, n=5, days=20)
    sched, own, v = core.start(w, Design())
    zero = np.zeros((20, T))
    cost = {}
    for x in (0.5, 1.0, 1.5):
        rs = [core.respond(w, Design(), sched, i, v * x, zero, "whole") for i in range(5)]
        cost[x] = core.score(w, Design(), sched, v, rs, own)["extra"].sum()
    assert cost[1.0] < min(cost[0.5], cost[1.5]) - 1e-3


def test_one_discount_exists_exactly_when_the_gain_covers_the_spread():
    """Proposition H5.7 on random populations of savings, including ones without a solution."""
    rng, seen = np.random.default_rng(0), set()
    for _ in range(300):
        n = 40
        y, gain = rng.normal(rng.uniform(-1, 1), rng.uniform(0.1, 1.5), n), rng.uniform(-0.5, 3)
        need = max(0.0, -np.sort(y)[int(0.05 * n)])                # the third smallest saving
        promised = gain - y.mean() - need >= 0
        tried = any(np.mean(y + m < -1e-12) <= 0.05 and gain - y.mean() - m >= -1e-12
                    for m in np.append(np.linspace(0, 6, 400), need))
        assert promised == tried
        seen.add(promised)
    assert seen == {True, False}


def test_other_prosumers_do_not_change_the_reward_for_moving_a_baseline():
    """Theorem H5.9: at given prices, a prosumer's reward for planning does not depend on N."""
    d, rewards = Design(every=6), []
    w = World(2, n=4, days=24)
    sched, own, v = core.start(w, d)
    zero = np.zeros((24, T))
    for others in (0, 3):
        rs = [core.respond(w, d, sched, i, v, zero, "whole" if i <= others else "day")
              for i in range(4)]
        rewards.append(core.score(w, d, sched, v, rs, np.stack([r.own for r in rs]))["extra"][0])
    assert np.isclose(*rewards)


def fake(folder, setting, seed, n, case, extra, profit, gain, eue=-0.1, gaps=()):
    import json
    grid, scenario, share = setting
    spec = (n, 360, seed, 0, share, scenario, grid)
    meta = dict(profit=profit, gain=gain, eue=eue, gaps=list(gaps), spec=spec, case=case)
    np.savez(folder / lm.file_name(spec, case), meta=json.dumps(meta), extra=np.asarray(extra))


@pytest.mark.parametrize("own_profit,frozen_profit,expected",
                         [(1.0, 2.0, "too easy"), (-1.0, -1.0, "is real"), (-1.0, None, "inconclusive")])
def test_the_verdict_follows_the_fixed_rule(tmp_path, own_profit, frozen_profit, expected):
    from research.h5_strategic.large_table import write
    out, extra = tmp_path / "large", np.linspace(-1, 0.1, 1000)
    out.mkdir()
    for k, setting in enumerate((g, s, f) for g in lm.GRIDS for s in lm.CASES for f in (0.3, 0.6)):
        for seed, n in ((100, 1000), (0, 10000)):
            fake(out, setting, seed, n, "known:day", 0 * extra, 2.0, 2.0)
            p = frozen_profit if frozen_profit is not None else (2.0 if k else -1.0)
            for d, x in (("frozen", p), ("learn", p), ("own30", own_profit), ("wait", p)):
                if d != "wait" or setting[1] == "move":
                    fake(out, setting, seed, n, d + ":whole", extra, x, 1.9)
    write(out)
    text = (tmp_path / "large_summary.md").read_text()
    big = text[text.index("**10,000 prosumers.**"):]
    assert expected in big and "own30" in big
