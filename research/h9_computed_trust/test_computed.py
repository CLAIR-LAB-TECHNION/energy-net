"""Personal trusts against h7 with one trust, and what a trust can and cannot change."""

import numpy as np
import pytest

from research.h7_checked_days import model as h7
from research.h9_computed_trust.run import RULES, market, play, rebates, trusts

SMALL = dict(days=20, n=6)


@pytest.mark.parametrize("trust", [0.0, 0.37])
def test_equal_trusts_give_h7(trust):
    world, new = market("new", 0.3, 3, **SMALL)
    mine = play(world, new, [trust] * world.n, 5)
    rule = h7.Rule(source="secret", level=True, trust=trust, checks=0, rest=False)
    theirs = h7.play(world, rule, "whole", 5)
    for k in ("profit", "gain", "eue", "error"):
        assert mine[k] == pytest.approx(theirs[k], abs=1e-6)
    assert np.allclose(mine["extra"], theirs["extra"], atol=1e-6)


def test_trust_follows_battery_size():
    world, _ = market("new", 0.3, 3, **SMALL)
    assert (world.bat.cap < 1e-6).any()
    for cap, t in zip(world.bat.cap, trusts(world, RULES["none 1, battery 0.37"])):
        assert t == (1.0 if cap < 1e-6 else 0.37)


def test_mixed_market():
    world, new = market("mixed", 0.3, 3, **SMALL)
    old, _ = market("new", 0.3, 3, **SMALL)
    plain = h7.CheckedWorld(3, share=0.3, profile=0.25, **SMALL)
    assert new.sum() == world.n // 2
    assert np.array_equal(world.net, old.net)               # same reference as the market of h7
    assert np.array_equal(world.frozen[~new], plain.frozen[~new])
    assert np.allclose(world.frozen[new], plain.frozen[~new].mean(0))


def test_no_battery_full_trust_has_smaller_error():
    world, new = market("new", 0.3, 3, **SMALL)
    none = world.bat.cap < 1e-6
    r = {t: play(world, new, np.where(none, t, 0.37), 5) for t in (0.37, 1.0)}
    err = {t: np.abs(x["nhat"] - world.net)[none].sum(2)[:, 5:].mean() for t, x in r.items()}
    assert err[1.0] < err[0.37]
    assert np.abs(r[1.0]["b"][none]).max() < 1e-5           # and it has nothing to respond with


def test_rebates():
    x = np.arange(20.0)
    m, each = rebates([dict(extra=x, new=x < 10)])
    assert m[True] == pytest.approx(np.quantile(x[:10], 0.95)) and each[0, 0] == m[True]
    assert each[0, 15] == m[False]
