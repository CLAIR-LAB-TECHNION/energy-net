"""The revealed-preference shield: anytime safety and shrinking identified sets.

Run: python -m pytest research/r2_rp_shield -q
"""

import numpy as np
import pytest

from research.e3_rp_certificate.identified_set import IdentifiedSet, afriat_slack
from research.r2_rp_shield.billed_rounds import BilledRounds, Days, run
from research.r2_rp_shield.shielded_env import DaysPool, ShieldedISOEnv

SMALL = dict(n_prosumers=6, n_days=5, n_scenarios=4)


@pytest.fixture(scope="module")
def pool():
    return DaysPool((0, 1), drift=(False, True), **SMALL)


def test_every_posted_curvature_is_certified(pool):
    """Random proposals, shielded: each day posts a certified curvature or falls back,
    and no day exceeds the guaranteed level (Theorem 6(c))."""
    env = ShieldedISOEnv(pool.sample, shield=True, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(4):
        env.reset()
        done = False
        while not done:
            _, _, done, _, info = env.step(rng.uniform(-1, 1, size=1))
            assert info["certified"] or info["fallback"]
            assert not info["violation"]
            assert info["cost_vector"][2] == 0.0          # no prosumer worse off


def test_no_violation_during_shielded_training(pool):
    """Anytime safety: zero violations across a short PPO training run inside the shield."""
    pytest.importorskip("stable_baselines3")
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.vec_env import DummyVecEnv

    seen = []

    class Count(BaseCallback):
        def _on_step(self):
            seen.extend(self.locals["infos"])
            return True

    vec = DummyVecEnv([lambda: ShieldedISOEnv(pool.sample, shield=True, seed=1)])
    model = PPO("MlpPolicy", vec, n_steps=16, batch_size=16, seed=0, verbose=0)
    model.learn(total_timesteps=48, callback=Count())
    assert len(seen) >= 48
    assert not any(i["violation"] for i in seen)
    assert all(i["certified"] or i["fallback"] for i in seen)


def test_identified_sets_shrink_as_logs_are_added():
    """Theorem 4(d): for a FIXED candidate tariff, an extra log can only shrink each set."""
    days = Days(seed=0, n_prosumers=6, n_days=6, drift=True)
    rounds = run(days, "fixed:0.3")              # varied tariffs give informative logs
    hist_b, hist_pi = np.stack(rounds.hist_b), np.stack(rounds.hist_pi)
    has = rounds.cert.has_battery
    i = int(np.flatnonzero(has)[0])
    b, pi = hist_b[:, i], hist_pi[:, i]
    slack = max(1e-7, 1.01 * afriat_slack(b, pi))   # one slack for every K
    limits = rounds.cert.limits(i)
    c = 1.0
    a = rounds.state["price"] - c * rounds.state["b"][i]   # one fixed candidate tariff
    t_check = list(range(0, b.shape[1], 6))
    prev = None
    for k in range(1, b.shape[0] + 1):
        ident = IdentifiedSet(b[:k], pi[:k], slack=slack, **limits)
        lo, hi = ident.bounds(a, c, intervals=t_check)
        ball_lo, ball_hi = ident.ball_box(a, c)
        if prev is not None:
            assert np.all(lo[t_check] >= prev[0][t_check] - 1e-6)
            assert np.all(hi[t_check] <= prev[1][t_check] + 1e-6)
            assert np.all(ball_lo >= prev[2] - 1e-9) and np.all(ball_hi <= prev[3] + 1e-9)
        prev = (lo, hi, ball_lo, ball_hi)


def test_unshielded_env_posts_the_proposal(pool):
    env = ShieldedISOEnv(pool.sample, shield=False, seed=2)
    env.reset()
    _, _, _, _, info = env.step(env.encode(0.05))
    assert info["curvature"] == pytest.approx(0.05)
    assert not info["fallback"]


def test_shield_picks_the_smallest_certified_curvature_above_the_proposal():
    days = Days(seed=0, n_prosumers=6, n_days=3, drift=False)
    rounds = BilledRounds(days)
    allowed = rounds.certified_set()
    assert allowed, "the default limit (status quo + 1 kWh) certifies some curvature"
    proposal = allowed[0] * 0.5
    assert rounds.shield(proposal) == min(c for c in allowed if c >= proposal)
    assert rounds.shield(1e9) == max(allowed)
