"""The interface MPAC consumes, checked with a stand-in agent; the real MPAC test runs only
when MPAC_IMPL names the lab's implementation (see mpac_adapter.py).

Run: python -m pytest research/r2_rp_shield -q
"""

import os

import numpy as np
import pytest

from research.r2_rp_shield import mpac_adapter
from research.r2_rp_shield.mpac_adapter import MPACAdapter, MPACNotAvailable, check_env
from research.r2_rp_shield.shielded_env import COST_NAMES, DaysPool, ShieldedISOEnv

SMALL = dict(n_prosumers=4, n_days=3, n_scenarios=4)


@pytest.fixture(scope="module")
def env_fns():
    pool = DaysPool((0,), drift=True, **SMALL)
    return [lambda: ShieldedISOEnv(pool.sample, shield=True, seed=0)]


class StandIn:
    """Implements the MPAC interface with a random policy (no learning)."""

    def __init__(self, env_fns, reward_dim, cost_dim, budgets, seed=0, **kw):
        self.envs = [f() for f in env_fns]
        self.dims, self.budgets = (reward_dim, cost_dim), budgets
        self.rng = np.random.default_rng(seed)

    def learn(self, total_timesteps, on_step=None):
        env = self.envs[0]
        env.reset(seed=0)
        for _ in range(total_timesteps):
            _, _, done, _, info = env.step(env.action_space.sample())
            assert info["reward_vector"].shape == (self.dims[0],)
            assert info["cost_vector"].shape == (self.dims[1],)
            if on_step is not None:
                on_step([info])
            if done:
                env.reset()

    def predict(self, obs, deterministic=True):
        return self.envs[0].action_space.sample()

    def save(self, path):
        pass

    @classmethod
    def load(cls, path, env_fns):
        return cls(env_fns, 1, len(COST_NAMES), np.zeros(len(COST_NAMES)))


@pytest.mark.parametrize("shield", [True, False])
def test_env_exposes_vector_reward_and_constraints(shield):
    pool = DaysPool((0,), drift=True, **SMALL)
    assert check_env(ShieldedISOEnv(pool.sample, shield=shield, seed=0)) == (1, len(COST_NAMES))


def test_adapter_runs_an_agent_with_the_interface(env_fns):
    calls = []
    agent = MPACAdapter(env_fns, seed=0, impl=StandIn)
    agent.learn(5, on_step=calls.append)
    assert len(calls) == 5
    assert agent.agent.dims == (1, len(COST_NAMES))
    action = agent.predict(np.zeros(11, np.float32))
    assert np.all(np.abs(action) <= 1.0)


def test_adapter_explains_how_to_plug_in_mpac(env_fns, monkeypatch):
    monkeypatch.delenv(mpac_adapter.ENV_VAR, raising=False)
    with pytest.raises(MPACNotAvailable, match="MPAC_IMPL"):
        MPACAdapter(env_fns)


@pytest.mark.skipif(not os.environ.get(mpac_adapter.ENV_VAR),
                    reason="MPAC_IMPL not set: the lab's MPAC is not plugged in")
def test_real_mpac_trains_briefly(env_fns):
    module = os.environ[mpac_adapter.ENV_VAR].partition(":")[0]
    pytest.importorskip(module)
    agent = MPACAdapter(env_fns, seed=0)
    agent.learn(64)
    assert agent.predict(np.zeros(11, np.float32)) is not None
