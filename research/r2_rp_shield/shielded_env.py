"""
R2: a learning ISO inside billed-day certified Pareto rounds, with a revealed-preference shield.

One step is one billed day (billed_rounds.BilledRounds). The action proposes the
curvature c_k (log scale). With ``shield=True`` the posted curvature is the smallest
certified grid curvature >= the proposal (else the largest certified one), and the ISO
falls back to the status-quo price when nothing is certified. Theorem 6(a) and (c) then
hold on every day for every policy parameter, during training too: the shield's
certificate is computed at the posted tariff, so the proof of 6(c) applies unchanged.
With ``shield=False`` the proposal is posted as is (the PPO-Lagrangian baseline), and
only the bill-neutral accounting (6(a), 6(b)) is guaranteed.

The env exposes the vector-CMDP interface used by MPAC with vectorized constraints
(same keys as energy_net/gym_envs/market_iso_env.py):

  info["reward_vector"]  (-G(Q^k),) / cost_scale: the ISO's own expected cost
  info["cost_vector"]    (unserved energy above the guaranteed level (kWh),
                          ISO profit loss versus yesterday / cost_scale,
                          share of prosumers worse off than the same day's status quo)
  info["budgets"]        per-day budgets of the cost vector

and diagnostics: proposed and posted curvature, fallback, certified, violation (unserved
energy above max(limit, status-quo forecast) + forecast error), n_certified.

The observation is computed before acting and includes today's certificates: the share of
certified grid curvatures and the smallest certified one.
"""

from typing import Callable, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from research.e4_certified_rounds.cpr import GRID
from research.r2_rp_shield.billed_rounds import BilledRounds, Days

COST_NAMES = ("eue_above_guarantee", "iso_profit_loss", "share_worse_off")
REWARD_NAMES = ("iso_cost",)
N_OBS = 11


class DaysPool:
    """Pre-built runs of billed days; an episode is one run."""

    def __init__(self, seeds: Sequence[int], n_prosumers=20, n_days=14, drift=(False, True),
                 share=0.3, n_scenarios=12, outage_scale=1.0, forecast_noise=0.0,
                 planner=False):
        drifts = drift if isinstance(drift, (tuple, list)) else (drift,)
        self.items = [Days(seed=s, n_prosumers=n_prosumers, n_days=n_days, drift=d, share=share,
                           n_scenarios=n_scenarios, outage_scale=outage_scale,
                           forecast_noise=forecast_noise, planner=planner)
                      for s in seeds for d in drifts]

    def sample(self, rng: np.random.Generator) -> Days:
        return self.items[rng.integers(len(self.items))]


class ShieldedISOEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, sample_days: Callable[[np.random.Generator], Days], shield: bool = True,
                 status: str = "flat", margin: float = 1.0, limit: Optional[float] = None,
                 grid=GRID, budgets=(0.0, 0.5, 0.0), cost_scale: float = 100.0,
                 exact: bool = False, seed: Optional[int] = None):
        super().__init__()
        self.sample_days, self.shield = sample_days, bool(shield)
        self.status, self.margin, self.limit, self.exact = status, margin, limit, exact
        self.grid = tuple(grid)
        self.log_c = np.log10([self.grid[0], self.grid[-1]])
        self.budgets = np.asarray(budgets, dtype=float)
        self.cost_scale = float(cost_scale)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-10.0, 10.0, shape=(N_OBS,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)
        self.rounds: Optional[BilledRounds] = None

    # ------------------------------------------------------------------ helpers
    def decode(self, action) -> float:
        a = float(np.clip(np.asarray(action, dtype=float).reshape(-1)[0], -1.0, 1.0))
        return float(10.0 ** (self.log_c[0] + (a + 1.0) / 2.0 * (self.log_c[1] - self.log_c[0])))

    def encode(self, curvature: float) -> np.ndarray:
        a = 2.0 * (np.log10(curvature) - self.log_c[0]) / (self.log_c[1] - self.log_c[0]) - 1.0
        return np.array([a], dtype=np.float32)

    def _norm_log_c(self, c):
        if c is None:
            return -1.5
        return float(self.encode(c)[0])

    def _obs(self) -> np.ndarray:
        r = self.rounds
        if r.done:
            return np.zeros(N_OBS, dtype=np.float32)
        k = r.k + 1
        days, limit = r.d, max(r.limit, 1e-6)
        allowed = r.certified_set()
        inflexible = days.base_fc[k] + days.net_fc[k].sum(axis=0)
        last = r.records[-1]
        obs = np.array([
            inflexible.max() / max(r.gc.cap_total.mean(axis=0).max(), 1e-9),
            min(r.eue_sq_forecast() / limit, 10.0),
            len(allowed) / len(self.grid),
            self._norm_log_c(min(allowed)) if allowed else 1.5,
            min(last["eue"] / limit, 10.0),
            self._norm_log_c(last["curvature"]),
            float(last.get("fallback", False)),
            min(last.get("mean_move", 0.0), 10.0),
            np.clip(last.get("profit_change", 0.0) / self.cost_scale, -10.0, 10.0),
            float(days.drift),
            r.k / max(days.n_days - 1, 1),
        ])
        return np.clip(obs, -10.0, 10.0).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        days = (options or {}).get("days") or self.sample_days(self._rng)
        self.rounds = BilledRounds(days, status=self.status, limit=self.limit,
                                   margin=self.margin, grid=self.grid, exact=self.exact)
        return self._obs(), {}

    def step(self, action):
        r = self.rounds
        proposed = self.decode(action)
        if self.shield:
            c = r.shield(proposed)
            rec = r.post(c) if c is not None else r.fallback()
        else:
            rec = r.post(proposed)
        excess = max(rec["eue"] - rec["guarantee"], 0.0)
        reward_vector = -np.array([rec["iso_cost"]]) / self.cost_scale
        cost_vector = np.array([excess, max(-rec["profit_change"], 0.0) / self.cost_scale,
                                rec["share_worse_off"]])
        terminated = r.done
        info = {
            "reward_vector": reward_vector, "cost_vector": cost_vector,
            "budgets": self.budgets.copy(),
            "proposed": proposed, "curvature": rec["curvature"] or 0.0,
            "fallback": rec["fallback"], "certified": bool(rec["certified"]),
            "violation": excess > 1e-9, "eue": rec["eue"], "guarantee": rec["guarantee"],
            "n_certified": rec["n_certified"], "iso_cost": rec["iso_cost"], "W": rec["W"],
        }
        if "gap" in rec:
            info["gap"] = rec["gap"]
        return self._obs(), float(reward_vector.sum()), terminated, False, info
