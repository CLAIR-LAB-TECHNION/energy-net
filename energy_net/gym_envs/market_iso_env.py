"""
Gymnasium adapter for a learning ISO that tunes a personal-reference tariff.

Each step is one day. The ISO has a base price lambda_hat [T] and a
reference schedule q_hat [N, T] for every prosumer (from its planner and
its learned prosumer models; see research/d3_prosumer_models) and posts

    bill_i = (lambda_hat + markup) . q_i + c / 2 * ||q_i - q_hat_i||^2.

The action chooses the curvature c (log scale) and the markup. The best c
depends on how wrong lambda_hat and q_hat are (THEORY D3.3: small c herds
on price errors, large c copies reference errors), and those errors are not
observed directly: the ISO sees yesterday's realized deviations. Episodes
are several days of one (latent) error regime, so the problem is a POMDP.

The environment exposes the *robust multi-objective CMDP* interface of
MPAC (AAAI-2027 draft, Eq. 1) with a vector of constraints:

  info["reward_vector"]  r = (-ISO cost G(Q),)   [scaled]; G(Q) = expected
                         generation cost + VoLL * EUE. Battery wear is a
                         household cost the ISO does not observe, so it is
                         not in the reward (households are protected by the
                         share_worse_off constraint).
  info["cost_vector"]    c = (unserved energy, revenue deficit,
                              share of prosumers worse off than under
                              the plain uniform price lambda_hat)
  info["budgets"]        b (per-day budgets of the cost vector)

The scalar ``reward`` is the plain sum of the reward vector; constrained
learners should use the vectors (``VectorLagrangian`` scalarizes them with
one multiplier per constraint for standard RL algorithms).
"""

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from energy_net.market import designs, summarize, value_capture
from energy_net.market.market import Market

COST_NAMES = ("unserved_energy", "revenue_deficit", "share_worse_off")
REWARD_NAMES = ("iso_cost",)
OBS_BOUND = 100.0


@dataclass(frozen=True)
class DayContext:
    """What the ISO knows before posting day ``day``'s tariff, plus evaluation data."""

    market: Market
    day: int
    base_price: np.ndarray        # [T] lambda_hat
    reference: np.ndarray         # [N, T] q_hat
    capacity: np.ndarray          # [S, U, T] supply scenarios used for scoring
    features: np.ndarray          # [F] ex-ante features observed by the ISO
    cost_passive: float           # for value capture (diagnostic only)
    cost_optimal: float


class MarketISOEnv(gym.Env):
    """
    Args:
        episode: Callable rng -> list of DayContext (one episode: consecutive
            days of one error regime). Built by the experiment.
        response_model: The prosumers (LP best response or a learned policy).
        n_features: Length of DayContext.features.
        budgets: Per-day budgets of the cost vector (same order as COST_NAMES).
        curvature_range, markup_range: Action bounds (curvature on log scale).
        cost_scale: Divides the reward vector (keeps returns O(1)).
        fairness: Score the third constraint against the uniform price (costs a
            second evaluation per step); if False it is reported as 0.
    """

    metadata = {"render_modes": []}

    def __init__(self, episode: Callable[[np.random.Generator], Sequence[DayContext]],
                 response_model, n_features: int, budgets=(0.5, 0.0, 0.5),
                 curvature_range=(1e-3, 3.0), markup_range=(-0.05, 0.05),
                 cost_scale: float = 100.0, fairness: bool = True, seed: Optional[int] = None):
        super().__init__()
        self.episode_fn = episode
        self.response_model = response_model
        self.budgets = np.asarray(budgets, dtype=float)
        self.log_c = np.log10(np.asarray(curvature_range, dtype=float))
        self.markup_range = np.asarray(markup_range, dtype=float)
        self.cost_scale = float(cost_scale)
        self.n_features = int(n_features)
        self.fairness = bool(fairness)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        # features + yesterday's feedback (6) + progress through the episode (1)
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(self.n_features + 7,),
                                            dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    # ------------------------------------------------------------------ helpers
    def decode(self, action) -> tuple:
        a = np.clip(np.asarray(action, dtype=float).reshape(-1), -1.0, 1.0)
        log_c = self.log_c[0] + (a[0] + 1.0) / 2.0 * (self.log_c[1] - self.log_c[0])
        markup = self.markup_range[0] + (a[1] + 1.0) / 2.0 * (self.markup_range[1] - self.markup_range[0])
        return 10.0 ** log_c, markup

    def _obs(self) -> np.ndarray:
        ctx = self.days[min(self.k, len(self.days) - 1)]
        progress = np.array([self.k / max(len(self.days), 1)])
        obs = np.concatenate([ctx.features, self.feedback, progress])
        return np.clip(obs, -OBS_BOUND, OBS_BOUND).astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        self.days = list(self.episode_fn(self._rng))
        if not self.days:
            raise ValueError("an episode needs at least one day")
        self.k = 0
        self.feedback = np.zeros(6)
        return self._obs(), {}

    def step(self, action):
        ctx = self.days[self.k]
        curvature, markup = self.decode(action)
        market, n = ctx.market, ctx.reference.shape[0]
        price = ctx.base_price + markup
        tariffs = designs.personal_reference(price, ctx.reference, curvature)
        outcome = market.evaluate(ctx.day, tariffs, self.response_model, ctx.capacity)
        reference_bills = None
        if self.fairness:
            reference_bills = market.evaluate(ctx.day, designs.uniform_marginal_cost(n, price),
                                              self.response_model, ctx.capacity).bills
        metrics = summarize(outcome, reference_bills=reference_bills)

        iso_cost = outcome.generation_cost + outcome.voll * outcome.eue  # G(Q): observable by the ISO
        reward_vector = -np.array([iso_cost]) / self.cost_scale
        cost_vector = np.array([metrics["eue"], max(-metrics["iso_surplus"], 0.0) / self.cost_scale,
                                metrics.get("share_worse_off", 0.0)])
        q = outcome.response.net
        dev = np.linalg.norm(q - ctx.reference, axis=1)
        self.feedback = np.array([
            float(dev.mean()), float(np.linalg.norm((q - ctx.reference).sum(axis=0))) / n,
            float(np.log10(curvature)), float(markup) * 10.0, float(metrics["eue"]),
            float(metrics["peak"] / max(outcome.base_load.max(), 1e-9)),
        ])
        self.k += 1
        terminated = self.k >= len(self.days)
        info = {
            "reward_vector": reward_vector, "cost_vector": cost_vector, "budgets": self.budgets.copy(),
            "curvature": curvature, "markup": markup,
            "value_capture": value_capture(outcome.system_cost, ctx.cost_passive, ctx.cost_optimal),
            "system_cost": outcome.system_cost, "eue": metrics["eue"],
        }
        obs = self._obs() if not terminated else np.zeros(self.observation_space.shape, np.float32)
        return obs, float(reward_vector.sum()), terminated, False, info


class VectorLagrangian(gym.Wrapper):
    """
    Scalarizes a vector-constrained env for a standard RL learner:

        r_t = w . r_vec_t - sum_j lambda_j * (c_vec_t[j] - b_j)

    The multipliers are set from outside (``set_multipliers``), so that
    one dual-ascent rule can serve many vectorized copies of the env; at
    the end of an episode ``info["episode_costs"]`` holds the per-day mean
    of the cost vector for that update.
    """

    def __init__(self, env: gym.Env, weights=None, n_costs: int = len(COST_NAMES)):
        super().__init__(env)
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        self.multipliers = np.zeros(n_costs)
        self._costs = []

    def set_multipliers(self, multipliers):
        self.multipliers = np.maximum(np.asarray(multipliers, dtype=float), 0.0)

    def reset(self, **kwargs):
        self._costs = []
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        r_vec, c_vec, budgets = info["reward_vector"], info["cost_vector"], info["budgets"]
        scalar = float(r_vec @ self.weights) if self.weights is not None else float(r_vec.sum())
        scalar -= float(self.multipliers @ (c_vec - budgets))
        self._costs.append(c_vec)
        if terminated or truncated:
            info = dict(info, episode_costs=np.mean(self._costs, axis=0))
        return obs, scalar, terminated, truncated, info


def dual_ascent(multipliers, episode_costs, budgets, lr: float = 0.5, normalizer=None):
    """Projected dual ascent on the mean episode cost vector."""
    excess = np.asarray(episode_costs, dtype=float) - np.asarray(budgets, dtype=float)
    if normalizer is not None:
        excess = excess / np.asarray(normalizer, dtype=float)
    return np.maximum(np.asarray(multipliers, dtype=float) + lr * excess, 0.0)
