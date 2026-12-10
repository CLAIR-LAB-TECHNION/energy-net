"""
Episodes for the learning-ISO experiment (E-RL2).

A pool of (market, day) pairs is solved once by the stochastic planner
(lambda*, q*). An episode is a block of consecutive days of one market
under one *latent error regime* (sigma_ref, sigma_price): the ISO's posted
base price and references are the planner's plus fresh errors every day,

    lambda_hat = lambda* + sigma_price * u_d,   q_hat_i = q*_i + sigma_ref * e_{i,d},

mirroring D3-E2 (tradeoff.py), where the best curvature moved with the
regime. The ISO observes ex-ante day features only; the regime must be
inferred from yesterday's realized deviations (MarketISOEnv feedback).
"""

from dataclasses import dataclass
from typing import List, Sequence

import numpy as np

from energy_net.gym_envs.market_iso_env import DayContext
from energy_net.market import PassiveResponse, make_synthetic_market

N_FEATURES = 6


@dataclass
class _Solved:
    market: object
    day: int
    capacity: np.ndarray
    lam: np.ndarray
    q_star: np.ndarray
    cost_passive: float
    cost_optimal: float


class EpisodePool:
    def __init__(self, seeds: Sequence[int], days: int = 14, share: float = 0.3,
                 n_prosumers: int = 20, n_scenarios: int = 12, episode_days: int = 7,
                 sigma_ref=(0.0, 0.25), sigma_price=(0.0, 0.04)):
        self.episode_days = episode_days
        self.sigma_ref, self.sigma_price = sigma_ref, sigma_price
        self.blocks: List[List[_Solved]] = []
        for seed in seeds:
            market = make_synthetic_market(n_prosumers=n_prosumers, days=days, seed=seed,
                                           prosumer_energy_share=share)
            battery = market.population.battery
            solved = []
            for d in range(days):
                capacity = market.scenarios(d, n_scenarios, seed)
                sol = market.plan(d, capacity)
                load, pv, _ = market.day_inputs(d)
                passive = market.outcome(d, PassiveResponse().respond(load, pv, battery, None), capacity)
                optimal = market.outcome(d, market.planner_response(d, sol), capacity)
                solved.append(_Solved(market, d, capacity, sol.marginal_cost, load - pv + sol.battery,
                                      passive.system_cost, optimal.system_cost))
            self.blocks.append(solved)

    def sample(self, rng: np.random.Generator, regime=None) -> List[DayContext]:
        block = self.blocks[rng.integers(len(self.blocks))]
        start = rng.integers(len(block) - self.episode_days + 1)
        if regime is None:
            regime = (rng.uniform(*self.sigma_ref), rng.uniform(*self.sigma_price))
        s_ref, s_price = regime
        out = []
        for item in block[start:start + self.episode_days]:
            lam_hat = item.lam + s_price * rng.normal(size=item.lam.shape)
            q_hat = item.q_star + s_ref * rng.normal(size=item.q_star.shape)
            features = np.array([
                lam_hat.mean(), lam_hat.max() / 10.0, lam_hat.std(), np.abs(q_hat).mean(),
                q_hat.sum(axis=0).max() / max(np.abs(q_hat.sum(axis=0)).mean(), 1e-9) / 5.0,
                float(item.day % 7) / 7.0,
            ])
            out.append(DayContext(market=item.market, day=item.day, base_price=lam_hat,
                                  reference=q_hat, capacity=item.capacity, features=features,
                                  cost_passive=item.cost_passive, cost_optimal=item.cost_optimal))
        return out
