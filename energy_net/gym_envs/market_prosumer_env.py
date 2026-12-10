"""
Gymnasium adapter for learned (RL) prosumers in the multi-prosumer market.

A prosumer with a battery faces a day-ahead *personal tariff* posted by the
ISO (``energy_net.market.PersonalTariffs``: buy/sell curves, a quadratic
deviation term and a fixed charge) and decides its battery command each
interval. Episodes sample (day, tariff, prosumer) from a pool, so one
*shared* policy (parameter sharing) is trained for the whole population.

``PolicyResponse`` deploys such a policy on every prosumer of a day at once
and has the same ``respond`` interface as the market's LP best response, so
``Market.evaluate`` can score tariff designs under learned prosumers (does
a uniform price still make a learned fleet herd? does a personal reference
stabilize it?).

Observation (all prosumers share the encoding, ``fleet_observation``):
time of day, SoC, storage relative to the start-of-day level, battery size,
power and efficiency, the tariff's curvature, and the remaining day's buy
price, sell price and own net-load forecast (a ``lookahead`` window,
zero-padded after the end of the day).
Action: a in [-1, 1]; the grid-side command is a * charge rate (a > 0) or
a * discharge rate (a < 0); the physics clips infeasible requests.
Reward: minus the interval's bill (buy q+ - sell q- + curvature/2 q^2) and
battery wear; ending the day below the starting storage is charged at the
day's highest buy price (the LP best response has the same terminal rule).
"""

from typing import Callable, Optional, Sequence, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from energy_net.market import BatteryFleet, PersonalTariffs, physics
from energy_net.market.market import Market
from energy_net.market.response import Response

PRICE_CLIP = (-2.0, 5.0)
NET_CLIP = (-10.0, 10.0)
OBS_BOUND = 10.0


def observation_size(lookahead: int) -> int:
    return 8 + 3 * lookahead


def _window(rows: np.ndarray, t: int, lookahead: int) -> np.ndarray:
    """rows [N, T] -> [N, lookahead] values from t on, zero-padded."""
    out = np.zeros((rows.shape[0], lookahead))
    part = rows[:, t:t + lookahead]
    out[:, :part.shape[1]] = part
    return out


def fleet_observation(t: int, level: np.ndarray, start_level: np.ndarray, battery: BatteryFleet,
                      tariffs: PersonalTariffs, net_forecast: np.ndarray,
                      lookahead: int) -> np.ndarray:
    """[N, observation_size] observations of all prosumers at interval t."""
    n, steps = tariffs.buy.shape
    cap = np.maximum(battery.capacity, 1e-9)
    phase = 2.0 * np.pi * t / steps
    scalars = np.column_stack([
        np.full(n, np.sin(phase)), np.full(n, np.cos(phase)), np.full(n, (steps - t) / steps),
        level / cap, (level - start_level) / cap, battery.capacity / 15.0,
        battery.charge_rate / 2.5, np.log10(tariffs.quadratic + 1e-3) / 3.0,
    ])
    buy = np.clip(_window(tariffs.buy, t, lookahead), *PRICE_CLIP)
    sell = np.clip(_window(tariffs.sell, t, lookahead), *PRICE_CLIP)
    net = np.clip(_window(net_forecast, t, lookahead), *NET_CLIP)
    return np.concatenate([scalars, buy, sell, net], axis=1).astype(np.float32)


def _commands(actions: np.ndarray, battery: BatteryFleet) -> np.ndarray:
    a = np.clip(np.asarray(actions, dtype=float).reshape(-1), -1.0, 1.0)
    return np.where(a > 0, a * battery.charge_rate, a * battery.discharge_rate)


def _interval_cost(net, buy, sell, quadratic, applied, degradation_cost):
    energy = buy * np.maximum(net, 0.0) - sell * np.maximum(-net, 0.0)
    return energy + 0.5 * quadratic * net ** 2 + degradation_cost * np.abs(applied)


class MarketProsumerEnv(gym.Env):
    """
    Args:
        market: The market whose population supplies load, PV and batteries.
        tariff_pool: Sequence of (day, PersonalTariffs for the whole population),
            or a callable rng -> (day, tariffs). One entry is drawn per episode.
        lookahead: Length of the price / net-load window in the observation.
        forecast_noise: Lognormal sigma of the prosumer's own net-load forecast.
        degradation_cost: Wear per kWh moved (defaults to the market's).
        owners_only: Sample only prosumers that have a battery.
    """

    metadata = {"render_modes": []}

    def __init__(self, market: Market, tariff_pool, lookahead: int = 48,
                 forecast_noise: float = 0.0, degradation_cost: Optional[float] = None,
                 owners_only: bool = True, reward_scale: float = 1.0, seed: Optional[int] = None):
        super().__init__()
        self.market = market
        self.pool = tariff_pool
        self.lookahead = int(lookahead)
        self.forecast_noise = float(forecast_noise)
        self.degradation_cost = market.degradation_cost if degradation_cost is None else degradation_cost
        self.reward_scale = float(reward_scale)
        battery = market.population.battery
        self.candidates = np.flatnonzero(battery.capacity > 0) if owners_only else np.arange(market.n)
        if self.candidates.size == 0:
            raise ValueError("the population has no battery owners")
        self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        size = observation_size(self.lookahead)
        self.observation_space = spaces.Box(-OBS_BOUND, OBS_BOUND, shape=(size,), dtype=np.float32)
        self._rng = np.random.default_rng(seed)

    def _draw(self) -> Tuple[int, PersonalTariffs]:
        if callable(self.pool):
            return self.pool(self._rng)
        return self.pool[self._rng.integers(len(self.pool))]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        day, tariffs = self._draw()
        i = int(self._rng.choice(self.candidates))
        load, pv, _ = self.market.day_inputs(day)
        self.battery = self.market.population.battery.subset([i])
        self.tariffs = PersonalTariffs(tariffs.buy[i:i + 1], tariffs.sell[i:i + 1],
                                       tariffs.quadratic[i:i + 1])
        self.load, self.pv = load[i:i + 1], pv[i:i + 1]
        noise = (self._rng.lognormal(0.0, self.forecast_noise, (2,) + self.load.shape)
                 if self.forecast_noise > 0 else np.ones((2,) + self.load.shape))
        self.forecast = self.load * noise[0] - self.pv * noise[1]
        self.level = self.battery.initial.copy()
        self.start = self.level.copy()
        self.t = 0
        return self._obs(), {"day": day, "prosumer": i}

    def _obs(self) -> np.ndarray:
        return fleet_observation(self.t, self.level, self.start, self.battery, self.tariffs,
                                 self.forecast, self.lookahead)[0]

    def step(self, action):
        t = self.t
        out = physics.step(self.level, _commands(action, self.battery), self.load[:, t],
                           self.pv[:, t], self.battery)
        cost = _interval_cost(out.net, self.tariffs.buy[:, t], self.tariffs.sell[:, t],
                              self.tariffs.quadratic, out.applied, self.degradation_cost)
        self.level = out.level
        self.t += 1
        terminated = self.t >= self.load.shape[1]
        if terminated:
            shortfall = np.maximum(self.start - self.level, 0.0)
            cost = cost + self.tariffs.buy.max() * shortfall / self.battery.charge_efficiency
        reward = -float(cost[0]) / self.reward_scale
        obs = self._obs() if not terminated else np.zeros(self.observation_space.shape, np.float32)
        return obs, reward, terminated, False, {"net": float(out.net[0])}


class PolicyResponse:
    """
    Response model: a shared policy controls every battery of the population.

    Args:
        policy: Callable mapping observations [N, d] to actions [N, 1], e.g.
            ``lambda obs: model.predict(obs, deterministic=True)[0]`` for SB3.
        lookahead: Must match the policy's training environment.
        forecast_noise: Lognormal sigma of each prosumer's net-load forecast.
    """

    def __init__(self, policy: Callable[[np.ndarray], np.ndarray], lookahead: int = 48,
                 forecast_noise: float = 0.0, seed: int = 0):
        self.policy = policy
        self.lookahead = int(lookahead)
        self.forecast_noise = float(forecast_noise)
        self._rng = np.random.default_rng(seed)

    def respond(self, load, pv, battery: BatteryFleet, tariffs: PersonalTariffs,
                initial=None) -> Response:
        load = np.asarray(load, dtype=float)
        pv = np.asarray(pv, dtype=float)
        n, steps = load.shape
        level = (battery.initial if initial is None else np.asarray(initial, dtype=float)).copy()
        start = level.copy()
        if self.forecast_noise > 0:
            noise = self._rng.lognormal(0.0, self.forecast_noise, (2, n, steps))
            forecast = load * noise[0] - pv * noise[1]
        else:
            forecast = load - pv
        owners = battery.capacity > 0
        net = load - pv
        charge, discharge = np.zeros((n, steps)), np.zeros((n, steps))
        soc = np.empty((n, steps + 1))
        soc[:, 0] = level
        for t in range(steps):
            command = np.zeros(n)
            if owners.any():
                obs = fleet_observation(t, level, start, battery, tariffs, forecast, self.lookahead)
                command[owners] = _commands(self.policy(obs[owners]), battery.subset(np.flatnonzero(owners)))
            out = physics.step(level, command, load[:, t], pv[:, t], battery)
            level = out.level
            soc[:, t + 1] = level
            net[:, t] = out.net
            charge[:, t] = np.maximum(out.applied, 0.0)
            discharge[:, t] = np.maximum(-out.applied, 0.0)
        return Response(net=net, charge=charge, discharge=discharge, soc=soc)


def tariff_pool(market: Market, days: Sequence[int], designs_for_day: Callable[[int], dict]):
    """[(day, tariffs)] for every design returned by ``designs_for_day(day)``."""
    return [(d, tariffs) for d in days for tariffs in designs_for_day(d).values()]
