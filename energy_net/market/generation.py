"""
Generation fleet, outage scenarios and merit-order economic dispatch.

Supply is finite: when net demand exceeds the available capacity, the
remainder is shed (unserved energy, valued at VoLL). This removes the
"peakers are always available" assumption of the single-prosumer stack.
Energies are kWh per interval; costs are money per kWh.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class GeneratorUnit:
    """
    One dispatchable (or variable) unit.

    ``outage_rate`` is the probability that the unit is unavailable for a
    whole day (forced outage). ``profile`` is an optional availability
    multiplier per interval, of length ``steps_per_day`` (repeated daily)
    or of the full horizon; utility-scale solar is a zero-cost unit with a
    solar profile.
    """

    name: str
    capacity: float
    marginal_cost: float
    outage_rate: float = 0.0
    profile: Optional[np.ndarray] = None

    def __post_init__(self):
        if self.capacity < 0 or not np.isfinite(self.capacity):
            raise ValueError(f"{self.name}: capacity must be finite and nonnegative")
        if not 0.0 <= self.outage_rate < 1.0:
            raise ValueError(f"{self.name}: outage_rate must be in [0, 1)")
        if self.profile is not None:
            profile = np.asarray(self.profile, dtype=float)
            if profile.ndim != 1 or np.any(profile < 0) or not np.all(np.isfinite(profile)):
                raise ValueError(f"{self.name}: profile must be a nonnegative 1-D array")

    def availability(self, day: int, steps_per_day: int) -> np.ndarray:
        if self.profile is None:
            return np.ones(steps_per_day)
        profile = np.asarray(self.profile, dtype=float)
        if profile.shape[0] == steps_per_day:
            return profile
        start = day * steps_per_day
        if start + steps_per_day > profile.shape[0]:
            raise IndexError(f"{self.name}: profile does not cover day {day}")
        return profile[start:start + steps_per_day]


@dataclass(frozen=True)
class GenerationFleet:
    units: Sequence[GeneratorUnit]
    voll: float = 10.0

    def __post_init__(self):
        if not self.units:
            raise ValueError("a fleet needs at least one unit")
        if self.voll <= max(u.marginal_cost for u in self.units):
            raise ValueError("VoLL must exceed every unit's marginal cost")

    @property
    def costs(self) -> np.ndarray:
        return np.array([u.marginal_cost for u in self.units], dtype=float)

    @property
    def names(self):
        return [u.name for u in self.units]

    def nominal_capacity(self, day: int, steps_per_day: int) -> np.ndarray:
        """[U, T] capacity with every unit available."""
        return np.stack([u.capacity * u.availability(day, steps_per_day) for u in self.units])

    def capacity_scenarios(self, day: int, steps_per_day: int, n_scenarios: int,
                           seed: int = 0) -> np.ndarray:
        """
        [S, U, T] available capacity under sampled forced outages.

        Scenarios are a deterministic function of (seed, day), so every
        pricing design is evaluated on the same draws (common random
        numbers).
        """
        rng = np.random.default_rng([seed, day])
        rates = np.array([u.outage_rate for u in self.units])
        available = rng.random((n_scenarios, len(self.units))) >= rates[None, :]
        nominal = self.nominal_capacity(day, steps_per_day)
        return available[:, :, None] * nominal[None, :, :]


@dataclass(frozen=True)
class DispatchResult:
    """Outcome of merit-order dispatch, per scenario and interval."""

    demand: np.ndarray          # [S, T]
    unit_output: np.ndarray     # [S, U, T]
    served: np.ndarray          # [S, T]
    shed: np.ndarray            # [S, T] unserved energy
    spill: np.ndarray           # [S, T] excess supply curtailed (net export)
    generation_cost: np.ndarray  # [S, T]
    marginal_price: np.ndarray  # [S, T] cost of the marginal unit (VoLL when shedding)

    @property
    def n_scenarios(self) -> int:
        return int(self.demand.shape[0])


def economic_dispatch(demand, capacity: np.ndarray, costs: np.ndarray, voll: float,
                      tolerance: float = 1e-9) -> DispatchResult:
    """
    Merit-order dispatch of ``demand`` ([T] or [S, T]) on ``capacity`` [S, U, T].

    Cheapest units are loaded first. Negative demand (net export) is
    spilled at no cost. The marginal price is the cost of the cheapest unit
    with spare capacity, or VoLL if load is shed.
    """
    capacity = np.asarray(capacity, dtype=float)
    if capacity.ndim != 3:
        raise ValueError("capacity must be [S, U, T]")
    s, u, t = capacity.shape
    demand = np.broadcast_to(np.asarray(demand, dtype=float), (s, t))
    costs = np.asarray(costs, dtype=float)
    order = np.argsort(costs, kind="stable")

    positive = np.maximum(demand, 0.0)
    spill = np.maximum(-demand, 0.0)
    remaining = positive.copy()
    output = np.zeros_like(capacity)
    price = np.full((s, t), np.nan)
    for unit in order:
        take = np.minimum(remaining, capacity[:, unit, :])
        output[:, unit, :] = take
        remaining = remaining - take
        has_spare = (capacity[:, unit, :] - take) > tolerance
        price = np.where(np.isnan(price) & has_spare, costs[unit], price)
    shed = np.where(remaining > tolerance, remaining, 0.0)
    price = np.where(shed > 0, voll, price)
    price = np.where(np.isnan(price), voll, price)
    # Spilled (negative) demand has a zero marginal value.
    price = np.where(demand < -tolerance, 0.0, price)
    cost = np.einsum("sut,u->st", output, costs)
    return DispatchResult(demand=demand.copy(), unit_output=output, served=positive - shed,
                          shed=shed, spill=spill, generation_cost=cost, marginal_price=price)
