"""
A population of N heterogeneous prosumers, stored as arrays.

Energies are kWh per interval (grid side), rates are kWh per interval, and
time is indexed in intervals of ``1 / steps_per_day`` days. The scalar
``Prosumer`` entity remains the reference for one household's physics;
this module is its vectorized counterpart for the multi-prosumer market.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def _as_vector(name: str, value, n: int) -> np.ndarray:
    array = np.broadcast_to(np.asarray(value, dtype=float), (n,)).copy()
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


@dataclass(frozen=True)
class BatteryFleet:
    """Batteries of N prosumers (a zero capacity means no battery)."""

    capacity: np.ndarray
    charge_rate: np.ndarray
    discharge_rate: np.ndarray
    charge_efficiency: np.ndarray
    discharge_efficiency: np.ndarray
    initial: np.ndarray

    @classmethod
    def build(cls, capacity, charge_rate, discharge_rate=None, charge_efficiency=1.0,
              discharge_efficiency=1.0, initial=None) -> "BatteryFleet":
        capacity = np.asarray(capacity, dtype=float)
        n = capacity.shape[0]
        charge_rate = _as_vector("charge_rate", charge_rate, n)
        discharge_rate = charge_rate.copy() if discharge_rate is None else _as_vector(
            "discharge_rate", discharge_rate, n)
        initial = 0.5 * capacity if initial is None else _as_vector("initial", initial, n)
        fleet = cls(
            capacity=_as_vector("capacity", capacity, n),
            charge_rate=charge_rate,
            discharge_rate=discharge_rate,
            charge_efficiency=_as_vector("charge_efficiency", charge_efficiency, n),
            discharge_efficiency=_as_vector("discharge_efficiency", discharge_efficiency, n),
            initial=initial,
        )
        fleet.validate()
        return fleet

    def validate(self) -> None:
        n = self.capacity.shape[0]
        for name in ("charge_rate", "discharge_rate", "charge_efficiency",
                     "discharge_efficiency", "initial"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} must have shape ({n},)")
        if np.any(self.capacity < 0) or np.any(self.charge_rate < 0) or np.any(self.discharge_rate < 0):
            raise ValueError("capacities and rates must be nonnegative")
        for name in ("charge_efficiency", "discharge_efficiency"):
            eff = getattr(self, name)
            if np.any(eff <= 0) or np.any(eff > 1):
                raise ValueError(f"{name} must be in (0, 1]")
        if np.any(self.initial < 0) or np.any(self.initial > self.capacity + 1e-12):
            raise ValueError("initial level must lie in [0, capacity]")

    @property
    def n(self) -> int:
        return int(self.capacity.shape[0])

    def subset(self, index) -> "BatteryFleet":
        return BatteryFleet(**{name: getattr(self, name)[index] for name in (
            "capacity", "charge_rate", "discharge_rate", "charge_efficiency",
            "discharge_efficiency", "initial")})


@dataclass(frozen=True)
class ProsumerPopulation:
    """
    N prosumers over a horizon of whole days.

    ``load`` and ``pv`` have shape [N, days * steps_per_day]. ``archetype``
    is an optional integer label per prosumer, used only for reporting.
    """

    load: np.ndarray
    pv: np.ndarray
    battery: BatteryFleet
    steps_per_day: int = 48
    archetype: Optional[np.ndarray] = None
    archetype_names: tuple = field(default_factory=tuple)

    def __post_init__(self):
        if self.load.ndim != 2 or self.load.shape != self.pv.shape:
            raise ValueError("load and pv must be [N, H] arrays of the same shape")
        if self.load.shape[0] != self.battery.n:
            raise ValueError("battery fleet size must match the number of prosumers")
        if self.load.shape[1] % self.steps_per_day:
            raise ValueError("the horizon must be a whole number of days")
        if np.any(self.load < 0) or np.any(self.pv < 0):
            raise ValueError("load and pv must be nonnegative")

    @property
    def n(self) -> int:
        return int(self.load.shape[0])

    @property
    def days(self) -> int:
        return int(self.load.shape[1] // self.steps_per_day)

    def day(self, d: int):
        """(load, pv) of day ``d``, each [N, steps_per_day]."""
        if not 0 <= d < self.days:
            raise IndexError(f"day {d} outside [0, {self.days})")
        sl = slice(d * self.steps_per_day, (d + 1) * self.steps_per_day)
        return self.load[:, sl], self.pv[:, sl]

    def subset(self, index) -> "ProsumerPopulation":
        index = np.asarray(index)
        return ProsumerPopulation(
            load=self.load[index], pv=self.pv[index], battery=self.battery.subset(index),
            steps_per_day=self.steps_per_day,
            archetype=None if self.archetype is None else self.archetype[index],
            archetype_names=self.archetype_names,
        )


# ---------------------------------------------------------------- synthetic data

def household_load_shape(steps_per_day: int = 48, morning_hour: float = 7.5,
                         evening_hour: float = 19.0, morning_weight: float = 0.6,
                         evening_weight: float = 1.0, base: float = 0.45) -> np.ndarray:
    """A normalized (mean 1) residential daily load shape with two peaks."""
    hours = (np.arange(steps_per_day) + 0.5) * 24.0 / steps_per_day

    def bump(center, width):
        delta = (hours - center + 12.0) % 24.0 - 12.0
        return np.exp(-0.5 * (delta / width) ** 2)

    shape = base + morning_weight * bump(morning_hour, 1.3) + evening_weight * bump(evening_hour, 2.2)
    return shape / shape.mean()


def solar_shape(steps_per_day: int = 48, sunrise: float = 6.0, sunset: float = 18.5) -> np.ndarray:
    """Clear-sky PV energy per interval for a 1 kWp array (kWh)."""
    hours = (np.arange(steps_per_day) + 0.5) * 24.0 / steps_per_day
    phase = np.clip((hours - sunrise) / (sunset - sunrise), 0.0, 1.0)
    power_kw = np.sin(np.pi * phase) ** 1.5  # kW per kWp
    return power_kw * 24.0 / steps_per_day * 0.85  # derate


def make_synthetic_population(n: int, days: int, seed: int = 0, steps_per_day: int = 48,
                              mean_load_kwh_per_day: float = 12.0,
                              pv_share: float = 0.6, battery_share: float = 0.8,
                              battery_sizes=(5.0, 10.0, 13.5), max_rate_kw: float = 5.0,
                              efficiency: float = 0.95, clearness: Optional[np.ndarray] = None,
                              efficiency_spread: float = 0.0, load_noise: float = 0.15,
                              daily_noise: float = 0.12,
                              ) -> ProsumerPopulation:
    """
    Heterogeneous synthetic prosumers.

    Each household has its own consumption scale (lognormal), peak timing
    and daily noise. A ``pv_share`` fraction has rooftop PV of 3-8 kWp and a
    ``battery_share`` fraction has a battery drawn from ``battery_sizes``
    with a C/2 power limit capped at ``max_rate_kw``. Days share a
    clearness index (weather) so PV is correlated across households.

    Misspecification knobs (for testing what an ISO can learn):
    ``battery_sizes=None`` draws continuous sizes in [4, 15] kWh instead of
    catalog products, and ``efficiency_spread`` draws each battery's
    one-way efficiency uniformly in ``efficiency +- efficiency_spread``.
    ``load_noise`` and ``daily_noise`` are the lognormal sigmas of the
    per-interval and per-day consumption noise (predictability of load).
    """
    rng = np.random.default_rng(seed)
    hours_per_step = 24.0 / steps_per_day

    scale = mean_load_kwh_per_day / steps_per_day * rng.lognormal(0.0, 0.35, n)
    morning = rng.normal(7.5, 0.7, n)
    evening = rng.normal(19.0, 1.0, n)
    morning_weight = rng.uniform(0.3, 0.9, n)
    load = np.empty((n, days * steps_per_day))
    for i in range(n):
        shape = household_load_shape(steps_per_day, morning[i], evening[i], morning_weight[i])
        daily_level = rng.lognormal(0.0, daily_noise, days)
        noise = rng.lognormal(0.0, load_noise, (days, steps_per_day))
        load[i] = (scale[i] * shape[None, :] * daily_level[:, None] * noise).ravel()

    if clearness is None:
        clearness = np.clip(rng.beta(5.0, 1.5, days), 0.05, 1.0)
    clearness = np.asarray(clearness, dtype=float)
    if clearness.shape != (days,):
        raise ValueError("clearness must have one value per day")
    has_pv = rng.random(n) < pv_share
    kwp = np.where(has_pv, rng.uniform(3.0, 8.0, n), 0.0)
    clear = solar_shape(steps_per_day)
    pv_noise = rng.lognormal(0.0, 0.05, (n, days, steps_per_day))
    pv = (kwp[:, None, None] * clearness[None, :, None] * clear[None, None, :] * pv_noise)
    pv = pv.reshape(n, days * steps_per_day)

    has_battery = rng.random(n) < battery_share
    if battery_sizes is None:
        sizes = rng.uniform(4.0, 15.0, n)
    else:
        sizes = rng.choice(np.asarray(battery_sizes, dtype=float), n)
    capacity = np.where(has_battery, sizes, 0.0)
    rate = np.minimum(capacity / 2.0, max_rate_kw) * hours_per_step  # kWh per interval
    eff = np.clip(efficiency + efficiency_spread * rng.uniform(-1.0, 1.0, n), 0.5, 1.0)
    battery = BatteryFleet.build(capacity, rate, rate, eff, eff, 0.5 * capacity)

    archetype = has_pv.astype(int) + 2 * has_battery.astype(int)
    names = ("load-only", "pv-only", "battery-only", "pv+battery")
    return ProsumerPopulation(load=load, pv=pv, battery=battery, steps_per_day=steps_per_day,
                              archetype=archetype, archetype_names=names)
