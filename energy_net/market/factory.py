"""Builders for synthetic markets used by tests and experiments."""

from typing import Optional

import numpy as np

from energy_net.market.generation import GenerationFleet, GeneratorUnit
from energy_net.market.market import Market
from energy_net.market.population import (
    household_load_shape,
    make_synthetic_population,
    solar_shape,
)


def make_synthetic_market(n_prosumers: int = 40, days: int = 14, seed: int = 0,
                          prosumer_energy_share: float = 0.3, reserve_margin: float = 1.1,
                          utility_solar_share: float = 0.35, voll: float = 10.0,
                          degradation_cost: float = 0.01,
                          outage_scale: float = 1.0, units_per_class: int = 3,
                          **population_kwargs) -> Market:
    """
    A small, self-contained system.

    The prosumers supply ``prosumer_energy_share`` of total household energy;
    the rest is inflexible ``base_load`` shaped like an average household.
    Thermal capacity is ``reserve_margin`` times the mean daily peak of
    demand without batteries, split into a merit order (baseload, two
    CCGTs, a peaker) with forced-outage rates scaled by ``outage_scale``.
    Utility solar (zero marginal cost) follows the same daily weather as
    rooftop PV.
    """
    rng = np.random.default_rng([seed, 7])
    clearness = np.clip(rng.beta(5.0, 1.5, days), 0.05, 1.0)
    population = make_synthetic_population(n_prosumers, days, seed=seed, clearness=clearness,
                                           **population_kwargs)
    base_load, fleet = synthetic_system(
        population.load.sum() / days, (population.load - population.pv).sum(axis=0), clearness,
        rng, prosumer_energy_share, reserve_margin, utility_solar_share, voll, outage_scale,
        units_per_class)
    return Market(population=population, base_load=base_load, fleet=fleet,
                  degradation_cost=degradation_cost)


def synthetic_system(prosumer_energy: float, prosumer_net: np.ndarray, clearness: np.ndarray, rng,
                     prosumer_energy_share: float = 0.3, reserve_margin: float = 1.1,
                     utility_solar_share: float = 0.35, voll: float = 10.0,
                     outage_scale: float = 1.0, units_per_class: int = 3):
    """(base load, fleet) around prosumers of whom only totals are needed: their energy per
    day (kWh) and their total net load [H]. Large populations never have to be in memory."""
    days = clearness.size
    t = prosumer_net.size // days
    other_energy = prosumer_energy * (1.0 - prosumer_energy_share) / prosumer_energy_share
    shape = household_load_shape(t)
    level = rng.lognormal(0.0, 0.05, days)
    noise = rng.lognormal(0.0, 0.03, (days, t))
    base_load = (other_energy / t * shape[None, :] * level[:, None] * noise).ravel()

    demand = base_load + prosumer_net
    peak = demand.reshape(days, t).max(axis=1).mean()
    thermal = reserve_margin * peak
    clear = solar_shape(t)
    solar_profile = (clear / clear.max())[None, :] * clearness[:, None]
    classes = [  # (name, share of thermal capacity, marginal cost, outage rate)
        ("baseload", 0.45, 0.12, 0.04),
        ("ccgt_a", 0.22, 0.25, 0.05),
        ("ccgt_b", 0.20, 0.32, 0.05),
        ("peaker", 0.13, 0.90, 0.08),
    ]
    units = [GeneratorUnit("utility_solar", utility_solar_share * peak, 0.0, 0.0,
                           solar_profile.ravel())]
    for name, share, cost, outage in classes:
        for j in range(units_per_class):
            units.append(GeneratorUnit(f"{name}_{j}", share * thermal / units_per_class, cost,
                                       min(outage * outage_scale, 0.95)))
    return base_load, GenerationFleet(units, voll=voll)
