"""
D3: the ISO learns prosumer models from smart-meter usage vectors.

The ISO observes, per prosumer and past day, only the net grid exchange
q_i (the usage vector), the tariff it posted, and public weather (the
day's clearness forecast). It never sees load, PV or battery parameters.

Two learned components make up a structural prosumer model:

* Net-load model n_i(t | clearness): a per-prosumer, per-interval ridge
  regression on [1, clearness], fitted on days with flat tariffs (under a
  flat symmetric tariff with battery wear a rational battery is idle, so
  q_i = n_i: Proposition D3.1 in THEORY.md).
* Battery model: inverse optimization over a product catalog. For each
  candidate battery, simulate the rational best response to the posted
  dynamic tariffs given the estimated net load, and keep the candidate
  whose simulated usage vectors are closest to the observed ones.

The aggregate-only ISO fits the same two components to the *sum* of usage
vectors, with one representative battery.
"""

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from energy_net.market import BatteryFleet, LPBestResponse, PersonalTariffs


@dataclass(frozen=True)
class NetLoadModel:
    """n_i(t | k) = intercept[i, t] + slope[i, t] * k, for clearness k."""

    intercept: np.ndarray  # [N, T]
    slope: np.ndarray      # [N, T]

    def predict(self, clearness: float) -> np.ndarray:
        return self.intercept + self.slope * clearness

    @property
    def n(self) -> int:
        return int(self.intercept.shape[0])


def fit_net_load(usage: np.ndarray, clearness: np.ndarray, ridge: float = 0.5,
                 pool_slope: float = 0.5) -> NetLoadModel:
    """
    Args:
        usage: [N, D, T] usage vectors from days with flat tariffs.
        clearness: [D] public clearness index of those days.
        ridge: Shrinkage of the slope towards ``pool_slope`` times the
            population's pooled slope (PV shapes are shared by physics).
    """
    usage = np.asarray(usage, dtype=float)
    k = np.asarray(clearness, dtype=float)
    k_mean = k.mean()
    kc = k - k_mean
    y_mean = usage.mean(axis=1)                                   # [N, T]
    cov = np.einsum("ndt,d->nt", usage - y_mean[:, None, :], kc)  # [N, T]
    var = float((kc ** 2).sum())
    pooled = cov.mean(axis=0, keepdims=True) / max(var, 1e-12)
    slope = (cov + ridge * pool_slope * pooled) / (var + ridge)
    intercept = y_mean - slope * k_mean
    return NetLoadModel(intercept=intercept, slope=slope)


@dataclass(frozen=True)
class BatteryCatalog:
    """
    Batteries the ISO considers a prosumer may own (size 0 = no battery).

    The default is a product catalog (a few sizes, one efficiency). Use
    :meth:`continuous` when the true batteries need not be catalog
    products: the fit then searches a size grid and an efficiency grid by
    coordinate descent and refines the size locally.
    """

    sizes: Sequence[float] = (0.0, 5.0, 10.0, 13.5)
    max_rate_kw: float = 5.0
    efficiencies: Sequence[float] = (0.95,)
    steps_per_day: int = 48
    refine_step: float = 0.0  # > 0: local size refinement step after the grid search

    @classmethod
    def continuous(cls, max_size: float = 16.0, step: float = 1.0,
                   efficiencies: Sequence[float] = (0.85, 0.9, 0.95, 1.0),
                   refine_step: float = 0.25, **kwargs) -> "BatteryCatalog":
        sizes = tuple(np.arange(0.0, max_size + 1e-9, step))
        return cls(sizes=sizes, efficiencies=tuple(efficiencies), refine_step=refine_step, **kwargs)

    def fleet(self, sizes, efficiency=None) -> BatteryFleet:
        sizes = np.asarray(sizes, dtype=float)
        eff = np.broadcast_to(np.asarray(self.efficiencies[-1] if efficiency is None else efficiency,
                                         dtype=float), sizes.shape)
        rate = np.minimum(sizes / 2.0, self.max_rate_kw) * 24.0 / self.steps_per_day
        return BatteryFleet.build(sizes, rate, rate, eff, eff, 0.5 * sizes)


def _usage_errors(fleet: BatteryFleet, usage, tariffs, net_load, model) -> np.ndarray:
    """[N] squared distance between simulated and observed usage vectors."""
    err = np.zeros(usage.shape[0])
    for d in range(usage.shape[1]):
        nl = net_load[:, d]
        simulated = model.respond(np.maximum(nl, 0.0), np.maximum(-nl, 0.0), fleet, tariffs[d])
        err += ((simulated.net - usage[:, d]) ** 2).sum(axis=1)
    return err


@dataclass(frozen=True)
class BatteryEstimate:
    sizes: np.ndarray       # [N]
    efficiency: np.ndarray  # [N]
    error: np.ndarray       # [N] residual squared error of the fit

    def fleet(self, catalog: "BatteryCatalog") -> BatteryFleet:
        return catalog.fleet(self.sizes, self.efficiency)


def fit_batteries(usage: np.ndarray, tariffs: Sequence[PersonalTariffs], net_load: np.ndarray,
                  catalog: BatteryCatalog = BatteryCatalog(),
                  degradation_cost: float = 0.01) -> BatteryEstimate:
    """
    Inverse optimization: per prosumer, the battery whose rational best
    response to the posted tariffs (given the estimated net load) is
    closest to the observed usage vectors.

    Args:
        usage: [N, D, T] observed usage vectors on days with dynamic tariffs.
        tariffs: The D tariffs posted on those days.
        net_load: [N, D, T] the ISO's net-load estimates for those days.
    """
    usage = np.asarray(usage, dtype=float)
    n = usage.shape[0]
    model = LPBestResponse(degradation_cost=degradation_cost)
    errors = lambda sizes, eff: _usage_errors(catalog.fleet(sizes, eff), usage, tariffs, net_load, model)

    def best_size(candidates, eff):  # candidates: [C, N]
        errs = np.stack([errors(c, eff) for c in candidates])
        pick = errs.argmin(axis=0)
        return candidates[pick, np.arange(n)], errs[pick, np.arange(n)]

    effs = np.asarray(catalog.efficiencies, dtype=float)
    eff = np.full(n, effs[len(effs) // 2])
    grid = np.repeat(np.asarray(catalog.sizes, dtype=float)[:, None], n, axis=1)
    sizes, err = best_size(grid, eff)
    if len(effs) > 1:
        errs = np.stack([errors(sizes, np.full(n, e)) for e in effs])
        pick = errs.argmin(axis=0)
        eff, err = effs[pick], errs[pick, np.arange(n)]
        sizes, err = best_size(grid, eff)
    if catalog.refine_step > 0:
        offsets = catalog.refine_step * np.arange(-3, 4)
        local = np.clip(sizes[None, :] + offsets[:, None], 0.0, None)
        local[:, sizes == 0] = 0.0  # keep "no battery" decisions
        sizes, err = best_size(local, eff)
    return BatteryEstimate(sizes=sizes, efficiency=eff, error=err)


def representative_battery(estimate: BatteryEstimate, catalog: BatteryCatalog = BatteryCatalog()) -> BatteryFleet:
    """One battery with the summed capacity and rates of an estimate."""
    fleet = estimate.fleet(catalog)
    cap = fleet.capacity.sum()
    eff = float((fleet.capacity * fleet.charge_efficiency).sum() / cap) if cap > 0 else 0.95
    return BatteryFleet.build([cap], [fleet.charge_rate.sum()], [fleet.discharge_rate.sum()],
                              eff, eff, [fleet.initial.sum()])
