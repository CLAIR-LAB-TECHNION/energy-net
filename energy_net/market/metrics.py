"""
Grid-level metrics: efficiency, reliability, risk and distribution.

* Efficiency: system cost = E[generation cost] + VoLL * EUE + battery wear
  (= -social welfare while household load is inelastic; bills are transfers).
* Reliability: EUE (expected unserved energy), LOLP (share of
  scenario-intervals with shedding), LOLE (expected hours with shedding).
* Risk: CVaR_alpha of daily unserved energy.
* Operation: peak and peak-to-average ratio of aggregate net demand.
* Distribution: effective price per imported kWh (Jain index), bill
  changes against a reference design, ISO surplus.
"""

from typing import Dict, Optional

import numpy as np

SHED_TOLERANCE = 1e-6


def cvar(values, alpha: float, weights=None) -> float:
    """Expected value of the worst (1 - alpha) tail of ``values``."""
    values = np.asarray(values, dtype=float)
    if weights is None:
        weights = np.full(values.shape, 1.0 / values.size)
    weights = np.asarray(weights, dtype=float) / np.sum(weights)
    order = np.argsort(values)[::-1]
    tail = 1.0 - alpha
    if tail <= 0:
        return float(values.max())
    acc, total = 0.0, 0.0
    for idx in order:
        take = min(weights[idx], tail - acc)
        if take <= 0:
            break
        total += take * values[idx]
        acc += take
    return float(total / tail)


def jain(values) -> float:
    """Jain's fairness index of nonnegative values (1 = all equal)."""
    values = np.asarray(values, dtype=float)
    if np.any(values < 0):
        raise ValueError("Jain's index needs nonnegative values")
    denom = values.size * np.sum(values ** 2)
    return float(np.sum(values) ** 2 / denom) if denom > 0 else 1.0


def gini(values) -> float:
    """Gini coefficient of nonnegative values (0 = all equal)."""
    values = np.sort(np.asarray(values, dtype=float))
    if np.any(values < 0):
        raise ValueError("Gini needs nonnegative values")
    if values.sum() == 0:
        return 0.0
    n = values.size
    ranks = np.arange(1, n + 1)
    return float(np.sum((2 * ranks - n - 1) * values) / (n * values.sum()))


def effective_import_price(outcome) -> np.ndarray:
    """[N] average buy price paid per imported kWh (NaN if nothing imported)."""
    imports = np.maximum(outcome.response.net, 0.0)
    paid = (outcome.tariffs.buy * imports).sum(axis=1)
    volume = imports.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(volume > 1e-9, paid / volume, np.nan)


def summarize(outcome, alpha: float = 0.95, steps_per_hour: float = 2.0,
              reference_bills: Optional[np.ndarray] = None) -> Dict[str, float]:
    """One dictionary of scalar metrics for a ``DayOutcome``."""
    dispatch = outcome.dispatch
    aggregate = outcome.aggregate
    daily_shed = outcome.daily_shed
    shed_any = dispatch.shed > SHED_TOLERANCE
    metrics = {
        "system_cost": outcome.system_cost,
        "generation_cost": outcome.generation_cost,
        "wear_cost": outcome.wear_cost,
        "eue": outcome.eue,
        "lolp": float(shed_any.mean()),
        "lole_hours": float(shed_any.sum(axis=1).mean() / steps_per_hour),
        "cvar_shed": cvar(daily_shed, alpha),
        "peak": float(aggregate.max()),
        "par": float(aggregate.max() / max(aggregate.mean(), 1e-12)),
        "battery_throughput": float(outcome.response.charge.sum() + outcome.response.discharge.sum()),
    }
    if outcome.tariffs is not None:
        bills = outcome.bills
        price = np.minimum(dispatch.marginal_price, outcome.max_unit_cost)
        prosumer_value = (price * outcome.response.net.sum(axis=0)[None, :]).sum(axis=1).mean()
        effective = effective_import_price(outcome)
        effective = effective[np.isfinite(effective)]
        metrics.update({
            "total_bills": float(bills.sum()),
            "iso_surplus": float(bills.sum() - prosumer_value),
            "price_spread": outcome.tariffs.price_spread(),
            "granularity": float(outcome.tariffs.granularity),
            "jain_effective_price": (jain(effective) if effective.size and np.all(effective >= 0)
                                     else float("nan")),
            "mean_bill": float(bills.mean()),
        })
        if reference_bills is not None:
            change = bills - np.asarray(reference_bills, dtype=float)
            metrics.update({
                "mean_bill_change": float(change.mean()),
                "max_bill_increase": float(change.max()),
                "share_worse_off": float(np.mean(change > 1e-6)),
            })
    return metrics


def value_capture(cost: float, cost_passive: float, cost_optimal: float) -> float:
    """Share of the planner's flexibility value that a design achieves."""
    gain = cost_passive - cost_optimal
    return float((cost_passive - cost) / gain) if gain > 1e-12 else float("nan")
