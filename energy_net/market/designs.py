"""
ISO tariff designs: functions that build ``PersonalTariffs``.

* ``flat`` / ``time_of_use``: uniform, not adapted to the day.
* ``uniform_marginal_cost``: the price that supports the first-best
  (planner duals), posted to everyone.
* ``uniform_quadratic``: the same plus a uniform curvature on net
  exchange (the "quadratic pricing" of the original Energy-Net paper).
* ``staggered_groups``: K groups get the marginal-cost price plus a small
  group-specific tilt inside every price plateau, so different groups
  prefer different intervals among those that are equally good.
* ``personal_reference``: a uniform marginal price plus a personal
  quadratic charge for deviating from a personal reference schedule,
  bill_i = sum_t lambda_t q + c/2 (q - q_ref_i)^2. It is posted as
  buy_i = sell_i = lambda - c q_ref_i with curvature c and a fixed charge
  c/2 ||q_ref_i||^2, so a prosumer that follows its reference pays exactly
  the marginal-cost bill lambda . q_ref_i.
"""

from typing import Optional

import numpy as np

from energy_net.market.population import BatteryFleet
from energy_net.market.pricing import PersonalTariffs


def flat(n: int, steps: int, price: float, adder: float = 0.0) -> PersonalTariffs:
    curve = np.full(steps, float(price))
    return PersonalTariffs.uniform(curve + adder, curve, n)


def time_of_use(n: int, steps_per_day: int = 48, off_peak: float = 0.15, shoulder: float = 0.30,
                peak: float = 0.80, peak_hours=(17.0, 23.0), off_peak_hours=(23.0, 7.0),
                adder: float = 0.0) -> PersonalTariffs:
    """A three-level TOU tariff (Israel's "Taoz" has the same structure)."""
    hours = np.arange(steps_per_day) * 24.0 / steps_per_day
    curve = np.full(steps_per_day, shoulder)
    in_peak = (hours >= peak_hours[0]) & (hours < peak_hours[1])
    start, end = off_peak_hours
    in_off = (hours >= start) | (hours < end) if start > end else (hours >= start) & (hours < end)
    curve[in_off] = off_peak
    curve[in_peak] = peak
    return PersonalTariffs.uniform(curve + adder, curve, n)


def uniform_marginal_cost(n: int, marginal_cost, adder: float = 0.0,
                          cap: Optional[float] = None) -> PersonalTariffs:
    curve = np.asarray(marginal_cost, dtype=float)
    if cap is not None:
        curve = np.minimum(curve, cap)
    return PersonalTariffs.uniform(curve + adder, curve, n)


def uniform_quadratic(n: int, marginal_cost, curvature: float, adder: float = 0.0,
                      cap: Optional[float] = None) -> PersonalTariffs:
    curve = np.asarray(marginal_cost, dtype=float)
    if cap is not None:
        curve = np.minimum(curve, cap)
    return PersonalTariffs.uniform(curve + adder, curve, n, quadratic=curvature)


def plateaus(curve, tolerance: float = 1e-6):
    """Maximal runs of (numerically) equal consecutive values: [(start, stop), ...]."""
    curve = np.asarray(curve, dtype=float)
    runs, start = [], 0
    for t in range(1, curve.shape[0] + 1):
        if t == curve.shape[0] or abs(curve[t] - curve[start]) > tolerance:
            runs.append((start, t))
            start = t
    return runs


def balanced_assignment(battery: BatteryFleet, k: int) -> np.ndarray:
    """Groups of similar total charge rate: deal prosumers by descending rate."""
    order = np.argsort(-battery.charge_rate, kind="stable")
    assignment = np.empty(battery.n, dtype=int)
    snake = np.concatenate([np.arange(k), np.arange(k)[::-1]])
    assignment[order] = snake[np.arange(battery.n) % (2 * k)]
    return assignment


def staggered_tilts(marginal_cost, k: int, tilt: float) -> np.ndarray:
    """[K, T] group tilts: inside each plateau, group g prefers the slots
    starting at the fraction g / K of the plateau (cyclic order)."""
    curve = np.asarray(marginal_cost, dtype=float)
    tilts = np.zeros((k, curve.shape[0]))
    for start, stop in plateaus(curve):
        length = stop - start
        position = np.arange(length)
        for g in range(k):
            shifted = (position - g * length / k) % length
            tilts[g, start:stop] = tilt * shifted / max(length, 1)
    return tilts


def staggered_groups(marginal_cost, k: int, assignment, tilt: Optional[float] = None,
                     adder: float = 0.0, cap: Optional[float] = None,
                     round_trip_cost: float = 0.02) -> PersonalTariffs:
    """
    K tariff groups that differ only by small within-plateau tilts.

    The tilt must stay inside the batteries' *no-arbitrage band*: a price
    difference larger than the round-trip cost of cycling (wear plus
    losses) makes prosumers arbitrage the tilt itself instead of only
    choosing *where* to do the charging they need anyway. By default the
    tilt is half of ``round_trip_cost``, and at most a quarter of the
    smallest gap between price levels (so plateaus are never reordered).
    """
    curve = np.asarray(marginal_cost, dtype=float)
    if cap is not None:
        curve = np.minimum(curve, cap)
    if tilt is None:
        levels = np.unique(np.round(curve, 6))
        gap = np.diff(levels).min() if levels.size > 1 else np.inf
        tilt = min(0.5 * round_trip_cost, 0.25 * gap)
    tilts = staggered_tilts(curve, k, tilt)
    buy = curve[None, :] + tilts
    return PersonalTariffs.grouped(buy + adder, buy, assignment)


def personal_reference(marginal_cost, reference_net, curvature,
                       cap: Optional[float] = None) -> PersonalTariffs:
    """
    Uniform price lambda plus a personal deviation charge around ``reference_net`` [N, T]:
    bill_i = lambda . q_i + c_i / 2 * ||q_i - reference_i||^2.

    ``curvature`` is a scalar or an [N] vector (e.g. zero for prosumers
    without flexibility, who then simply pay lambda).
    """
    curve = np.asarray(marginal_cost, dtype=float)
    if cap is not None:
        curve = np.minimum(curve, cap)
    reference_net = np.asarray(reference_net, dtype=float)
    curvature = np.broadcast_to(np.asarray(curvature, dtype=float), (reference_net.shape[0],))
    linear = curve[None, :] - curvature[:, None] * reference_net
    fixed = 0.5 * curvature * (reference_net ** 2).sum(axis=1)
    return PersonalTariffs.individual(linear, linear, curvature, fixed)


def cluster_assignment(features, k: int, seed: int = 0, iterations: int = 50) -> np.ndarray:
    """K-means labels of the rows of ``features`` (e.g. reference schedules or usage vectors)."""
    features = np.asarray(features, dtype=float)
    n = features.shape[0]
    k = min(k, n)
    if k == n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    # k-means++ initialization
    centers = [features[rng.integers(n)]]
    for _ in range(1, k):
        dist = np.min([((features - c) ** 2).sum(axis=1) for c in centers], axis=0)
        probs = dist / dist.sum() if dist.sum() > 0 else np.full(n, 1.0 / n)
        centers.append(features[rng.choice(n, p=probs)])
    centers = np.array(centers)
    labels = np.zeros(n, dtype=int)
    for _ in range(iterations):
        new = ((features[:, None, :] - centers[None]) ** 2).sum(axis=2).argmin(axis=1)
        if np.array_equal(new, labels) and _ > 0:
            break
        labels = new
        for g in range(k):
            if np.any(labels == g):
                centers[g] = features[labels == g].mean(axis=0)
    return labels


def group_reference(marginal_cost, reference_net, assignment, curvature: float,
                    cap: Optional[float] = None) -> PersonalTariffs:
    """
    Class tariffs: members of group g share the reference schedule
    mean_{i in g} q_ref_i. K = 1 is a uniform design (it needs only the
    aggregate reference); K = N is ``personal_reference``.
    """
    reference_net = np.asarray(reference_net, dtype=float)
    assignment = np.asarray(assignment, dtype=int)
    shared = np.empty_like(reference_net)
    for g in np.unique(assignment):
        members = assignment == g
        shared[members] = reference_net[members].mean(axis=0)
    tariffs = personal_reference(marginal_cost, shared, curvature, cap)
    return PersonalTariffs(tariffs.buy, tariffs.sell, tariffs.quadratic, assignment.copy(),
                           tariffs.fixed)
