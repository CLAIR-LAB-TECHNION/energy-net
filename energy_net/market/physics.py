"""
Vectorized battery physics for N prosumers.

``step`` is the array version of ``prosumer_transition`` (the scalar
reference in ``grid_entities.prosumer``): with ``self_balance=True`` it
reproduces it, including the automatic self-consumption of the residual
``generation - load`` and the per-direction rate budget. With
``self_balance=False`` the command is the battery's whole grid-side
energy, which is how the market's response models express schedules.
"""

from dataclasses import dataclass

import numpy as np

from energy_net.market.population import BatteryFleet


@dataclass(frozen=True)
class StepOutcome:
    level: np.ndarray      # [N] storage after the interval
    applied: np.ndarray    # [N] grid-side energy moved by the command
    net: np.ndarray        # [N] grid exchange (positive = import)
    losses: np.ndarray     # [N]


def _move(level, amount, fleet: BatteryFleet, rate_c, rate_d):
    """Apply a grid-side request (positive charges); returns new level."""
    charge = np.minimum(np.maximum(amount, 0.0), rate_c)
    discharge = np.minimum(np.maximum(-amount, 0.0), rate_d)
    up = np.minimum(level + charge * fleet.charge_efficiency, fleet.capacity)
    down = np.maximum(level - discharge / fleet.discharge_efficiency, 0.0)
    return np.where(amount > 0, up, np.where(amount < 0, down, level))


def step(level: np.ndarray, command: np.ndarray, load: np.ndarray, pv: np.ndarray,
         fleet: BatteryFleet, self_balance: bool = False) -> StepOutcome:
    """One interval for every prosumer; all arguments are [N] arrays."""
    level = np.asarray(level, dtype=float)
    command = np.asarray(command, dtype=float)
    if not np.all(np.isfinite(command)):
        raise ValueError("battery commands must be finite")
    eta_c, eta_d = fleet.charge_efficiency, fleet.discharge_efficiency

    after = _move(level, command, fleet, fleet.charge_rate, fleet.discharge_rate)
    stored = after - level
    applied = np.where(stored > 0, stored / eta_c, stored * eta_d)

    final = after
    surplus_to_storage = np.zeros_like(level)
    battery_to_load = np.zeros_like(level)
    if self_balance:
        budget_c = fleet.charge_rate - np.maximum(applied, 0.0)
        budget_d = fleet.discharge_rate - np.maximum(-applied, 0.0)
        diff = pv - load
        cap_c = np.minimum(budget_c, (fleet.capacity - after) / eta_c)
        cap_d = np.minimum(budget_d, after * eta_d)
        to_store = np.where((diff > 0) & (cap_c > 0), np.minimum(cap_c, diff), 0.0)
        from_store = np.where((diff < 0) & (cap_d > 0), np.minimum(cap_d, -diff), 0.0)
        final = np.where(to_store > 0, _move(after, to_store, fleet, np.inf, np.inf),
                         np.where(from_store > 0, _move(after, -from_store, fleet, np.inf, np.inf),
                                  after))
        surplus_to_storage = to_store
        battery_to_load = np.maximum(level + stored - final, 0.0) * eta_d
        uncovered = np.maximum(load - pv - battery_to_load, 0.0)
        exported = np.where(diff > 0, np.maximum(diff - surplus_to_storage, 0.0), 0.0)
        net = applied + uncovered - exported
    else:
        net = load - pv + applied

    charged = np.maximum(applied, 0.0) + surplus_to_storage
    delivered = np.maximum(-applied, 0.0) + battery_to_load
    losses = charged * (1.0 - eta_c) + delivered * (1.0 / eta_d - 1.0)
    return StepOutcome(level=final, applied=applied, net=net, losses=losses)


def simulate(commands: np.ndarray, load: np.ndarray, pv: np.ndarray, fleet: BatteryFleet,
             initial=None, self_balance: bool = False):
    """
    Roll ``commands`` [N, T] forward. Returns (net [N, T], soc [N, T + 1]).
    Infeasible commands are clipped by the physics, as in the real battery.
    """
    n, t_steps = commands.shape
    soc = np.empty((n, t_steps + 1))
    soc[:, 0] = fleet.initial if initial is None else initial
    net = np.empty((n, t_steps))
    for t in range(t_steps):
        out = step(soc[:, t], commands[:, t], load[:, t], pv[:, t], fleet, self_balance)
        soc[:, t + 1] = out.level
        net[:, t] = out.net
    return net, soc
