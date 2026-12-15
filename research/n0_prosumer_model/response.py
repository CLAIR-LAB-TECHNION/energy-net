"""
Tariffs and exact best responses of general prosumers.

    bill(q) = sum_t buy_t q_t^+ - sell_t q_t^- + c/2 ||q - ref||^2 + fixed

With buy = sell the bill is smooth and the marginal price is
pi(q) = buy + c (q - ref). With buy > sell (net billing) it is kinked at q_t = 0.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .devices import Prosumer, add_prosumer, private_cost
from .qp import QP


@dataclass
class Tariff:
    buy: np.ndarray                      # [T] cu/kWh
    sell: Optional[np.ndarray] = None    # [T] cu/kWh (default: = buy)
    curvature: float = 0.0               # cu/kWh^2
    reference: Optional[np.ndarray] = None   # [T] kWh (default: 0)
    fixed: float = 0.0                   # cu

    def __post_init__(self):
        self.buy = np.asarray(self.buy, float)
        self.sell = self.buy.copy() if self.sell is None else np.asarray(self.sell, float)
        self.reference = (np.zeros_like(self.buy) if self.reference is None
                          else np.asarray(self.reference, float))
        if np.any(self.sell > self.buy + 1e-12):
            raise ValueError("sell price above buy price makes the bill non-convex")
        if self.curvature < 0:
            raise ValueError("curvature must be nonnegative")

    @property
    def smooth(self) -> bool:
        return bool(np.allclose(self.buy, self.sell))

    def energy_bill(self, q) -> float:
        q = np.asarray(q, float)
        return float(self.buy @ np.clip(q, 0, None) - self.sell @ np.clip(-q, 0, None)
                     + 0.5 * self.curvature * ((q - self.reference) ** 2).sum())

    def bill(self, q) -> float:
        return self.energy_bill(q) + self.fixed

    def marginal(self, q) -> np.ndarray:
        """pi(q) = grad bill(q); needs a smooth tariff (buy = sell)."""
        if not self.smooth:
            raise ValueError("the marginal price is set-valued at q_t = 0 under net billing")
        return self.buy + self.curvature * (np.asarray(q, float) - self.reference)


def add_bill(qp: QP, q_idx: np.ndarray, tariff: Tariff) -> None:
    """Add the energy part of ``tariff`` on variables ``q_idx`` to the objective."""
    if tariff.smooth:
        qp.linear(q_idx, tariff.buy)
    else:
        t = q_idx.size
        imp = qp.var(t, 0.0)
        exp = qp.var(t, 0.0)
        qp.eq([(q_idx, 1.0), (imp, -1.0), (exp, 1.0)], 0.0)
        qp.linear(imp, tariff.buy)
        qp.linear(exp, -tariff.sell)
    if tariff.curvature > 0:
        qp.square(q_idx, tariff.curvature, tariff.reference)


@dataclass
class Reply:
    q: np.ndarray           # [T] net position
    private: float          # f(q), cu
    bill: float             # cu (with the fixed charge)
    plan: dict = field(default_factory=dict)

    @property
    def total(self) -> float:
        return self.private + self.bill


def best_response(p: Prosumer, tariff: Tariff) -> Reply:
    qp = QP()
    h = add_prosumer(qp, p)
    add_bill(qp, h.q, tariff)
    sol = qp.solve()
    q = sol.x[h.q]
    plan = {name: sol.x[getattr(h, name)] for name in
            ("up", "down", "level", "curt", "charge", "discharge", "soc", "gen")}
    return Reply(q=q, private=private_cost(p, h, sol.x), bill=tariff.bill(q), plan=plan)


def position_cost(p: Prosumer, q: np.ndarray) -> float:
    """f(q): the least private cost of reaching net position q (inf if unreachable)."""
    qp = QP()
    h = add_prosumer(qp, p)
    qp.eq([(h.q, 1.0)], np.asarray(q, float))
    try:
        sol = qp.solve()
    except RuntimeError:
        return float("inf")
    return private_cost(p, h, sol.x)
