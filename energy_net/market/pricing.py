"""
Tariffs that may differ between prosumers.

A prosumer i with net grid exchange q_i(t) (positive = import) pays

    bill_i = fixed_i + sum_t buy_i(t) q_i(t)^+ - sell_i(t) q_i(t)^- + quadratic_i / 2 * q_i(t)^2.

Uniform tariffs are the special case where every row is equal. The
quadratic term is the "curvature" of the original Energy-Net pricing; it
makes a prosumer's best response unique.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class PersonalTariffs:
    buy: np.ndarray          # [N, T]
    sell: np.ndarray         # [N, T]
    quadratic: np.ndarray    # [N]
    groups: Optional[np.ndarray] = None  # [N] integer label of each prosumer's tariff
    fixed: Optional[np.ndarray] = None   # [N] fixed charge (+) or rebate (-) per day

    def __post_init__(self):
        buy = np.asarray(self.buy, dtype=float)
        sell = np.asarray(self.sell, dtype=float)
        if buy.ndim != 2 or buy.shape != sell.shape:
            raise ValueError("buy and sell must be [N, T] arrays of the same shape")
        if not (np.all(np.isfinite(buy)) and np.all(np.isfinite(sell))):
            raise ValueError("tariffs must be finite")
        if np.any(sell > buy + 1e-12):
            raise ValueError("sell tariff must not exceed buy tariff")
        quadratic = np.asarray(self.quadratic, dtype=float)
        if quadratic.shape != (buy.shape[0],) or np.any(quadratic < 0):
            raise ValueError("quadratic must be a nonnegative [N] vector")
        if self.fixed is not None and np.asarray(self.fixed).shape != (buy.shape[0],):
            raise ValueError("fixed must be an [N] vector")

    # ---------------------------------------------------------- constructors
    @classmethod
    def uniform(cls, buy, sell, n: int, quadratic: float = 0.0) -> "PersonalTariffs":
        buy = np.asarray(buy, dtype=float)
        sell = np.asarray(sell, dtype=float)
        return cls(np.tile(buy, (n, 1)), np.tile(sell, (n, 1)), np.full(n, float(quadratic)),
                   np.zeros(n, dtype=int))

    @classmethod
    def grouped(cls, buy, sell, assignment, quadratic=0.0) -> "PersonalTariffs":
        """``buy``/``sell`` are [K, T]; ``assignment`` [N] maps prosumers to rows."""
        buy = np.asarray(buy, dtype=float)
        sell = np.asarray(sell, dtype=float)
        assignment = np.asarray(assignment, dtype=int)
        k = buy.shape[0]
        if assignment.min() < 0 or assignment.max() >= k:
            raise ValueError("assignment refers to a missing tariff row")
        quadratic = np.broadcast_to(np.asarray(quadratic, dtype=float), (k,))
        return cls(buy[assignment], sell[assignment], quadratic[assignment].copy(), assignment.copy())

    @classmethod
    def individual(cls, buy, sell, quadratic=0.0, fixed=None) -> "PersonalTariffs":
        buy = np.asarray(buy, dtype=float)
        n = buy.shape[0]
        return cls(buy, np.asarray(sell, dtype=float),
                   np.broadcast_to(np.asarray(quadratic, dtype=float), (n,)).copy(),
                   np.arange(n), None if fixed is None else np.asarray(fixed, dtype=float))

    # ---------------------------------------------------------- properties
    @property
    def n(self) -> int:
        return int(self.buy.shape[0])

    @property
    def steps(self) -> int:
        return int(self.buy.shape[1])

    @property
    def granularity(self) -> int:
        """Number of distinct tariffs (1 = uniform)."""
        rows = np.concatenate([self.buy, self.sell, self.quadratic[:, None]], axis=1)
        return int(np.unique(np.round(rows, 12), axis=0).shape[0])

    def bills(self, net: np.ndarray) -> np.ndarray:
        """[N] money paid by each prosumer for net exchange ``net`` [N, T]."""
        net = np.asarray(net, dtype=float)
        if net.shape != self.buy.shape:
            raise ValueError("net exchange must match the tariff shape")
        energy = self.buy * np.maximum(net, 0.0) - self.sell * np.maximum(-net, 0.0)
        bills = energy.sum(axis=1) + 0.5 * self.quadratic * (net ** 2).sum(axis=1)
        return bills if self.fixed is None else bills + self.fixed

    def price_spread(self) -> float:
        """Largest gap between two prosumers' buy prices in the same interval."""
        return float((self.buy.max(axis=0) - self.buy.min(axis=0)).max())
