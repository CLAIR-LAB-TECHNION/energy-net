"""
The (proximal) social problem for general prosumers:

    min_q  G(B + sum_i q_i) + sum_i f_i(q_i) + sum_i c_i/2 ||q_i - y_i||^2
                                             + sum_C c_C/2 ||sum_{i in C} q_i - Y_C||^2

G is the outside cost of the aggregate:
  * ``Dispatch``: the ISO's expected merit-order cost plus VoLL x unserved energy over
    capacity scenarios (a polyhedral convex function; the value of an LP);
  * ``NetBilling``: a community settling its net position M with the grid at a buy
    price above the sell price, G(M) = buy' M^+ - sell' M^- (polyhedral convex).

With all curvatures 0 it is the planner. The derivative of the optimal value with
respect to the base load is the equilibrium price lambda (a subgradient of G at the
optimal aggregate): posting it with curvature c_i and reference y_i reproduces each
q_i (THEORY.md, Theorem 3(c) of the proposal).
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from energy_net.market.generation import economic_dispatch

from .devices import Prosumer, add_prosumer, private_cost
from .qp import QP


@dataclass
class Dispatch:
    capacity: np.ndarray        # [S, U, T] kWh per interval
    costs: np.ndarray           # [U] cu/kWh
    voll: float                 # cu/kWh
    base: np.ndarray            # [T] inflexible load outside the prosumers, kWh
    weights: Optional[np.ndarray] = None

    def __post_init__(self):
        self.capacity = np.asarray(self.capacity, float)
        self.costs = np.asarray(self.costs, float)
        # merge units with equal cost (same LP value, fewer variables)
        levels = np.unique(self.costs)
        if levels.size < self.costs.size:
            self.capacity = np.stack([self.capacity[:, self.costs == c, :].sum(axis=1)
                                      for c in levels], axis=1)
            self.costs = levels
        s = self.capacity.shape[0]
        self.weights = (np.full(s, 1.0 / s) if self.weights is None
                        else np.asarray(self.weights, float))

    def cost(self, prosumer_total: np.ndarray) -> float:
        d = economic_dispatch(self.base + prosumer_total, self.capacity, self.costs, self.voll)
        return float(self.weights @ (d.generation_cost + self.voll * d.shed).sum(axis=1))

    def price(self, prosumer_total: np.ndarray) -> np.ndarray:
        """A subgradient of G (the expected merit-order price)."""
        d = economic_dispatch(self.base + prosumer_total, self.capacity, self.costs, self.voll)
        return self.weights @ d.marginal_price

    def eue(self, prosumer_total: np.ndarray) -> float:
        d = economic_dispatch(self.base + prosumer_total, self.capacity, self.costs, self.voll)
        return float(self.weights @ d.shed.sum(axis=1))

    def add(self, qp: QP, total_terms) -> None:
        s_count, u_count, t = self.capacity.shape
        for s in range(s_count):
            gens = [qp.var(t, 0.0, self.capacity[s, u]) for u in range(u_count)]
            shed = qp.var(t, 0.0)
            spill = qp.var(t, 0.0)
            for u, g in enumerate(gens):
                qp.linear(g, self.weights[s] * self.costs[u])
            qp.linear(shed, self.weights[s] * self.voll)
            terms = [(g, 1.0) for g in gens] + [(shed, 1.0), (spill, -1.0)]
            terms += [(idx, -1.0) for idx in total_terms]
            qp.eq(terms, self.base, name="balance")


@dataclass
class NetBilling:
    buy: np.ndarray             # [T] cu/kWh
    sell: np.ndarray            # [T] cu/kWh, sell <= buy
    base: Optional[np.ndarray] = None   # [T] kWh

    def __post_init__(self):
        self.buy = np.asarray(self.buy, float)
        self.sell = np.asarray(self.sell, float)
        self.base = np.zeros_like(self.buy) if self.base is None else np.asarray(self.base, float)
        if np.any(self.sell > self.buy + 1e-12):
            raise ValueError("net billing needs sell <= buy")

    def cost(self, prosumer_total: np.ndarray) -> float:
        m = self.base + prosumer_total
        return float(self.buy @ np.clip(m, 0, None) - self.sell @ np.clip(-m, 0, None))

    def price(self, prosumer_total: np.ndarray) -> np.ndarray:
        """A subgradient; at M_t = 0 any value in [sell_t, buy_t] is one (this returns buy_t)."""
        m = self.base + prosumer_total
        return np.where(m < 0, self.sell, self.buy)

    def eue(self, prosumer_total: np.ndarray) -> float:
        return 0.0

    def add(self, qp: QP, total_terms) -> None:
        t = self.buy.size
        imp = qp.var(t, 0.0)
        exp = qp.var(t, 0.0)
        qp.linear(imp, self.buy)
        qp.linear(exp, -self.sell)
        terms = [(imp, 1.0), (exp, -1.0)] + [(idx, -1.0) for idx in total_terms]
        qp.eq(terms, self.base, name="balance")


@dataclass
class SocialSolution:
    q: np.ndarray           # [N, T]
    price: np.ndarray       # [T] equilibrium price (d optimum / d base load)
    outside: float          # G at the solution
    private: np.ndarray     # [N] f_i(q_i)
    eue: float

    @property
    def social_cost(self) -> float:
        return self.outside + float(self.private.sum())

    @property
    def total(self) -> np.ndarray:
        return self.q.sum(axis=0)


def solve_social(prosumers: Sequence[Prosumer], outside, curvature=0.0,
                 reference: Optional[np.ndarray] = None, groups: Sequence = (),
                 group_curvature=0.0, group_reference: Optional[np.ndarray] = None
                 ) -> SocialSolution:
    """Solve the proximal social QP.

    ``curvature`` is a scalar or [N]; ``reference`` [N, T] (default 0). ``groups`` is a
    list of index lists (communities); ``group_curvature`` a scalar or [len(groups)] and
    ``group_reference`` [len(groups), T] put a proximal term on each group's net position.
    """
    n = len(prosumers)
    t = prosumers[0].t_steps
    curv = np.broadcast_to(np.asarray(curvature, float), (n,))
    ref = np.zeros((n, t)) if reference is None else np.asarray(reference, float)
    qp = QP()
    handles = [add_prosumer(qp, p) for p in prosumers]
    for i, h in enumerate(handles):
        if curv[i] > 0:
            qp.square(h.q, curv[i], ref[i])
    if len(groups):
        g_curv = np.broadcast_to(np.asarray(group_curvature, float), (len(groups),))
        g_ref = (np.zeros((len(groups), t)) if group_reference is None
                 else np.asarray(group_reference, float))
        for g, members in enumerate(groups):
            if g_curv[g] > 0:
                m = qp.var(t)
                qp.eq([(m, 1.0)] + [(handles[i].q, -1.0) for i in members], 0.0)
                qp.square(m, g_curv[g], g_ref[g])
    outside.add(qp, [h.q for h in handles])
    sol = qp.solve()
    q = np.stack([sol.x[h.q] for h in handles])
    price = np.atleast_2d(sol.sensitivity["balance"]).sum(axis=0)
    total = q.sum(axis=0)
    private = np.array([private_cost(p, h, sol.x) for p, h in zip(prosumers, handles)])
    return SocialSolution(q=q, price=price, outside=outside.cost(total), private=private,
                          eue=outside.eue(total))
