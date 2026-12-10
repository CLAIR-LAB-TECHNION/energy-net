"""
The multi-prosumer market: population + other load + generation fleet.

``Market.evaluate`` runs one day of the day-ahead cycle:

1. The ISO posts (possibly personal) tariffs.
2. Prosumers respond with a battery schedule (a response model).
3. Their net exchange plus everyone else's load is dispatched on the
   fleet in every outage scenario; what cannot be served is shed.

It returns a ``DayOutcome`` from which metrics are computed. Payments are
transfers: welfare depends only on generation cost, unserved energy and
battery wear, because household load is not price-elastic here.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from energy_net.market.generation import DispatchResult, GenerationFleet, economic_dispatch
from energy_net.market.planner import PlannerSolution, plan
from energy_net.market.population import ProsumerPopulation
from energy_net.market.pricing import PersonalTariffs
from energy_net.market.response import Response


@dataclass(frozen=True)
class DayOutcome:
    response: Response
    tariffs: Optional[PersonalTariffs]
    base_load: np.ndarray
    dispatch: DispatchResult
    degradation_cost: float
    voll: float
    max_unit_cost: float

    @property
    def aggregate(self) -> np.ndarray:
        """[T] total net demand on the fleet."""
        return self.base_load + self.response.net.sum(axis=0)

    @property
    def bills(self) -> np.ndarray:
        if self.tariffs is None:
            raise ValueError("no tariffs were posted for this outcome")
        return self.tariffs.bills(self.response.net)

    @property
    def generation_cost(self) -> float:
        return float(self.dispatch.generation_cost.sum(axis=1).mean())

    @property
    def daily_shed(self) -> np.ndarray:
        """[S] unserved energy per scenario."""
        return self.dispatch.shed.sum(axis=1)

    @property
    def eue(self) -> float:
        return float(self.daily_shed.mean())

    @property
    def wear_cost(self) -> float:
        r = self.response
        return float(self.degradation_cost * (r.charge.sum() + r.discharge.sum()))

    @property
    def system_cost(self) -> float:
        """Expected generation cost + VoLL * EUE + battery wear (= -welfare)."""
        return self.generation_cost + self.voll * self.eue + self.wear_cost


@dataclass(frozen=True)
class Market:
    population: ProsumerPopulation
    base_load: np.ndarray
    fleet: GenerationFleet
    degradation_cost: float = 0.01

    def __post_init__(self):
        base = np.asarray(self.base_load, dtype=float)
        if base.shape != (self.population.load.shape[1],):
            raise ValueError("base_load must cover the population horizon")
        if np.any(base < 0):
            raise ValueError("base_load must be nonnegative")

    @property
    def steps_per_day(self) -> int:
        return self.population.steps_per_day

    @property
    def n(self) -> int:
        return self.population.n

    @property
    def days(self) -> int:
        return self.population.days

    def day_inputs(self, day: int):
        """(load [N, T], pv [N, T], base [T]) of one day."""
        load, pv = self.population.day(day)
        t = self.steps_per_day
        return load, pv, np.asarray(self.base_load[day * t:(day + 1) * t], dtype=float)

    def scenarios(self, day: int, n_scenarios: int = 32, seed: int = 0) -> np.ndarray:
        return self.fleet.capacity_scenarios(day, self.steps_per_day, n_scenarios, seed)

    def outcome(self, day: int, response: Response, capacity: np.ndarray,
                tariffs: Optional[PersonalTariffs] = None) -> DayOutcome:
        _, _, base = self.day_inputs(day)
        demand = base + response.net.sum(axis=0)
        dispatch = economic_dispatch(demand, capacity, self.fleet.costs, self.fleet.voll)
        return DayOutcome(response=response, tariffs=tariffs, base_load=base, dispatch=dispatch,
                          degradation_cost=self.degradation_cost, voll=self.fleet.voll,
                          max_unit_cost=float(self.fleet.costs.max()))

    def evaluate(self, day: int, tariffs: PersonalTariffs, response_model,
                 capacity: np.ndarray) -> DayOutcome:
        load, pv, _ = self.day_inputs(day)
        response = response_model.respond(load, pv, self.population.battery, tariffs)
        return self.outcome(day, response, capacity, tariffs)

    def plan(self, day: int, capacity: np.ndarray, **kwargs) -> PlannerSolution:
        load, pv, base = self.day_inputs(day)
        return plan(load - pv, base, self.population.battery, capacity, self.fleet.costs,
                    self.fleet.voll, degradation_cost=self.degradation_cost, **kwargs)

    def planner_response(self, day: int, solution: PlannerSolution) -> Response:
        load, pv, _ = self.day_inputs(day)
        return Response(net=load - pv + solution.battery, charge=solution.charge,
                        discharge=solution.discharge, soc=solution.soc)
