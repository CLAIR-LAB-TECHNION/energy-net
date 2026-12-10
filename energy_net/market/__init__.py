"""
Gym-free multi-prosumer market (research substrate, direction D1).

N heterogeneous prosumers (vectorized), a finite generation fleet with
forced outages, merit-order dispatch with load shedding, personal tariffs,
follower response models, the social-planner benchmark and grid metrics.
It sits at the same layer as ``energy_net.simulation`` and depends only
on numpy/scipy.
"""

from energy_net.market.factory import make_synthetic_market
from energy_net.market.generation import (
    DispatchResult,
    GenerationFleet,
    GeneratorUnit,
    economic_dispatch,
)
from energy_net.market.market import DayOutcome, Market
from energy_net.market.metrics import cvar, gini, jain, summarize, value_capture
from energy_net.market.planner import PlannerSolution, plan
from energy_net.market.population import (
    BatteryFleet,
    ProsumerPopulation,
    make_synthetic_population,
)
from energy_net.market.pricing import PersonalTariffs
from energy_net.market.response import LPBestResponse, PassiveResponse, Response

__all__ = [
    "BatteryFleet", "DayOutcome", "DispatchResult", "GenerationFleet", "GeneratorUnit",
    "LPBestResponse", "Market", "PassiveResponse", "PersonalTariffs", "PlannerSolution",
    "ProsumerPopulation", "Response", "cvar", "economic_dispatch", "gini", "jain",
    "make_synthetic_market", "make_synthetic_population", "plan", "summarize",
    "value_capture",
]
