"""
Logged days for N1: general prosumers facing random personal-reference tariffs.

Each day d has its own base load and PV (from the synthetic population), a tariff
bill_d(q) = lambda_d' q + c_d/2 ||q - r||^2 with a FIXED personal reference r (the
household's day-0 scheduled profile, set before any day is seen), and a response from
one of four controllers. In flexible-part coordinates b = q - n_d the marginal price is
pi_d(b) = a_d + c_d b with a_d = lambda_d + c_d (n_d - r).

  exact        the optimum; shiftable and curtailable profiles fixed across days, so
               the flexible part b = q - n has the same convex cost h every day
  dayvary      the optimum; shiftable/curtailable profiles scale with the day's load
               (h changes from day to day: model misspecification)
  mpc          plans on forecasts of base load and PV (lognormal noise), then meets the
               true load with the same device actions
  rule         battery heuristic: charge in the cheapest, discharge in the dearest
               intervals; other devices idle (not an optimizer at all)

Tariff regimes for new days: 'log' (the logging distribution), 'curv' (curvature 5-6x
larger), 'peak' (price peak moved to midday).
"""

from dataclasses import dataclass

import numpy as np

from energy_net.market.factory import make_synthetic_market

from ..n0_prosumer_model.devices import sample_prosumers
from ..n0_prosumer_model.response import Tariff, best_response

CONTROLLERS = ("exact", "dayvary", "mpc", "rule")
REGIMES = ("log", "curv", "peak")


def price_shape(t: int, regime: str) -> np.ndarray:
    steps = np.arange(t)
    if regime == "peak":   # midday peak (11:00-15:00), cheap evening
        return np.where((steps >= 22) & (steps < 30), 0.45, np.where(steps < 12, 0.15, 0.25))
    return np.where((steps >= 34) & (steps < 42), 0.45, np.where(steps < 12, 0.15, 0.28))


def draw_tariff(rng, t: int, regime: str):
    lam = price_shape(t, regime) * rng.uniform(0.8, 1.2) * rng.lognormal(0.0, 0.15, t)
    c = rng.uniform(0.3, 0.6) if regime == "curv" else rng.uniform(0.02, 0.1)
    return lam, float(c)


def rule_response(p, lam: np.ndarray, k: int = 6) -> np.ndarray:
    """Battery heuristic; returns the net position q."""
    t = lam.size
    b = np.zeros(t)
    if p.bat_cap > 0:
        order = np.argsort(lam)
        cheap, dear = set(order[:k]), set(order[-k:])
        soc = p.bat_init
        for s in range(t):
            if s in cheap:
                ch = min(p.bat_rate_c, (p.bat_cap - soc) / p.eta_c)
                soc += p.eta_c * ch
                b[s] = ch
            elif s in dear:
                dis = min(p.bat_rate_d, soc * p.eta_d)
                soc -= dis / p.eta_d
                b[s] = -dis
    return p.scheduled + b


@dataclass
class Days:
    """Per household i and day d: n, q, b = q - n, pi (marginal price), lam, c, reference r."""

    n: np.ndarray       # [N, D, T]
    q: np.ndarray
    lam: np.ndarray     # [D, T] (same tariff for every household on a day)
    c: np.ndarray       # [D]
    r: np.ndarray       # [N, T] fixed personal reference
    regime: list        # [D]

    @property
    def b(self):
        return self.q - self.n

    @property
    def pi(self):
        return self.lam[None] + self.c[None, :, None] * (self.q - self.r[:, None, :])

    @property
    def a(self):
        """[N, D, T] intercept of the marginal price in b: a_d = lambda_d + c_d (n_d - r)."""
        return self.lam[None] + self.c[None, :, None] * (self.n - self.r[:, None, :])


def generate(controller: str, n_households: int, regimes_days: dict, seed: int = 0,
             forecast_noise: float = 0.15) -> Days:
    """``regimes_days`` maps regime -> number of days; days are drawn i.i.d. per regime."""
    total = sum(regimes_days.values())
    market = make_synthetic_market(n_prosumers=n_households, days=total, seed=seed)
    rng = np.random.default_rng([seed, 101])
    load0, pv0, _ = market.day_inputs(0)
    fixed = sample_prosumers(load0, pv0, market.population.battery, seed=seed)
    t = load0.shape[1]
    ref = np.stack([p.scheduled for p in fixed])
    ns, qs, lams, cs, regs = [], [], [], [], []
    d = 0
    for regime, count in regimes_days.items():
        for _ in range(count):
            load, pv, _ = market.day_inputs(d)
            today = sample_prosumers(load, pv, market.population.battery, seed=seed)
            lam, c = draw_tariff(rng, t, regime)
            n_d, q_d = [], []
            for i in range(n_households):
                if controller == "dayvary":
                    p = today[i]
                else:   # devices fixed; base absorbs the day's load change
                    extra = load[i] - load0[i]
                    p = fixed[i].with_(base=fixed[i].base + extra, pv=pv[i])
                tariff = Tariff(buy=lam, curvature=c, reference=ref[i])
                if controller in ("exact", "dayvary"):
                    q = best_response(p, tariff).q
                elif controller == "mpc":
                    fb = p.base * rng.lognormal(0.0, forecast_noise, t)
                    fpv = p.pv * rng.lognormal(0.0, forecast_noise, t)
                    fc = p.with_(base=fb, pv=fpv)
                    plan = best_response(fc, tariff)       # same posted tariff, wrong forecast
                    q = plan.q + (p.base - fb) - (p.pv - fpv)
                elif controller == "rule":
                    q = rule_response(p, lam)
                else:
                    raise ValueError(controller)
                n_d.append(p.scheduled)
                q_d.append(q)
            ns.append(n_d); qs.append(q_d); lams.append(lam); cs.append(c); regs.append(regime)
            d += 1
    return Days(n=np.transpose(np.array(ns), (1, 0, 2)), q=np.transpose(np.array(qs), (1, 0, 2)),
                lam=np.array(lams), c=np.array(cs), r=ref, regime=regs)
