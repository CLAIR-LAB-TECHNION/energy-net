"""
H0: the anchored tariff on days that share nothing (assumption B1 removed).

Notation (research/README.md): Q [N, T] usage, D [N, T] scheduled net load, X = Q - D
flexible schedule, q [T] aggregate load, lam [T] posted price, c curvature, p0 [T]
status-quo price, W social cost, G expected grid cost.

Every day has its own outage probabilities, loads, solar output, device costs and starting
charge. The ISO posts, for that day only,

    bill_i(y) = lam . y + c/2 ||y - Q0_i||^2 + (p0 - lam) . Q0_i,

where Q0_i is what prosumer i would use under the status-quo tariff on that same day (for a
battery and a flat price: device idle, Q0_i = D_i). Nothing from earlier days is used.
All costs are exact expectations over outages (energy_net/market/exact_outages.py), and all
responses and plans are exact convex programs.
"""

from dataclasses import dataclass

import numpy as np

from energy_net.market import make_synthetic_market
from energy_net.market.exact_outages import ExactOutages, OutageChain
from research.n0_prosumer_model.devices import add_prosumer, private_cost, sample_prosumers
from research.n0_prosumer_model.qp import QP
from research.n0_prosumer_model.social import solve_social

BATTERY_ONLY = dict(flex=False, curt=False, gen=False)
TIE = 1e-4      # cu/kWh over the day: identical tie-breaking of linear tariffs (herding)


def respond(prosumers, price, c=0.0, reference=None):
    """(Q [N, T], f [N]): exact best responses to price . y + c/2 ||y - reference_i||^2."""
    qp, t = QP(), prosumers[0].t_steps
    handles = [add_prosumer(qp, p) for p in prosumers]
    q_idx = np.stack([h.q for h in handles])
    tilt = TIE * np.arange(t) / t if c == 0 else 0.0
    qp.linear(q_idx.ravel(), np.tile(np.asarray(price, float) + tilt, len(prosumers)))
    if c > 0:
        qp.square(q_idx.ravel(), c, np.asarray(reference, float).ravel())
    x = qp.solve().x
    return x[q_idx], np.array([private_cost(p, h, x) for p, h in zip(prosumers, handles)])


@dataclass
class Day:
    prosumers: list
    grid: ExactOutages
    iso_prosumers: list         # the ISO's rough model of the same day
    iso_grid: ExactOutages


class World:
    """Independent days: (B1) fails for the grid, the loads, the device costs and the charge.

    The ISO's rough model of a day: total load off by a common 3% and 2% per interval, each
    prosumer's load by 10% per day and 30% per interval, solar by a common 15%, every battery
    replaced by the average one at half charge with the nominal wear cost, and no knowledge
    of any other device. ``fleet_error`` scales the average battery and ``outage_error`` the
    outage probabilities the ISO believes in.
    """

    def __init__(self, seed=0, n=20, days=5, share=0.3, general=False, fleet_error=1.0,
                 outage_error=1.0, noise=1.0, outage_scale=1.0):
        self.market = make_synthetic_market(n_prosumers=n, days=days, seed=seed,
                                            prosumer_energy_share=share)
        self.chain = OutageChain(self.market.fleet, days, seed, outage_scale=outage_scale)
        self.seed, self.n, self.n_days, self.general = seed, n, days, general
        self.fleet_error, self.outage_error, self.noise = fleet_error, outage_error, noise

    def day(self, k) -> Day:
        rng = np.random.default_rng([self.seed, k, 41])
        load, pv, base = self.market.day_inputs(k)
        n, t = load.shape
        fleet, bat, p = self.market.fleet, self.market.population.battery, self.chain.p_down[k]
        mix = None if self.general else BATTERY_ONLY
        ps = sample_prosumers(load, pv, bat, seed=1000 * self.seed + k, mix=mix)
        ps = [x.with_(wear=0.01 * rng.uniform(0.5, 2.0), bat_init=x.bat_cap * rng.uniform())
              for x in ps]
        z = self.noise
        load_f = load * (1 + z * 0.10 * rng.standard_normal((n, 1))
                         + z * 0.30 * rng.standard_normal((n, t))).clip(0)
        pv_f = pv * max(1 + z * 0.15 * rng.standard_normal(), 0)
        base_f = base * (1 + z * 0.03 * rng.standard_normal()
                         + z * 0.02 * rng.standard_normal(t))
        s = self.fleet_error
        iso = sample_prosumers(load_f, pv_f, bat, seed=0, mix=BATTERY_ONLY)
        iso = [x.with_(bat_cap=s * bat.capacity.mean(), bat_rate_c=s * bat.charge_rate.mean(),
                       bat_rate_d=s * bat.discharge_rate.mean(),
                       eta_c=float(bat.charge_efficiency.mean()),
                       eta_d=float(bat.discharge_efficiency.mean()),
                       bat_init=0.5 * s * bat.capacity.mean(), wear=0.01) for x in iso]
        return Day(ps, ExactOutages(fleet, k, t, base, p), iso,
                   ExactOutages(fleet, k, t, base_f, np.clip(self.outage_error * p, 0, 1)))


def status_quo_price(kind, t=48):
    if kind == "flat":
        return np.full(t, 0.30)
    if kind == "tou":
        from energy_net.market import designs
        return np.asarray(designs.time_of_use(1, t).buy[0], float)
    raise ValueError(kind)


class DayOutcome:
    """Scores one day against the status quo and the exact optimum, with the H0.1 bounds."""

    def __init__(self, day: Day, p0):
        self.day, self.p0 = day, p0
        self.D = np.stack([p.scheduled for p in day.prosumers])
        self.Q0, self.f0 = respond(day.prosumers, p0)
        self.star = solve_social(day.prosumers, day.grid)
        self.W0 = day.grid.cost(self.Q0.sum(0)) + self.f0.sum()
        self.gain = self.W0 - self.star.social_cost
        self.eue0 = day.grid.eue(self.Q0.sum(0))

    def score(self, price, c, eta=0.0):
        """Post (price, c) anchored at Q0 and compare with the status quo."""
        d, p0, Q0 = self.day, self.p0, self.Q0
        Q, f = respond(d.prosumers, price, c, Q0)
        move, total = Q - Q0, Q.sum(0)
        bills = Q @ price + 0.5 * c * (move ** 2).sum(1) + Q0 @ (p0 - price)
        grid = d.grid.cost(total)
        W = grid + f.sum()
        left, right = d.grid.slopes(total, tol=1e-6)
        # H0.1(c): any subgradient g in [left, right] is valid, so take the best entrywise
        to_star = (Q - self.star.q).sum(0)
        g_c = np.where(to_star > 0, left, right)
        bound = (g_c - price) @ to_star + 0.25 * c * ((self.star.q - Q0) ** 2).sum()
        moved = move.sum(0)
        g_b = np.where(moved > 0, left, right)
        profit = (bills.sum() - grid) - ((Q0 @ p0).sum() - d.grid.cost(self.Q0.sum(0)))
        return dict(gain=self.gain, captured=self.W0 - W, loss=W - self.star.social_cost,
                    bound=bound, profit=profit,
                    profit_bound=(price - g_b) @ moved + 0.5 * c * (move ** 2).sum(),
                    worst_prosumer=float((bills + f - Q0 @ p0 - self.f0).max()),
                    prosumer_gain=float((Q0 @ p0 + self.f0 - bills - f).sum()),
                    d_eue=d.grid.eue(total) - self.eue0,
                    price_error=float(np.abs(np.clip(price, left, right) - price).mean()),
                    certificate=self.certificate(Q, price, c, left, right))

    def certificate(self, Q, price, c, left, right):
        """H0.2: an upper bound on the loss from meters, D and nameplate battery limits only."""
        if self.day.prosumers[0].curt.any():
            return np.nan               # stated for batteries only
        marginal = price + c * (Q - self.Q0)                        # Lambda_i, row i
        has = np.array([p.bat_cap > 0 for p in self.day.prosumers])
        if not has.any():
            return 0.0
        g = np.clip(marginal[has].mean(0), left, right)
        qp, best = QP(), 0.0
        t = Q.shape[1]
        for i in np.flatnonzero(has):
            p = self.day.prosumers[i]
            ch, di = qp.var(t, 0, p.bat_rate_c), qp.var(t, 0, p.bat_rate_d)
            s, s0 = qp.var(t, 0, p.bat_cap), qp.var(1, 0, p.bat_cap)      # unknown start charge
            qp.eq([(s[:1], 1.0), (s0, -1.0), (ch[:1], -p.eta_c), (di[:1], 1 / p.eta_d)], 0.0)
            qp.eq([(s[1:], 1.0), (s[:-1], -1.0), (ch[1:], -p.eta_c), (di[1:], 1 / p.eta_d)], 0.0)
            qp.le([(s0, 1.0), (s[-1:], -1.0)], 0.0)
            qp.linear(ch, g - marginal[i])
            qp.linear(di, marginal[i] - g)
            best -= (marginal[i] - g) @ (Q[i] - self.D[i])
        return float(best - qp.solve().objective)


def plan_price(prosumers, grid, c, p0):
    """The equilibrium price of the plan min W + c/2 sum ||Q_i - Q0_i||^2 (Q0 = status quo)."""
    q0, _ = respond(prosumers, p0)
    return solve_social(prosumers, grid, curvature=c, reference=q0).price
