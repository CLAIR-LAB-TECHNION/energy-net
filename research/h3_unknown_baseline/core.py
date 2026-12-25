"""
H3: the anchored tariff when the ISO never sees the baseline.

The anchored tariff needs D_i, prosumer i's net load of the day (its usage with the battery
idle). The meter shows only Q_i = D_i + X_i. Here the ISO learns D_i from meter readings and
public weather, and the consumption level of every prosumer drifts, so learning never ends.

bill_i(y) = lam . y + c/2 ||y - A_i||^2 + (p0 - lam) . A_i - m_i,
A_i = estimated net load (the anchor), m_i >= 0 a discount in cu (safety margin).
The status quo is a flat price, under which a battery stays idle (D3.1).
"""

import numpy as np

from energy_net.market import make_synthetic_market
from energy_net.market.exact_outages import ExactOutages, OutageChain
from research.n0_prosumer_model.devices import add_prosumer, private_cost, sample_prosumers
from research.n0_prosumer_model.qp import QP
from research.n0_prosumer_model.social import solve_social

P0 = np.full(48, 0.30)
BATTERY_ONLY = dict(flex=False, curt=False, gen=False)


def respond(prosumers, price, c, reference):
    """(Q, f): exact best responses to price . y + c/2 ||y - reference_i||^2 (c > 0)."""
    qp = QP()
    handles = [add_prosumer(qp, p) for p in prosumers]
    idx = np.stack([h.q for h in handles])
    qp.linear(idx.ravel(), np.tile(price, len(prosumers)))
    qp.square(idx.ravel(), c, np.asarray(reference, float).ravel())
    x = qp.solve().x
    return x[idx], np.array([private_cost(p, h, x) for p, h in zip(prosumers, handles)])


class World:
    """Days with drifting consumption. Days 0..history-1 are before the program starts."""

    def __init__(self, seed, n=20, history=14, days=30, share=0.3, drift=0.03, jump=0.01):
        total = history + days
        self.market = make_synthetic_market(n_prosumers=n, days=total, seed=seed,
                                            prosumer_energy_share=share)
        self.chain = OutageChain(self.market.fleet, total, seed)
        rng = np.random.default_rng([seed, 77])
        steps = drift * rng.standard_normal((n, total))
        steps += (rng.random((n, total)) < jump) * rng.choice([-0.35, 0.35], (n, total))
        steps[:, 0] = 0
        self.level = np.exp(np.cumsum(steps, axis=1))
        self.seed, self.n, self.history, self.total = seed, n, history, total
        clear = np.array([self.market.population.day(k)[1].sum() for k in range(total)])
        self.weather = clear / clear.max()              # public solar index of the day

    def day(self, k):
        rng = np.random.default_rng([self.seed, k, 41])
        load, pv, base = self.market.day_inputs(k)
        load = load * self.level[:, [k]]
        bat, p = self.market.population.battery, self.chain.p_down[k]
        ps = [x.with_(wear=0.01 * rng.uniform(0.5, 2.0), bat_init=x.bat_cap * rng.uniform())
              for x in sample_prosumers(load, pv, bat, seed=0, mix=BATTERY_ONLY)]
        base_f = base * (1 + 0.03 * rng.standard_normal() + 0.02 * rng.standard_normal(48))
        return (ps, ExactOutages(self.market.fleet, k, 48, base, p),
                ExactOutages(self.market.fleet, k, 48, base_f, p))

    def average_battery(self, net_load):
        """The ISO's rough device model: every prosumer has the average battery."""
        bat = self.market.population.battery
        ps = sample_prosumers(np.maximum(net_load, 0), np.maximum(-net_load, 0), bat, seed=0,
                              mix=BATTERY_ONLY)
        return [x.with_(bat_cap=bat.capacity.mean(), bat_rate_c=bat.charge_rate.mean(),
                        bat_rate_d=bat.discharge_rate.mean(), eta_c=0.95, eta_d=0.95,
                        bat_init=0.5 * bat.capacity.mean(), wear=0.01) for x in ps]


class Baseline:
    """Per prosumer and interval: D = level * load shape - size * solar index.

    ``observe`` stores a day that the ISO believes to be a baseline day. ``predict`` fits a
    ridge regression of D_t on (1, solar index) with weights that halve every ``half_life``
    days, then smooths the load level with the most recent stored days.
    """

    def __init__(self, n, half_life=14.0):
        self.rows = [[] for _ in range(n)]              # (day, weather, D [T])
        self.half_life = half_life

    def observe(self, i, k, weather, reading):
        self.rows[i].append((k, weather, reading))

    def predict(self, k, weather):
        out = []
        for rows in self.rows:
            days = np.array([r[0] for r in rows], float)
            x = np.stack([np.ones(days.size), [r[1] for r in rows]], axis=1)
            y = np.stack([r[2] for r in rows])
            w = 0.5 ** ((k - days) / self.half_life)
            a = (x * w[:, None]).T @ x + np.diag([1e-6, 0.05])
            out.append(np.array([1.0, weather]) @ np.linalg.solve(a, (x * w[:, None]).T @ y))
        return np.array(out)


class Outcome:
    def __init__(self, prosumers, grid):
        self.ps, self.grid = prosumers, grid
        self.D = np.stack([p.scheduled for p in prosumers])
        self.G0 = grid.cost(self.D.sum(0))
        self.star = solve_social(prosumers, grid).social_cost
        self.gain = self.G0 - self.star

    def score(self, price, c, anchor, margin=0.0, opt_out=False, idle=None):
        """Post the tariff. ``idle`` marks prosumers left on the old tariff today."""
        Q, f = respond(self.ps, price, c, anchor)
        bills = Q @ price + 0.5 * c * ((Q - anchor) ** 2).sum(1) + anchor @ (P0 - price) - margin
        old = self.D @ P0
        out = np.zeros(len(self.ps), bool) if idle is None else idle.copy()
        if opt_out:
            out |= bills + f > old
        Q, f = np.where(out[:, None], self.D, Q), np.where(out, 0.0, f)
        bills = np.where(out, old, bills)
        cost = self.grid.cost(Q.sum(0))
        excess = bills + f - old
        return dict(gain=self.gain, captured=self.G0 - cost - f.sum(),
                    profit=(bills.sum() - cost) - (old.sum() - self.G0),
                    excess=excess, out=out, Q=Q,
                    rent=float((f + (Q - self.D) @ P0).mean()))      # r of Theorem H3.1
