"""
R2: billed-day certified Pareto rounds with a moving reference (proposal Theorem 6).

Every day is billed. Devices and the grid are the same every day (B1): one battery
fleet, one set of capacity scenarios. Inflexible net loads n_i^k and the base load B^k
change from day to day ("drift") or stay fixed ("stationary"). Day 0 is the status quo
(a flat or TOU price p0). Day k >= 1 posts, to every prosumer,

    bill_i^k(q) = lam^k . q + c_k/2 ||q - (n_i^k + b_i^{k-1})||^2 + K_i^k,
    K_i^k       = bill_i^{k-1}(q_i^{k-1}) + p0 . (n_i^k - n_i^{k-1}) - lam^k . (n_i^k + b_i^{k-1}),

with lam^k = g^{k-1}, the ISO's expected merit-order price at yesterday's aggregate. The
quadratic charge acts only on the change in the flexible schedule b = q - n. A posted
curvature must be *certified*: EUE(U^k(c)) <= limit, where U^k(c) is the certified upper
load built from the revealed-preference sets of all logged days (research/e3) and the
ISO's forecasts of today's net loads and base load. If no curvature is posted the ISO
falls back to the status-quo price under the same fixed-charge rule (c = 0, lam = p0).

``BilledRounds`` is a stepper: the experiment, the tests and the RL environment
(shielded_env.py) call ``certified_set()`` and then ``post(c)`` or ``fallback()``.
Each day's record carries the quantities of Theorem 6:
  (a) ir_strong_slack = (u^k - p0 n^k) - (u^{k-1} - p0 n^{k-1}) + c/2 ||db||^2 <= 0;
  (b) identity_error  = |dPi - [c/2 sum ||db||^2 - D_G + (p0 - g)'d(B + N)]| (posted days);
  (c) eue <= guarantee = max(limit, EUE_sq^k) + sum_t e_t^+ (e = forecast error);
  (d) conv_lhs <= conv_rhs on calm stretches (constant inputs, posted days).
"""

import numpy as np

from energy_net.market import LPBestResponse, make_synthetic_market
from research.e2_pareto_tariffs.prox_social import merge_units
from research.e2_pareto_tariffs.rounds import round_tariff, status_quo
from research.e3_rp_certificate.identified_set import effective_prices
from research.e4_certified_rounds.cpr import GRID, Certifier, GridCost

RANGE_TOL = 1e-4    # kWh: containment tolerance of the certified ranges


class Days:
    """Inputs of a run of billed days: fixed devices and grid (B1), changing demand.

    Args:
        drift: True uses consecutive market days (net loads and base load change);
            False repeats day 0 (identical days).
        forecast_noise: relative error of the ISO's forecasts of net loads and base load
            (0 = exact forecasts). The error is drawn once per day and is independent of
            the outage scenarios.
    """

    def __init__(self, seed=0, n_prosumers=8, n_days=8, drift=True, share=0.3, n_scenarios=4,
                 outage_scale=1.0, forecast_noise=0.0, planner=False):
        self.seed, self.drift = seed, drift
        self.market = make_synthetic_market(n_prosumers=n_prosumers, days=n_days, seed=seed,
                                            prosumer_energy_share=share,
                                            outage_scale=outage_scale)
        self.capacity_raw = self.market.scenarios(0, n_scenarios, seed)   # one grid (B1)
        self.capacity, self.costs = merge_units(self.capacity_raw, self.market.fleet.costs)
        self.voll = self.market.fleet.voll
        self.kappa = self.market.degradation_cost
        self.battery = self.market.population.battery
        self.day_index = list(range(n_days)) if drift else [0] * n_days
        inputs = [self.market.day_inputs(d) for d in self.day_index]
        self.load = np.stack([x[0] for x in inputs])            # [D, N, T]
        self.pv = np.stack([x[1] for x in inputs])
        self.base = np.stack([x[2] for x in inputs])            # [D, T]
        self.net = self.load - self.pv
        rng = np.random.default_rng([seed, 99])
        self.net_fc = self.net * (1.0 + forecast_noise * rng.standard_normal(self.net.shape))
        self.base_fc = self.base * (1.0 + forecast_noise * rng.standard_normal(self.base.shape))
        self._plans = {}
        self.with_planner = planner

    @property
    def n_days(self):
        return len(self.day_index)

    def same_inputs(self, k, j):
        return self.day_index[k] == self.day_index[j]

    def plan(self, k):
        """(W*, q*) of day k's inputs (cached per distinct market day)."""
        d = self.day_index[k]
        if d not in self._plans:
            sol = self.market.plan(d, self.capacity_raw)
            self._plans[d] = (float(sol.expected_cost), self.net[k] + sol.battery)
        return self._plans[d]


class DayCertifier(Certifier):
    """Certifier whose upper load uses the ISO's forecasts of the day being certified."""

    def set_day(self, base_fc, net_fc):
        self.base_fc, self.net_fc = base_fc, net_fc

    def aggregate(self, b):
        return self.base_fc + (self.net_fc + b).sum(axis=0)


class BilledRounds:
    """Day-by-day stepper of billed rounds (eq:billed) with certificates and fallback."""

    def __init__(self, days: Days, status="flat", limit=None, margin=1.0, grid=GRID,
                 exact=False, pool=None):
        self.d, self.grid, self.exact = days, tuple(grid), exact
        n, t = days.net.shape[1:]
        self.gc = GridCost(days)
        self.cert = DayCertifier(days, self.gc, structure=True, pool=pool)
        self.first = LPBestResponse(degradation_cost=days.kappa, tie_break="identical")
        self.responder = LPBestResponse(degradation_cost=days.kappa, tie_break="none",
                                        quadratic="exact")
        sq = status_quo(status, n, t)
        self.p0 = sq.buy[0]
        resp = self.first.respond(days.load[0], days.pv[0], days.battery, sq)
        self.b_sq = resp.charge - resp.discharge               # status-quo schedule (B6)
        bills = sq.bills(resp.net)
        wear = days.kappa * (resp.charge + resp.discharge).sum(axis=1)
        agg = days.base[0] + resp.net.sum(axis=0)
        cost_t, right, _ = self.gc.evaluate(agg)
        self.v = bills + wear - days.net[0] @ self.p0     # u^0 - p0 n^0 = v_i (status quo)
        eue0 = self.gc.eue(agg)
        self.limit = eue0 + margin if limit is None else float(limit)
        self.k = 0
        self.state = dict(q=resp.net, b=self.b_sq, bills=bills, u=bills + wear, agg=agg,
                          cost=float(cost_t.sum()), price=right,
                          profit=float(bills.sum() + self.p0 @ days.base[0] - cost_t.sum()))
        self.hist_b, self.hist_pi = [self.b_sq], [effective_prices(sq.buy, sq.quadratic,
                                                                   resp.net)]
        w = float(cost_t.sum() + wear.sum())
        self.stretch = None
        if days.with_planner:     # (d): a calm stretch may start at day 0
            w_star, q_star = days.plan(0)
            self.stretch = dict(k0=0, q0=resp.net, lhs=0.0, w_star=w_star, q_star=q_star)
        self.records = [dict(day=0, curvature=None, fallback=False, posted=False, eue=eue0,
                             limit=self.limit, W=w, profit=self.state["profit"],
                             iso_cost=float(cost_t.sum()))]
        if days.with_planner:
            self.records[0]["gap"] = w - days.plan(0)[0]
        self._certs = None

    # ------------------------------------------------------------- today's certificates
    @property
    def done(self):
        return self.k + 1 >= self.d.n_days

    def _today(self):
        return self.k + 1

    def certificates(self):
        """Certificate of every grid curvature for today's candidate tariff (cached)."""
        if self._certs is None:
            k = self._today()
            self.cert.set_day(self.d.base_fc[k], self.d.net_fc[k])
            self.cert.prepare(np.stack(self.hist_b), np.stack(self.hist_pi))
            self._certs = {c: self.cert.certify(self.state["price"], c, self.state["b"],
                                                self.limit, self.exact) for c in self.grid}
        return self._certs

    def certified_set(self):
        return [c for c, out in self.certificates().items()
                if out["certified"] and c in self.grid]

    def eue_sq_forecast(self):
        """Forecast unserved energy of the status quo on today's day."""
        k = self._today()
        return self.gc.eue(self.d.base_fc[k] + (self.d.net_fc[k] + self.b_sq).sum(axis=0))

    def shield(self, proposed):
        """Smallest certified curvature >= proposed, else the largest certified one, else None."""
        allowed = self.certified_set()
        if not allowed:
            return None
        above = [c for c in allowed if c >= proposed * (1 - 1e-12)]
        return min(above) if above else max(allowed)

    # ------------------------------------------------------------- one billed day
    def post(self, c):
        """Post curvature c (certified or not) on today's day."""
        return self._step(float(c))

    def fallback(self):
        return self._step(None)

    def _step(self, c):
        d, s, k = self.d, self.state, self._today()
        certs = self.certificates()
        if c is not None and c not in certs:       # an off-grid curvature: certify it too
            certs[c] = self.cert.certify(s["price"], c, s["b"], self.limit, self.exact)
        n_k, n_prev = d.net[k], d.net[k - 1]
        ref = n_k + s["b"]
        carried = s["bills"] + (n_k - n_prev) @ self.p0
        if c is None:                                    # fallback: c = 0, lam = p0
            price, tariff, responder = self.p0, round_tariff(self.p0, 0.0, ref, carried), self.first
        else:
            price = s["price"]                           # lam^k = g^{k-1}
            tariff, responder = round_tariff(price, c, ref, carried), self.responder
        resp = responder.respond(d.load[k], d.pv[k], d.battery, tariff)
        q, b = resp.net, resp.charge - resp.discharge
        bills = tariff.bills(q)
        wear = d.kappa * (resp.charge + resp.discharge).sum(axis=1)
        u = bills + wear
        agg = d.base[k] + q.sum(axis=0)
        cost_t, right, _ = self.gc.evaluate(agg)
        cost = float(cost_t.sum())
        profit = float(bills.sum() + self.p0 @ d.base[k] - cost)
        eue = self.gc.eue(agg)
        db = b - s["b"]
        c_eff = 0.0 if c is None else c
        excess = (u - n_k @ self.p0) - (s["u"] - n_prev @ self.p0)
        e = (d.base[k] + n_k.sum(axis=0)) - (d.base_fc[k] + d.net_fc[k].sum(axis=0))
        eue_sq_fc = self.eue_sq_forecast()
        guarantee = max(self.limit, eue_sq_fc) + float(np.maximum(e, 0.0).sum())
        rec = dict(day=k, curvature=c, fallback=c is None, posted=c is not None,
                   certified=None if c is None else bool(certs[c]["certified"]),
                   n_certified=sum(certs[g]["certified"] for g in self.grid),
                   eue=eue, limit=self.limit,
                   eue_sq_forecast=eue_sq_fc, forecast_error_plus=float(np.maximum(e, 0).sum()),
                   guarantee=guarantee, iso_cost=cost, W=cost + float(wear.sum()),
                   profit=profit, profit_change=profit - s["profit"],
                   ir_strong_slack=float((excess + 0.5 * c_eff * (db ** 2).sum(axis=1)).max()),
                   ir_vs_status_quo=float((u - n_k @ self.p0 - self.v).max()),
                   share_worse_off=float(np.mean(u - n_k @ self.p0 - self.v > 1e-3)),
                   mean_move=float(np.sqrt((db ** 2).sum(axis=1)).mean()))
        if c is None:
            rec["fallback_schedule_error"] = float(np.abs(b - self.b_sq).max())
        else:
            breg = cost - s["cost"] - float(price @ (agg - s["agg"]))
            d_inflex = (d.base[k] + n_k.sum(axis=0)) - (d.base[k - 1] + n_prev.sum(axis=0))
            predicted = (0.5 * c * float((db ** 2).sum()) - breg
                         + float((self.p0 - price) @ d_inflex))
            rec.update(bregman=breg, identity_error=abs(rec["profit_change"] - predicted))
            lo, hi = certs[c]["lo"], certs[c]["hi"]
            rec["eue_bound"] = certs[c]["eue_bound"]
            rec["containment"] = float(np.mean(np.all((b >= lo - RANGE_TOL)
                                                      & (b <= hi + RANGE_TOL), axis=1)))
            self.hist_b.append(b)
            self.hist_pi.append(effective_prices(tariff.buy, tariff.quadratic, q))
        # (d): calm stretches (inputs equal to the previous day's, posted days)
        if d.with_planner:
            w_star, q_star = d.plan(k)
            rec["gap"] = rec["W"] - w_star
            calm = (c is not None and self.stretch is not None and d.same_inputs(k, k - 1))
            if not calm:   # a new stretch starts at day k (its price feeds day k + 1)
                self.stretch = dict(k0=k, q0=q, lhs=0.0, w_star=w_star, q_star=q_star)
            else:
                st = self.stretch
                st["lhs"] += (rec["W"] - st["w_star"] + rec["profit_change"]) / c
                rec["conv_lhs"] = st["lhs"]
                rec["conv_rhs"] = 0.5 * (float(((st["q0"] - st["q_star"]) ** 2).sum())
                                         - float(((q - st["q_star"]) ** 2).sum()))
        self.records.append(rec)
        self.state = dict(q=q, b=b, bills=bills, u=u, agg=agg, cost=cost, price=right,
                          profit=profit)
        self.k = k
        self._certs = None
        return rec


def run(days: Days, rule="cpr", status="flat", limit=None, margin=1.0, grid=GRID, exact=False):
    """Run every day with one rule: cpr | fixed:<c> (uncertified) | shield:<c>."""
    rounds = BilledRounds(days, status=status, limit=limit, margin=margin, grid=grid,
                          exact=exact)
    while not rounds.done:
        if rule == "cpr":
            allowed = rounds.certified_set()
            rounds.post(min(allowed)) if allowed else rounds.fallback()
        elif rule.startswith("fixed:"):
            rounds.post(float(rule.split(":")[1]))
        elif rule.startswith("shield:"):
            c = rounds.shield(float(rule.split(":")[1]))
            rounds.post(c) if c is not None else rounds.fallback()
        else:
            raise ValueError(rule)
    return rounds
