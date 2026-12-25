"""
H1: binding prices on a sliding window, in closed loop.

Time runs in hours. Before hour t the ISO knows which units are up, and it has posted final
prices up to hour t + L - 1. Each hour it posts one more. A prosumer re-plans its battery
over the hours whose prices it knows and carries out the first one.

Extra bill of prosumer i in hour t, against the flat old tariff p0 (idle anchor):
    lam_t x + c/2 x^2,      x = its battery's net charge from the meter (kWh).
Its net load cancels (THEORY.md, eq. 1), so it does not appear in any decision.

Outages persist for days, so news arrives between posting a price and using it.
"""

import copy
from dataclasses import dataclass

import numpy as np

from energy_net.market import make_synthetic_market
from energy_net.market.exact_outages import ExactOutages
from research.n0_prosumer_model.qp import QP

P0 = 0.30


def hourly(a):
    """Half-hour energies [..., 2H] -> hourly energies [..., H]."""
    return a.reshape(*a.shape[:-1], -1, 2).sum(-1)


@dataclass
class Batteries:
    cap: np.ndarray         # [N] kWh
    rate_c: np.ndarray      # [N] kWh per hour
    rate_d: np.ndarray
    eta_c: np.ndarray
    eta_d: np.ndarray
    wear: np.ndarray        # [N] cu per kWh charged or discharged

    def pooled(self):
        """One battery with the fleet's total size (the ISO's rough model)."""
        one = lambda v: np.array([v])
        return Batteries(one(self.cap.sum()), one(self.rate_c.sum()), one(self.rate_d.sum()),
                         one(self.eta_c.mean()), one(self.eta_d.mean()), one(self.wear.mean()))


class World:
    """Everything outside the tariff. ``tail`` extra days let plans look past the last hour."""

    def __init__(self, seed, n=10, days=10, share=0.3, repair_h=48.0, outage_scale=1.0,
                 noise=0.03, tail=4):
        total = days + tail
        m = make_synthetic_market(n_prosumers=n, days=total, seed=seed, units_per_class=2,
                                  prosumer_energy_share=share)
        inputs = [m.day_inputs(k) for k in range(total)]
        self.D = np.concatenate([hourly(l - pv) for l, pv, _ in inputs], axis=1)      # [N, H]
        self.base_f = np.concatenate([hourly(b) for _, _, b in inputs])
        self.nominal = np.concatenate([hourly(m.fleet.nominal_capacity(k, 48))
                                       for k in range(total)], axis=1)
        self.fleet, self.hours, self.H = m.fleet, days * 24, total * 24
        rng = np.random.default_rng([seed, 61])
        self.rho, dev, self.dev = 0.9, 0.0, np.zeros(self.H)          # AR(1) base-load error
        for t in range(self.H):
            dev = self.rho * dev + noise * np.sqrt(1 - self.rho ** 2) * rng.standard_normal()
            self.dev[t] = dev
        self.base = self.base_f * (1 + self.dev)
        self.rate = np.clip(outage_scale * np.array([u.outage_rate for u in m.fleet.units]), 0, .95)
        self.stay = np.where(self.rate > 0, 1 - 1 / repair_h, 0.0)
        self.fail = np.minimum(self.rate * (1 - self.stay) / (1 - self.rate), 1.0)
        down = rng.random(self.rate.size) < self.rate
        self.down = np.zeros((self.rate.size, self.H + 1), bool)      # column t: hour t - 1
        self.down[:, 0] = down
        for t in range(self.H):
            down = rng.random(self.rate.size) < np.where(down, self.stay, self.fail)
            self.down[:, t + 1] = down
        b = m.population.battery
        wear = 0.01 * rng.uniform(0.5, 2.0, n)
        self.bat = Batteries(b.capacity, 2 * b.charge_rate, 2 * b.discharge_rate,
                             b.charge_efficiency, b.discharge_efficiency, wear)
        self.s0 = b.capacity * rng.uniform(size=n)
        self.n = n

    def forecast(self, now, start, steps):
        """Expected cost of hours start..start+steps-1 given what is known before hour now."""
        lead = np.arange(start, start + steps) - now + 1
        decay = (self.stay - self.fail)[:, None] ** lead
        long_run = np.where(self.stay > 0, self.rate, 0.0)[:, None]
        p = long_run + (self.down[:, [now]] - long_run) * decay
        last = self.dev[now - 1] if now else 0.0
        base = self.base_f[start:start + steps] * (1 + last * self.rho ** lead)
        return ExactOutages(self.fleet, 0, steps, base + self.D[:, start:start + steps].sum(0),
                            p, self.nominal[:, start:start + steps])

    def realized(self, start, steps):
        s = slice(start, start + steps)
        return ExactOutages(self.fleet, 0, steps, self.base[s] + self.D[:, s].sum(0),
                            self.down[:, start + 1:start + steps + 1].astype(float),
                            self.nominal[:, s])


def add_batteries(qp, bat, s0, steps, stored_value, keep_level=False):
    """Battery rows. Returns ([N, steps] x, charge, discharge, level). Stored energy left at
    the end earns ``stored_value`` (cu/kWh), or must equal the start level."""
    n = bat.cap.size
    per = lambda v: np.repeat(v, steps)
    ch, dis = qp.var(n * steps, 0, per(bat.rate_c)), qp.var(n * steps, 0, per(bat.rate_d))
    s, x = qp.var(n * steps, 0, per(bat.cap)), qp.var(n * steps)
    qp.eq([(x, 1.0), (ch, -1.0), (dis, 1.0)], 0.0)
    ch, dis, s, x = (v.reshape(n, steps) for v in (ch, dis, s, x))
    qp.eq([(s[:, 0], 1.0), (ch[:, 0], -bat.eta_c), (dis[:, 0], 1 / bat.eta_d)], s0)
    if steps > 1:
        k = steps - 1
        qp.eq([(s[:, 1:].ravel(), 1.0), (s[:, :-1].ravel(), -1.0),
               (ch[:, 1:].ravel(), -np.repeat(bat.eta_c, k)),
               (dis[:, 1:].ravel(), np.repeat(1 / bat.eta_d, k))], 0.0)
    qp.linear(np.concatenate([ch.ravel(), dis.ravel()]), np.tile(per(bat.wear), 2))
    if keep_level:
        qp.eq([(s[:, -1], 1.0)], s0)
    else:
        qp.linear(s[:, -1], -stored_value)
    return x, ch, dis, s


def respond(bat, s0, price, c, stored_value, keep_level=False, reference=None):
    """Every prosumer's exact plan for the posted prices. Returns (x, wear cost, level)."""
    qp, steps = QP(), len(price)
    x, ch, dis, s = add_batteries(qp, bat, s0, steps, stored_value, keep_level)
    qp.linear(x.ravel(), np.tile(price, len(s0)))
    qp.square(x.ravel(), c, 0.0 if reference is None else reference.ravel())
    z = qp.solve().x
    return z[x], (z[ch] + z[dis]) * bat.wear[:, None], np.clip(z[s], 0, bat.cap[:, None])


def plan(world, now, posted, steps, s, c, stored_value, model="pooled"):
    """Prices for the hours after the posted ones.

    The pooled battery faces the posted prices, and the expected grid cost afterwards. The
    marginal cost of the solution supports it as a response, so it is the price to post.
    ``posted`` are the final prices of hours now..now+len(posted)-1. Returns [steps] prices
    for hours now + len(posted) onwards, and the planned total charge from hour now.
    ``model``: "pooled" (one battery of the fleet's size), "true" (every battery known) or
    "fitted" (every battery as estimated from its meter, world.fit).
    """
    k, qp, pooled = len(posted), QP(), model == "pooled"
    bat = world.bat.pooled() if pooled else world.fit if model == "fitted" else world.bat
    x, *_ = add_batteries(qp, bat, np.array([s.sum()]) if pooled else s, k + steps, stored_value)
    qp.square(x.ravel(), c / world.n if pooled else c)       # pooled: x / n for each of n
    if k:
        qp.linear(x[:, :k].ravel(), np.tile(posted, len(x)))
    world.forecast(now, now + k, steps).add(qp, list(x[:, k:]))
    sol = qp.solve()
    return sol.sensitivity["balance"], sol.x[x].sum(0)


def net_stored(x, eta):
    """Energy that reaches (or leaves) a battery with equal charge and discharge efficiency."""
    return np.maximum(x, 0) * eta - np.maximum(-x, 0) / eta


def fit_batteries(x):
    """Battery parameters and current levels from [N, H] net charges read off the meter.

    Limits are the largest charge and discharge seen. The efficiency is the one that makes the
    level return to empty between an early and a late lowest point. The capacity is the range
    of the implied level. Wear cannot be seen this way and is set to a nominal 0.01."""
    n, H = x.shape
    eta, level = np.full(n, 0.95), None
    for _ in range(5):
        level = np.cumsum(net_stored(x, eta[:, None]), axis=1)
        for i in range(n):
            a, b = level[i, :H // 3].argmin(), 2 * H // 3 + level[i, 2 * H // 3:].argmin()
            part = x[i, a + 1:b + 1]
            into, out = np.maximum(part, 0).sum(), np.maximum(-part, 0).sum()
            if into > 0:
                eta[i] = np.sqrt(np.clip(out / into, 0.6, 1.0))
    level = np.cumsum(net_stored(x, eta[:, None]), axis=1)
    low = level.min(1)
    tiny = 1e-3
    fit = Batteries(np.maximum(level.max(1) - low, tiny), np.maximum(x.max(1), tiny),
                    np.maximum(-x.min(1), tiny), eta, eta, np.full(n, 0.01))
    return fit, level[:, -1] - low


def later(world, start, s0):
    """The same world from hour ``start`` on, with stored energy ``s0``."""
    w = copy.copy(world)
    for name in ("D", "base_f", "nominal", "dev", "base", "down"):
        setattr(w, name, getattr(world, name)[..., start:])
    w.hours, w.H, w.s0 = world.hours - start, world.H - start, s0
    return w


def stored_value(world):
    """A fixed value of stored energy: the mean expected marginal cost of the idle first week
    seen from the start, corrected for the discharge loss."""
    g = world.forecast(0, 0, 168 if world.H >= 168 else world.H)
    return float(np.mean(g.price(np.zeros(g.steps))) * world.bat.eta_d.mean())


@dataclass
class Policy:
    """``notice``: hours of final prices a prosumer always sees. ``batch``: how many hours are
    posted at once (1 = sliding window, 24 = once a day). ``ends``: what a plan does at the
    end of the known prices: 'value' stored energy, 'free' (worth nothing), 'keep' the level,
    or 'indicative' (follow the ISO's non-binding price forecast beyond the window).
    ``anchor``: 'idle', or 'yesterday' (usage 24 h earlier, bill-neutral when repeated)."""

    notice: int = 24
    batch: int = 1
    ends: str = "value"
    c: float = 0.1
    anchor: str = "idle"
    look: int = 48
    model: str = "pooled"


def simulate(world, pol, v):
    """Run the closed loop. Returns per-hour battery use, extra cost and price records."""
    n, H = world.n, world.hours
    lam = np.zeros(0)                                        # final prices of hours 0, 1, ...
    x = np.zeros((n, H)); wear = np.zeros((n, H)); fixed = np.zeros((n, H))
    level = np.zeros((n, H + 1)); level[:, 0] = world.s0
    old, revision, hint, plans = None, [], None, {}
    known = world.fit_s0.copy() if pol.model == "fitted" else None    # the ISO's level estimate
    for t in range(H):
        s, new = level[:, t], 0
        while len(lam) < t + pol.notice:
            new += pol.batch
            posted = lam[t:]
            steps = max(pol.look - len(posted), pol.batch + 24)
            out, plans[t] = plan(world, t, posted, steps, s if known is None else known,
                                 pol.c, v, pol.model)
            lam, hint = np.append(lam, out[:pol.batch]), out[pol.batch:]
        if new or old is None or pol.ends == "indicative":
            price, end = lam[t:], v
            if pol.ends == "indicative":
                if not new:
                    hint, plans[t] = plan(world, t, lam[t:], pol.look, s if known is None else known,
                                          pol.c, v, pol.model)
                price = np.append(price, hint)
            elif pol.ends == "free":
                end = 0.0
            ref = None
            if pol.anchor == "yesterday":
                back = np.arange(t, t + len(price)) - 24
                assert len(price) <= 24
                ref = np.where(back >= 0, x[:, np.maximum(back, 0)], 0.0)
            px, pw, ps = respond(world.bat, s, price, pol.c, end, pol.ends == "keep", ref)
            if old is not None and new:
                k = min(old.shape[1], px.shape[1])
                revision.append(float(np.abs(px[:, :k] - old[:, :k]).sum() / n))
        x[:, t], wear[:, t], level[:, t + 1] = px[:, 0], pw[:, 0], ps[:, 0]
        if known is not None:
            known = np.clip(known + net_stored(x[:, t], world.fit.eta_c), 0, world.fit.cap)
        px, pw, ps, old = px[:, 1:], pw[:, 1:], ps[:, 1:], px[:, 1:]
    price = lam[:H]
    if pol.anchor == "yesterday":
        extra = np.zeros((n, H))
        for t in range(H):
            back, paid = (x[:, t - 24], extra[:, t - 24]) if t >= 24 else (0.0, 0.0)
            extra[:, t] = price[t] * (x[:, t] - back) + 0.5 * pol.c * (x[:, t] - back) ** 2 + paid
    else:
        extra = price * x + 0.5 * pol.c * x ** 2
    return dict(x=x, wear=wear, extra=extra, level=level, price=price, plans=plans,
                revision=float(np.mean(revision)) if revision else 0.0)


def clairvoyant(world, v, use_credit=0.0, hold_charge=0.0):
    """Least cost with every outage and load known in advance (a true lower bound).

    Optional [H] penalties in cu/kWh: ``use_credit`` is refunded per kWh charged and
    ``hold_charge`` is paid per kWh stored at the end of each hour (bound.py)."""
    qp, H = QP(), world.hours
    x, _, _, s = add_batteries(qp, world.bat, world.s0, H, v)
    qp.linear(x.ravel(), np.tile(-np.broadcast_to(use_credit, (H,)), world.n))
    qp.linear(s.ravel(), np.tile(np.broadcast_to(hold_charge, (H,)), world.n))
    world.realized(0, H).add(qp, list(x))
    return qp.solve().objective + v * world.s0.sum()


def score(world, run, v):
    """Costs over the horizon, energy left in the batteries credited at v. Idle has cost G0."""
    g = world.realized(0, world.hours)
    idle, now = g.cost(np.zeros(world.hours)), g.cost(run["x"].sum(0))
    kept = v * (run["level"][:, -1] - run["level"][:, 0])
    cum = np.cumsum(run["extra"] + run["wear"], axis=1)      # extra cost so far, per prosumer
    return dict(idle=idle, saving=idle - now - run["wear"].sum() + kept.sum(),
                profit=run["extra"].sum() - (now - idle),
                eue=g.eue(run["x"].sum(0)) - g.eue(np.zeros(world.hours)),
                worst_final=float(cum[:, -1].max()), worst_ever=float(cum.max()),
                worse_off=float(np.mean(cum[:, -1] > 1e-3)), revision=run["revision"])
