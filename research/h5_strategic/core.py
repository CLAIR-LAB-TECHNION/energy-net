"""
H5: the anchored tariff when prosumers plan many days ahead.

Symbols (THEORY.md): prosumer i has net load n_i, battery schedule b_i and usage q_i = n_i + b_i,
the only thing the meter shows (kWh per hour). nhat_i is the ISO's baseline, p0 the old flat
price, p the posted price and v = p - p0 its difference from the old price (cu/kWh).

    bill_i(q) = p0.q + a [ v.(q - nhat_i) + c/2 |q - nhat_i|^2 ] - m
    a in (0, 1]  power: the part of the value of a change that is passed on to the prosumer
    c            curvature (cu/kWh^2),      m   flat discount (cu/day)

On a measuring day a prosumer is back on the old tariff, and its reading corrects its baseline:
    nhat_i = frozen_i + w own_i + (1 - w) peers_i
    frozen_i  weather regression on days before the program was announced
    own_i     mean of (reading - frozen) over its last ``window`` measuring days
    peers_i   the same for its group, without itself, scaled to its size (0 without groups)
A prosumer that looks ahead therefore plans its battery on measuring days as well.
"""

from dataclasses import dataclass

import numpy as np

from energy_net.market import make_synthetic_market
from energy_net.market.exact_outages import ExactOutages, OutageChain
from research.n0_prosumer_model.batteries import Batteries, hourly
from research.n0_prosumer_model.qp import QP

P0, T = 0.30, 24


class World:
    """``days`` program days after ``history`` days that nobody could anticipate mattered.

    drift: standard deviation of log consumption after one year, per prosumer. Half of the
    variance is a daily random walk, half comes from rare jumps (a new device, a new tenant).
    wear: multiplies the battery wear cost (mean 0.0125 cu per kWh charged or discharged)."""

    def __init__(self, seed, n=20, days=120, share=0.3, drift=0.25, wear=1.0, history=28,
                 jumps_per_year=0.5):
        total = history + days
        m = make_synthetic_market(n_prosumers=n, days=total, seed=seed, units_per_class=2,
                                  prosumer_energy_share=share)
        rng = np.random.default_rng([seed, 91])
        walk = rng.standard_normal((n, total)) * drift * np.sqrt(0.5 / 365)
        jump = (rng.random((n, total)) < jumps_per_year / 365) * rng.choice([-1., 1.], (n, total))
        level = np.exp(np.cumsum(walk + jump * drift * np.sqrt(0.5 / jumps_per_year), axis=1))
        level /= level[:, [history // 2]]
        inputs = [m.day_inputs(k) for k in range(total)]
        load = np.stack([hourly(l) for l, _, _ in inputs], 1) * level[:, :, None]
        n_all = load - np.stack([hourly(pv) for _, pv, _ in inputs], 1)           # [N, days, T]
        base = np.stack([hourly(b) for _, _, b in inputs])
        clear = np.array([m.population.day(k)[1].sum() for k in range(total)])
        sun = np.stack([np.ones(total), clear / clear.max()], 1)                  # weather index
        h = slice(0, history)
        fit = np.linalg.solve(sun[h].T @ sun[h] + np.diag([1e-6, 0.05]),
                              np.einsum("dk,idt->ikt", sun[h], n_all[:, h]).transpose(1, 0, 2)
                              .reshape(2, -1)).reshape(2, n, T)
        self.frozen = np.einsum("dk,kit->idt", sun[history:], fit)
        self.net, self.base = n_all[:, history:], base[history:]
        self.size = np.abs(n_all[:, h]).sum((1, 2))
        noise = 0.03 * rng.standard_normal((total, 1)) + 0.02 * rng.standard_normal((total, T))
        self.base_forecast = (base * (1 + noise))[history:]
        chain = OutageChain(m.fleet, total, seed)
        self.p_down = chain.p_down[history:]
        self.nominal = [hourly(m.fleet.nominal_capacity(k, 48)) for k in range(history, total)]
        b = m.population.battery
        self.bat = Batteries(b.capacity, 2 * b.charge_rate, 2 * b.discharge_rate,
                             b.charge_efficiency, b.discharge_efficiency,
                             0.01 * wear * rng.uniform(0.5, 2.0, n))
        self.s0 = b.capacity * rng.uniform(0.2, 0.8, n)
        self.wear_guess = 0.0125 * wear                     # what the ISO believes
        self.fleet, self.n, self.days, self.seed = m.fleet, n, days, seed
        self.grids = [ExactOutages(m.fleet, 0, T, self.base[d], self.p_down[d], self.nominal[d])
                      for d in range(days)]
        self.segments = [g.segments() for g in self.grids]  # they do not depend on the load
        old = self.net.sum(0)
        self.old_cost = np.array([g.cost(x) for g, x in zip(self.grids, old)])
        self.old_eue = np.array([g.eue(x) for g, x in zip(self.grids, old)])


@dataclass(frozen=True)
class Design:
    """What the ISO fixes before the program (module docstring). ``every`` = days between two
    measuring days of a prosumer (0 = never), ``group`` = size of a peer group (0 = none),
    ``known`` = the true net load is the baseline (a separate battery meter)."""

    every: int = 0
    w: float = 1.0
    window: int = 5
    group: int = 0
    power: float = 1.0
    c: float = 0.1
    known: bool = False


class Schedule:
    """Who is measured when, and which readings each baseline uses."""

    def __init__(self, world, design):
        n, days = world.n, world.days
        rng = np.random.default_rng([world.seed, 17])
        self.measured = np.zeros((n, days), bool)
        if design.every:
            for i, start in enumerate(rng.integers(0, design.every, n)):
                self.measured[i, start::design.every] = True
        # epoch[i, d]: number of measuring days of i before day d
        self.epoch = np.cumsum(self.measured, 1) - self.measured
        order = rng.permutation(n)
        size = design.group or n
        self.group = np.empty(n, int)
        self.group[order] = np.arange(n) // size
        self.peer = np.zeros((n, n))                        # peer[i, j]: weight of own_j in i
        if design.group:
            for i in range(n):
                js = np.flatnonzero((self.group == self.group[i]) & (np.arange(n) != i))
                self.peer[i, js] = world.size[i] / world.size[js].sum()

    def own(self, i, reading, design):
        """[days, T] own correction from the [days, T] array reading - frozen."""
        r = reading[self.measured[i]]
        total = np.vstack([np.zeros((1, T)), np.cumsum(r, 0)])
        e = np.arange(len(r) + 1)
        return ((total - total[np.maximum(e - design.window, 0)]) / design.window)[self.epoch[i]]


def prices(world, design, baseline_total, days=None):
    """[days, T] v = p - p0 (price_day for every day)."""
    return np.array([price_day(world, design, baseline_total[d], d)[0]
                     for d in (range(world.days) if days is None else days)])


def price_day(world, design, baseline_total, d):
    """([T] v, [T] planned battery use of the fleet) of day d. The ISO plans one battery of the
    fleet's size against the grid cost, for a fleet that receives the part ``power`` of the
    value."""
    bat, a = world.bat.pooled(), design.power
    qp = QP()
    ch, dis = qp.var(T, 0, bat.rate_c[0]), qp.var(T, 0, bat.rate_d[0])
    s, b = qp.var(T, 0, bat.cap[0]), qp.var(T)
    qp.eq([(b, 1.0), (ch, -1.0), (dis, 1.0)], 0.0)
    rhs = np.zeros(T)
    rhs[0] = 0.5 * bat.cap[0]
    prev = np.roll(s, 1)
    coef = np.full(T, -1.0)
    coef[0] = 0.0                                           # the day starts and ends half full
    qp.eq([(s, 1.0), (prev, coef), (ch, -bat.eta_c[0]), (dis, 1 / bat.eta_d[0])], rhs)
    qp.eq([(s[-1:], 1.0)], 0.5 * bat.cap[0])
    qp.linear(np.concatenate([ch, dis]), world.wear_guess / a)
    qp.linear(b, (1 / a - 1) * P0)
    qp.square(b, design.c / world.n)
    add_grid(qp, world.segments[d], world.base_forecast[d] + baseline_total, b,
             bat.rate_d[0], bat.rate_c[0])
    sol = qp.solve(1e-7)
    return sol.sensitivity["balance"] - P0, sol.x[b]


def add_grid(qp, segments, load, b, down, up):
    """Add G(load + b) for a schedule b in [-down, up]. Only the pieces of G that such a load can
    reach become variables. The cheaper ones are always used in full, so this is exact."""
    lo, hi = np.maximum(load - down, 0.0), np.maximum(load + up, 0.0) + 1e-6
    lengths, slopes = [], []
    for t, (length, slope) in enumerate(segments):
        edge = np.concatenate([[0.0], np.cumsum(length)])
        part = np.minimum(edge[1:], hi[t]) - np.maximum(edge[:-1], lo[t])
        lengths.append(part[part > 0])
        slopes.append(slope[part > 0])
    spill = qp.var(T, 0.0)
    terms = [(b, -1.0), (spill, -1.0)]
    for j in range(max(map(len, lengths))):
        piece = qp.var(T, 0.0, np.array([x[j] if j < len(x) else 0.0 for x in lengths]))
        qp.linear(piece, np.array([x[j] if j < len(x) else 0.0 for x in slopes]))
        terms.append((piece, 1.0))
    qp.eq(terms, load - lo, name="balance")


@dataclass
class Response:
    b: np.ndarray           # [days, T] battery schedule (kWh)
    wear: np.ndarray        # [days] wear cost (cu)
    own: np.ndarray         # [days, T] own correction that results


def respond(world, design, sched, i, v, peers, plan="day", influence=None, guess=None):
    """One prosumer's exact cost minimizer over the whole program, for given prices.

    plan = "day":   every day on its own. The battery ends each day at its starting level, and
                    the effect on later baselines is ignored.
    plan = "whole": all days together, with the effect of measuring days on its own baselines.
    plan = "rule":  every day on its own, but measuring days are valued with ``guess``
                    ([days, T], past prices only) as the price of all days they affect.
    peers [days, T]: the part of the baseline that comes from others.
    influence: (linear, quadratic) [epochs, T] extra cost of the own correction, used by
    coalitions for the effect on the other members' bills.
    """
    days, bat, meas = world.days, world.bat, sched.measured[i]
    H = days * T
    qp = QP()
    ch, dis = qp.var(H, 0, bat.rate_c[i]), qp.var(H, 0, bat.rate_d[i])
    s = qp.var(H, 0, bat.cap[i])
    first = np.zeros(H)
    first[0] = 1.0
    qp.eq([(s, 1.0), (np.roll(s, 1), first - 1.0), (ch, -bat.eta_c[i]), (dis, 1 / bat.eta_d[i])],
          first * world.s0[i])
    if plan == "whole":
        qp.le([(s[-1:], -1.0)], -world.s0[i])
    else:
        qp.eq([(s[T - 1::T], 1.0)], world.s0[i])
    qp.linear(ch, bat.wear[i] + P0)
    qp.linear(dis, bat.wear[i] - P0)
    ch, dis = ch.reshape(days, T), dis.reshape(days, T)
    a, c, w = design.power, design.c, design.w
    u = world.net[i] - (world.net[i] if design.known else world.frozen[i])  # what frozen misses
    fixed = sched.own(i, u, design) if design.every else np.zeros((days, T))
    prog = np.flatnonzero(~meas)
    z = qp.var(prog.size * T).reshape(prog.size, T)         # q - nhat on program days
    terms = [(z.ravel(), 1.0), (ch[prog].ravel(), -1.0), (dis[prog].ravel(), 1.0)]
    rhs = u[prog] - peers[prog]
    if design.every:
        rhs = rhs - w * fixed[prog]
    mdays = np.flatnonzero(meas)
    if plan == "whole" and mdays.size and (w > 0 or influence is not None):
        # o[e]: how much battery use on the last measuring days moved the own correction
        # (only for epochs that a bill uses, or for all of them inside a coalition)
        epochs, row = np.unique(sched.epoch[i][prog], return_inverse=True)
        if influence is not None:
            epochs, row = np.arange(mdays.size + 1), sched.epoch[i][prog]
        o = qp.var(epochs.size * T).reshape(-1, T)
        for k, e in enumerate(epochs):
            use = mdays[max(e - design.window, 0):e]
            qp.eq([(o[k], 1.0)] + [(ch[j], -1 / design.window) for j in use]
                  + [(dis[j], 1 / design.window) for j in use], 0.0)
        terms.append((o[row].ravel(), w))
        if influence is not None:
            lin, quad = influence
            qp.linear(o.ravel(), lin.ravel())
            qp.square(o.ravel(), np.repeat(quad, T))
    if plan == "rule" and w > 0:
        for k, j in enumerate(mdays):                       # number of full days it counts for
            e = sched.epoch[i][prog]
            left = ((e > k) & (e <= k + design.window)).sum() / design.window
            y = qp.var(T)
            qp.eq([(y, 1.0), (ch[j], -w), (dis[j], w)], 0.0)
            qp.linear(y, -a * left * guess[j])
            qp.square(y, a * left * c)
    qp.eq(terms, rhs.ravel())
    qp.linear(z.ravel(), a * v[prog].ravel())
    qp.square(z.ravel(), a * c)
    x = qp.solve(1e-7).x
    b = x[ch] - x[dis]
    own = sched.own(i, u + b, design) if design.every else np.zeros((days, T))
    return Response(b, (x[ch] + x[dis]).sum(1) * bat.wear[i], own)


def corrections(sched, design, own):
    """(peers part, whole correction) of every baseline, [N, days, T]."""
    peers = (1 - design.w) * np.einsum("ij,jdt->idt", sched.peer, own)
    return peers, peers + design.w * own


def start(world, design):
    """Baselines and prices when every measuring-day reading is a net load (b = 0)."""
    sched = Schedule(world, design)
    u = world.net - world.frozen
    own = np.stack([sched.own(i, u[i], design) for i in range(world.n)]) if design.every \
        else np.zeros_like(u)
    return sched, own, prices(world, design, baseline(world, design, sched, own).sum(0))


def baseline(world, design, sched, own):
    if design.known:
        return world.net
    return world.frozen + (corrections(sched, design, own)[1] if design.every else 0.0)


def past_mean(v, meas_free=14):
    """[days, T] mean of v over the previous two weeks (day 0: its own price)."""
    out = np.empty_like(v)
    for d in range(len(v)):
        out[d] = v[max(d - meas_free, 0):d].mean(0) if d else v[0]
    return out


def play(world, design, behaviour, rounds=3, coalition=(), tilt=0.0):
    """Let everyone respond, let the ISO reprice, and repeat. Returns the last outcome.

    behaviour: [N] list of "day", "rule" or "whole". The members of ``coalition`` plan "whole"
    and count each other's bills. ``tilt``: the coalition plans as if price differences were
    (1 + tilt) times larger, a crude way to let it use its effect on the price."""
    n = world.n
    sched, own, v = start(world, design)
    members = np.zeros(n, bool)
    members[list(coalition)] = True
    looks_ahead = any(k != "day" for k in behaviour) and design.every > 0
    resp, gap = [None] * n, 0.0
    for r in range(rounds if looks_ahead else 1):
        if r:
            new = prices(world, design, baseline(world, design, sched, own).sum(0))
            gap = float(np.abs(new - v).mean())
            v = 0.5 * (v + new)
        guess = past_mean(v)
        for i in range(n):
            peers = corrections(sched, design, own)[0][i]
            kind = "whole" if members[i] else behaviour[i]
            seen = v * (1 + tilt) if members[i] else v
            extra = _influence(world, design, sched, i, seen, own, resp, members) \
                if members[i] and design.group and r else None
            resp[i] = respond(world, design, sched, i, seen, peers, kind, extra, guess)
            own[i] = resp[i].own
    if tilt:                                                # program days at the true prices
        for i in np.flatnonzero(members):
            resp[i] = _finish(world, design, sched, i, v, corrections(sched, design, own)[0][i],
                              resp[i])
    return score(world, design, sched, v, resp, own, gap)


def _influence(world, design, sched, i, v, own, resp, members):
    """Extra cost, as a function of o_i, of the other members' bills: their baseline moves by
    k (o_i - o_i_now) with k = (1 - w) peer[j, i]."""
    E = sched.measured[i].sum() + 1
    lin, quad = np.zeros((E, T)), np.zeros(E)
    base = baseline(world, design, sched, own)
    u = world.net[i] - world.frozen[i]
    now = own[i] - sched.own(i, u, design)                  # today's o_i, by day
    for j in np.flatnonzero(members & (sched.peer[:, i] > 0)):
        k = (1 - design.w) * sched.peer[j, i]
        on = ~sched.measured[j]
        zj = world.net[j] + resp[j].b - base[j]
        slope = -design.power * k * (v + design.c * (zj + k * now))
        for e in range(E):
            use = on & (sched.epoch[i] == e)
            lin[e] += slope[use].sum(0)
            quad[e] += design.power * design.c * k * k * use.sum()
    return lin, quad


def _finish(world, design, sched, i, v, peers, old):
    """Keep the measuring days, respond to the true price day by day on the others."""
    import copy
    frozen_own = old.own
    w = copy.copy(world)
    w.frozen = world.frozen.copy()
    w.frozen[i] = world.frozen[i] + design.w * frozen_own + peers
    r = respond(w, Design(power=design.power, c=design.c), Schedule(w, Design()), i, v,
                np.zeros_like(peers), "day")
    m = sched.measured[i]
    r.b[m], r.wear[m], r.own = old.b[m], old.wear[m], old.own
    return r


def bill_changes(world, design, sched, v, resp, own):
    """(schedules b, wear, baselines, program days, bills minus the old bills) of everyone."""
    b = np.stack([r.b for r in resp])
    wear = np.stack([r.wear for r in resp])
    nhat = baseline(world, design, sched, own)
    z = world.net + b - nhat
    on = ~sched.measured
    var = design.power * ((z * v).sum(2) + 0.5 * design.c * (z ** 2).sum(2)) * on   # [N, days]
    return b, wear, nhat, on, P0 * b.sum(2) + var


def score(world, design, sched, v, resp, own, gap=0.0):
    """All totals per prosumer and day. extra = total cost minus cost under the old tariff."""
    b, wear, nhat, on, bills = bill_changes(world, design, sched, v, resp, own)
    total = b.sum(0)
    load = world.net.sum(0) + total
    cost = np.array([g.cost(x) for g, x in zip(world.grids, load)])
    eue = np.array([g.eue(x) for g, x in zip(world.grids, load)])
    n, days = world.n, world.days
    honest_own = np.stack([sched.own(i, world.net[i] - world.frozen[i], design) for i in range(n)]) \
        if design.every else np.zeros_like(own)
    moved = corrections(sched, design, own - honest_own)[1] if design.every else own * 0
    return dict(extra=(bills + wear).sum(1) / days,
                profit=float((bills.sum() - (cost - world.old_cost).sum()) / (n * days)),
                gain=float((world.old_cost - cost).sum() - wear.sum()) / (n * days),
                eue=float((eue - world.old_eue).mean()), old_eue=float(world.old_eue.mean()),
                moved=float(np.abs(moved * on[:, :, None]).sum() / max(on.sum(), 1)),
                error=float(np.abs((nhat - world.net) * on[:, :, None]).sum() / max(on.sum(), 1)),
                gap=gap, b=b, v=v, nhat=nhat, on=on)
