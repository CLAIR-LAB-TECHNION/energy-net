"""
General prosumers (PartEC-type): base, shiftable and curtailable load, battery,
rooftop PV and a dispatchable generator, on one day of T intervals.

Net metered position (+ import, - export), PartEC Eqs. (1)-(5):

    q_t = base_t + flex_t + curt_t + up_t - down_t - a_t - pv_t - g_t + c_t - d_t

    up_t, down_t   flexible energy added to / removed from interval t (down_t <= flex_t)
    E_t = E_{t-1} - up_t + down_t,  E_0 = E_T = 0, |E_t| <= flex_cap
                   (deferred flexible energy still to be served; PartEC Eq. 2)
    a_t in [0, curt_t]                   curtailed load
    c_t, d_t, s_t                        battery charge, discharge, level
    g_t in [0, gen_cap]                  dispatchable generation

Private cost (cu), PartEC Eq. (6) plus battery wear and fuel:

    f = sum_t theta_lin |E_t| + theta_quad/2 E_t^2 + phi_lin a_t + phi_quad/2 a_t^2
        + wear (c_t + d_t) + gen_lin g_t + gen_quad/2 g_t^2

Every constraint is linear and every cost convex, so the cost of a net position,
f(q) = min{private cost : plan feasible with net position q}, is convex
(partial minimization; n0 THEORY.md, Lemma 0), and polyhedral when all quadratic
coefficients are 0.
"""

from dataclasses import dataclass, replace

import numpy as np

from .qp import QP


@dataclass(frozen=True)
class Prosumer:
    base: np.ndarray            # [T] inflexible load, kWh per interval
    flex: np.ndarray            # [T] scheduled shiftable load, kWh per interval
    curt: np.ndarray            # [T] scheduled curtailable load, kWh per interval
    pv: np.ndarray              # [T] rooftop generation, kWh per interval
    flex_cap: float = 0.0       # max deferred flexible energy |E_t|, kWh
    flex_rate: float = 0.0      # max flexible energy added in one interval, kWh
    theta_lin: float = 0.0      # cu per kWh of |E_t| per interval
    theta_quad: float = 0.0     # cu per kWh^2 of E_t per interval
    phi_lin: float = 0.0        # cu per curtailed kWh
    phi_quad: float = 0.0       # cu per curtailed kWh^2
    bat_cap: float = 0.0        # kWh
    bat_rate_c: float = 0.0     # kWh per interval
    bat_rate_d: float = 0.0     # kWh per interval
    eta_c: float = 1.0
    eta_d: float = 1.0
    bat_init: float = 0.0       # kWh, start level = minimum end level
    wear: float = 0.0           # cu per kWh charged or discharged
    gen_cap: float = 0.0        # kWh per interval
    gen_lin: float = 0.0        # cu per kWh
    gen_quad: float = 0.0       # cu per kWh^2

    @property
    def t_steps(self) -> int:
        return int(np.asarray(self.base).size)

    @property
    def scheduled(self) -> np.ndarray:
        """Net position with no flexibility used (no shift, curtailment, battery or generator)."""
        return (np.asarray(self.base) + self.flex + self.curt - self.pv).astype(float)

    def with_(self, **kwargs) -> "Prosumer":
        return replace(self, **kwargs)


@dataclass
class Handles:
    """Indices of one prosumer's variables inside a QP."""

    q: np.ndarray
    up: np.ndarray
    down: np.ndarray
    level: np.ndarray       # E
    level_abs: np.ndarray   # >= |E| (empty if theta_lin == 0)
    curt: np.ndarray
    charge: np.ndarray
    discharge: np.ndarray
    soc: np.ndarray
    gen: np.ndarray


def add_prosumer(qp: QP, p: Prosumer) -> Handles:
    """Add one prosumer's devices and private cost to ``qp``; return its variable handles."""
    t = p.t_steps
    zero = np.zeros(0, dtype=int)
    has_flex = p.flex_cap > 0 and (np.any(np.asarray(p.flex) > 0) or p.flex_rate > 0)
    has_curt = np.any(np.asarray(p.curt) > 0)
    has_bat = p.bat_cap > 0 and (p.bat_rate_c > 0 or p.bat_rate_d > 0)
    has_gen = p.gen_cap > 0

    q = qp.var(t)
    terms = [(q, 1.0)]
    rhs = p.scheduled
    up = down = level = level_abs = curt = charge = discharge = soc = gen = zero
    if has_flex:
        up = qp.var(t, 0.0, p.flex_rate)
        down = qp.var(t, 0.0, np.asarray(p.flex, float))
        level = qp.var(t, -p.flex_cap, p.flex_cap)
        # E_t - E_{t-1} + up_t - down_t = 0 (E_0 = 0) and E_T = 0
        qp.eq([(level[:1], 1.0), (up[:1], 1.0), (down[:1], -1.0)], 0.0)
        if t > 1:
            qp.eq([(level[1:], 1.0), (level[:-1], -1.0), (up[1:], 1.0), (down[1:], -1.0)], 0.0)
        qp.eq([(level[-1:], 1.0)], 0.0)
        if p.theta_lin > 0:
            level_abs = qp.var(t, 0.0)
            qp.le([(level, 1.0), (level_abs, -1.0)], 0.0)
            qp.le([(level, -1.0), (level_abs, -1.0)], 0.0)
            qp.linear(level_abs, p.theta_lin)
        if p.theta_quad > 0:
            qp.square(level, p.theta_quad)
        terms += [(up, -1.0), (down, 1.0)]
    if has_curt:
        curt = qp.var(t, 0.0, np.asarray(p.curt, float))
        qp.linear(curt, p.phi_lin)
        if p.phi_quad > 0:
            qp.square(curt, p.phi_quad)
        terms.append((curt, 1.0))
    if has_bat:
        charge = qp.var(t, 0.0, p.bat_rate_c)
        discharge = qp.var(t, 0.0, p.bat_rate_d)
        soc = qp.var(t, 0.0, p.bat_cap)
        # s_t - s_{t-1} - eta_c c_t + d_t / eta_d = 0, s_0 = bat_init, s_T >= bat_init
        qp.eq([(soc[:1], 1.0), (charge[:1], -p.eta_c), (discharge[:1], 1.0 / p.eta_d)], p.bat_init)
        if t > 1:
            qp.eq([(soc[1:], 1.0), (soc[:-1], -1.0), (charge[1:], -p.eta_c),
                   (discharge[1:], 1.0 / p.eta_d)], 0.0)
        qp.le([(soc[-1:], -1.0)], -p.bat_init)
        qp.linear(np.concatenate([charge, discharge]), p.wear)
        terms += [(charge, -1.0), (discharge, 1.0)]
    if has_gen:
        gen = qp.var(t, 0.0, p.gen_cap)
        qp.linear(gen, p.gen_lin)
        if p.gen_quad > 0:
            qp.square(gen, p.gen_quad)
        terms.append((gen, 1.0))
    # q - up + down + a + g - c + d = scheduled
    qp.eq(terms, rhs)
    return Handles(q, up, down, level, level_abs, curt, charge, discharge, soc, gen)


def private_cost(p: Prosumer, h: Handles, x: np.ndarray) -> float:
    """f_i evaluated at a solved plan (the plan's private cost)."""
    cost = 0.0
    if h.level.size:
        e = x[h.level]
        cost += p.theta_lin * np.abs(e).sum() + 0.5 * p.theta_quad * (e ** 2).sum()
    if h.curt.size:
        a = x[h.curt]
        cost += p.phi_lin * a.sum() + 0.5 * p.phi_quad * (a ** 2).sum()
    if h.charge.size:
        cost += p.wear * (x[h.charge].sum() + x[h.discharge].sum())
    if h.gen.size:
        g = x[h.gen]
        cost += p.gen_lin * g.sum() + 0.5 * p.gen_quad * (g ** 2).sum()
    return float(cost)


# ------------------------------------------------------------------ populations
def sample_prosumers(load: np.ndarray, pv: np.ndarray, battery, seed: int = 0,
                     wear: float = 0.01, flex_share=(0.10, 0.25), curt_share=(0.05, 0.15),
                     gen_share: float = 0.1, mix=None) -> list:
    """Split each household's load into base / shiftable / curtailable parts (PartEC).

    ``load``, ``pv`` are [N, T] for one day; ``battery`` a BatteryFleet. ``mix`` may
    switch device classes off: a dict with keys 'flex', 'curt', 'battery', 'gen', 'pv'
    mapping to False. Parameters are drawn once per prosumer from ``seed`` (so the same
    seed gives the same households on every day).
    """
    mix = {} if mix is None else dict(mix)
    n, t = load.shape
    rng = np.random.default_rng([seed, 11])
    fs = rng.uniform(*flex_share, n)
    cs = rng.uniform(*curt_share, n)
    theta_lin = rng.uniform(0.002, 0.02, n)       # cu per kWh deferred per interval
    theta_quad = rng.uniform(0.0, 0.02, n)
    phi_lin = rng.uniform(0.3, 0.8, n)            # cu per curtailed kWh
    phi_quad = rng.uniform(0.5, 3.0, n)
    has_gen = rng.random(n) < gen_share
    gen_cap = rng.uniform(0.3, 0.8, n)
    gen_lin = rng.uniform(0.3, 0.6, n)
    gen_quad = rng.uniform(0.0, 0.2, n)
    out = []
    for i in range(n):
        flex = fs[i] * load[i] if mix.get("flex", True) else np.zeros(t)
        curt = cs[i] * load[i] if mix.get("curt", True) else np.zeros(t)
        base = load[i] - flex - curt
        energy = float(flex.sum())
        bat = mix.get("battery", True)
        g = mix.get("gen", True) and bool(has_gen[i])
        out.append(Prosumer(
            base=base, flex=flex, curt=curt,
            pv=(pv[i] if mix.get("pv", True) else np.zeros(t)).astype(float),
            flex_cap=0.5 * energy, flex_rate=max(energy / 4.0, 1e-9) if energy > 0 else 0.0,
            theta_lin=float(theta_lin[i]), theta_quad=float(theta_quad[i]),
            phi_lin=float(phi_lin[i]), phi_quad=float(phi_quad[i]),
            bat_cap=float(battery.capacity[i]) if bat else 0.0,
            bat_rate_c=float(battery.charge_rate[i]) if bat else 0.0,
            bat_rate_d=float(battery.discharge_rate[i]) if bat else 0.0,
            eta_c=float(battery.charge_efficiency[i]), eta_d=float(battery.discharge_efficiency[i]),
            bat_init=float(battery.initial[i]) if bat else 0.0, wear=wear,
            gen_cap=float(gen_cap[i]) if g else 0.0, gen_lin=float(gen_lin[i]),
            gen_quad=float(gen_quad[i])))
    return out
