"""
H5 with thousands of prosumers that all plan (design and rules: LARGE_MARKET.md).

    python -m research.h5_strategic.large_market --n 10000 --seed 0 --share 0.3 --workers 32
    python -m research.h5_strategic.large_market --table

Prosumers meet only through totals: the ISO needs the sum of all baselines to set prices, and
the grid needs the sum of all loads. So they are created and solved in blocks of 50, and only
sums travel between processes. Memory does not grow with the number of prosumers. With at most
50 prosumers the market is the same as ``core.World`` (tested).

A case is "design:behaviour".
Designs
  known      the true net load is the baseline (a separate battery meter), the reference
  frozen     readings from before the program only
  learn      frozen baselines, but the ISO adds the average error of its load forecast over the
             last 7 days before it sets a price. Prices then react to what prosumers did
  own30      the baseline follows own readings, taken on one day in every 30
  wait       frozen, and after a move 28 days on the old tariff set a new baseline
Behaviours
  day        every day on its own
  rule       one-day plans that value a measuring day at past prices
  whole      the whole program at once, with prices and net loads known in advance
  mix        one third of each
  cK*X       (learn only) the first K% of the prosumers form a coalition that plans as if price
             differences were X times larger. The others plan "whole"

Scenario "stay": everybody has a history and stays. Scenario "move": 10% of the prosumers per
year are replaced by new ones behind the same meter and battery, and the consumption of all
prosumers together drifts by 5% per year (one standard deviation).

Grid "tight": the grid of core.World, about 140 hours with a possible shortage per year under
the old tariff. Grid "standard": more and smaller plants and more reserve, about 2 such hours.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

from energy_net.market.exact_outages import ExactOutages, OutageChain
from energy_net.market.factory import synthetic_system
from energy_net.market.population import make_synthetic_population
from research.h5_strategic import core
from research.h5_strategic.core import P0, T, Design
from research.n0_prosumer_model.batteries import Batteries, hourly

OUT = Path(__file__).parent / "results" / "large"
BLOCK, HISTORY, WAIT, LAG = 50, 28, 28, 7
MOVE_RATE, COMMON_DRIFT = 0.10, 0.05                        # per year, scenario "move"
GRIDS = {"tight": dict(units_per_class=2, reserve_margin=1.1),
         "standard": dict(units_per_class=4, reserve_margin=1.4)}
DESIGNS = {
    "known": Design(known=True),
    "frozen": Design(),
    "learn": Design(),
    "own30": Design(every=30),
    "wait": Design(every=10 ** 6, window=WAIT),
}
CASES = {
    "stay": ["known:day", "frozen:day", "frozen:whole", "frozen:mix", "learn:day", "learn:whole",
             "own30:day", "own30:rule", "own30:whole", "own30:mix"],
    "move": ["known:day", "frozen:day", "frozen:whole", "frozen:mix", "learn:day", "learn:whole",
             "own30:day", "own30:rule", "own30:whole", "own30:mix",
             "wait:day", "wait:rule", "wait:whole", "wait:mix"],
}
COALITION = [f"learn:c{k}*{x}" for k in (1, 10, 50) for x in (0.5, 0.75, 1.25, 1.5)]


# ------------------------------------------------------------------ one block of prosumers
class Block:
    """Prosumers BLOCK*k ... of the market ``spec``. The same random draws as core.World."""

    def __init__(self, spec, k, sun=None):
        n_all, days, seed, private, _, scenario, _ = spec
        n, total = min(BLOCK, n_all - BLOCK * k), HISTORY + days
        self.n, self.days, self.seed, self.k = n, days, seed, k
        tag = [] if k == 0 and private == 0 else [k, private]
        clearness = np.clip(np.random.default_rng([seed, 7]).beta(5.0, 1.5, total), 0.05, 1.0)
        pop = make_synthetic_population(n, total, seed=[seed, 41, *tag] if tag else seed,
                                        clearness=clearness)
        rng = np.random.default_rng([seed, 91, *tag])
        walk = rng.standard_normal((n, total)) * 0.25 * np.sqrt(0.5 / 365)
        jump = (rng.random((n, total)) < 0.5 / 365) * rng.choice([-1., 1.], (n, total))
        level = np.exp(np.cumsum(walk + jump * 0.25 * np.sqrt(0.5 / 0.5), axis=1))
        level /= level[:, [HISTORY // 2]]
        self.base_noise = 0.03 * rng.standard_normal((total, 1)) \
            + 0.02 * rng.standard_normal((total, T))        # public: used from block 0 only
        load, self.moved_in = pop.load, np.full(n, days)
        if scenario == "move":
            together = np.cumsum(np.random.default_rng([seed, 92]).standard_normal(total))
            level = level * np.exp((together - together[HISTORY // 2]) * COMMON_DRIFT
                                   / np.sqrt(365))
            mover = np.random.default_rng([seed, 93, k, private])
            day = mover.integers(0, days, n)
            moves = mover.random(n) < MOVE_RATE * days / 365
            new = make_synthetic_population(n, total, seed=[seed, 43, k, private],
                                            clearness=clearness).load
            load = load.copy()
            for i in np.flatnonzero(moves):
                load[i, (HISTORY + day[i]) * 48:] = new[i, (HISTORY + day[i]) * 48:]
            self.moved_in[moves] = day[moves]
        self.energy, self.half_hour_net = pop.load.sum(), (pop.load - pop.pv).sum(0)
        self.sun_seen = pop.pv.reshape(n, total, -1).sum((0, 2))
        day_shape = lambda x: hourly(x.reshape(n, total, -1))
        net = day_shape(load) * level[:, :, None] - day_shape(pop.pv)
        b = pop.battery
        self.bat = Batteries(b.capacity, 2 * b.charge_rate, 2 * b.discharge_rate,
                             b.charge_efficiency, b.discharge_efficiency,
                             0.01 * rng.uniform(0.5, 2.0, n))
        self.s0 = b.capacity * rng.uniform(0.2, 0.8, n)
        if sun is None:                                     # first pass: only totals are needed
            return
        x = np.stack([np.ones(total), sun / sun.max()], 1)
        h = slice(0, HISTORY)
        fit = np.linalg.solve(x[h].T @ x[h] + np.diag([1e-6, 0.05]),
                              np.einsum("dk,idt->ikt", x[h], net[:, h]).transpose(1, 0, 2)
                              .reshape(2, -1)).reshape(2, n, T)
        self.frozen = np.einsum("dk,kit->idt", x[HISTORY:], fit)
        self.net, self.size = net[:, HISTORY:], np.abs(net[:, h]).sum((1, 2))


class Meters(core.Schedule):
    """Measuring days of one block."""

    def __init__(self, block, name):
        design = DESIGNS[name]
        super().__init__(block, design)
        if name == "own30" and block.k:
            first = np.random.default_rng([block.seed, 17, block.k]).integers(0, design.every, block.n)
            self.measured[:] = (np.arange(block.days) - first[:, None]) % design.every == 0
        if name == "wait":
            since = np.arange(block.days) - block.moved_in[:, None]
            self.measured[:] = (since >= 0) & (since < WAIT)
        self.epoch = np.cumsum(self.measured, 1) - self.measured


def totals(a):
    spec, k = a
    b = Block(spec, k)
    return dict(energy=b.energy, half_hour_net=b.half_hour_net, sun=b.sun_seen, cap=b.bat.cap.sum(),
                rate_c=b.bat.rate_c.sum(), rate_d=b.bat.rate_d.sum(), eta_c=b.bat.eta_c.sum(),
                eta_d=b.bat.eta_d.sum(), wear=b.bat.wear.sum())


def plan_of(behaviour, index):
    """(plan, factor on price differences) of prosumer ``index``; see the module docstring."""
    if behaviour == "mix":
        return ("day", "rule", "whole")[index % 3], 1.0
    return behaviour, 1.0


def answer(a):
    """All prosumers of a block respond to the prices v. v = None: every battery rests."""
    spec, k, sun, name, behaviour, v = a
    block, design = Block(spec, k, sun), DESIGNS[name]
    sched = Meters(block, name)
    nothing = np.zeros((block.days, T))
    factor = np.ones(block.n)
    if behaviour[0] == "c":                                 # the first K% exaggerate prices
        size, x = behaviour[1:].split("*")
        factor[BLOCK * k + np.arange(block.n) < float(size) / 100 * spec[0]] = float(x)
        behaviour = "whole"
    guess = core.past_mean(v) if v is not None and behaviour in ("rule", "mix") else None
    resp = []
    for i in range(block.n):
        if v is None:
            u = block.net[i] - block.frozen[i]
            own = sched.own(i, u, design) if design.every else nothing
            resp.append(core.Response(nothing, nothing[:, 0], own))
        else:
            plan = plan_of(behaviour, BLOCK * k + i)[0]
            resp.append(core.respond(block, design, sched, i, v * factor[i], nothing, plan,
                                     None, guess))
    own = np.stack([r.own for r in resp])
    b, wear, nhat, on, bills = core.bill_changes(block, design, sched, 0 * nothing if v is None
                                                 else v, resp, own)
    e = np.abs(nhat - block.net).sum(2) * on
    rest = np.stack([sched.own(i, block.net[i] - block.frozen[i], design)
                     for i in range(block.n)]) if design.every else own
    return dict(net=block.net.sum(0), use=b.sum(0), baselines=nhat.sum(0), bills=bills.sum(),
                wear=wear.sum(), extra=(bills + wear).sum(1) / block.days, error=e.sum(),
                shifted=(np.abs(own - rest).sum(2) * on).sum(), on=on.sum(),
                cycled=np.abs(b).sum())


def add(parts):
    out = {k: sum(p[k] for p in parts) for k in parts[0] if k != "extra"}
    if "extra" in parts[0]:
        out["extra"] = np.concatenate([p["extra"] for p in parts])
    return out


# ------------------------------------------------------------------ the market
class LargeMarket:
    """Grid, forecasts and the pooled battery. The attributes are those core.price_day uses."""

    def __init__(self, spec, pool):
        self.spec, self.pool = spec, pool
        n, days, seed, _, share, _, grid = spec
        self.n, self.days, self.blocks = n, days, range(-(-n // BLOCK))
        s, total = add(list(pool.map(totals, [(spec, k) for k in self.blocks]))), HISTORY + days
        self.sun = s["sun"]
        rng = np.random.default_rng([seed, 7])              # continues as in make_synthetic_market
        clearness = np.clip(rng.beta(5.0, 1.5, total), 0.05, 1.0)
        base, self.fleet = synthetic_system(s["energy"] / total, s["half_hour_net"], clearness,
                                            rng, share, **GRIDS[grid])
        base = hourly(base.reshape(total, -1))
        public = Block((min(n, BLOCK), days, seed, 0, share, "stay", grid), 0).base_noise
        self.base = base[HISTORY:]
        self.base_forecast = (base * (1 + public))[HISTORY:]
        chain = OutageChain(self.fleet, total, seed)
        self.p_down = chain.p_down[HISTORY:]
        one = lambda x: np.array([x])
        self.battery = Batteries(one(s["cap"]), one(s["rate_c"]), one(s["rate_d"]),
                                 one(s["eta_c"] / n), one(s["eta_d"] / n), one(s["wear"] / n))
        self.bat = self
        self.wear_guess = 0.0125
        self.grids = [ExactOutages(self.fleet, 0, T, self.base[d], self.p_down[d],
                                   hourly(self.fleet.nominal_capacity(HISTORY + d, 48)))
                      for d in range(days)]
        self.segments = [g.segments() for g in self.grids]

    def pooled(self):
        return self.battery

    def ask(self, name, behaviour, v):
        jobs = [(self.spec, k, self.sun, name, behaviour, v) for k in self.blocks]
        return add(list(self.pool.map(answer, jobs)))

    def prices(self, name, baselines, seen=None):
        """[days, T] v. ``seen`` = (true net load, battery use) in the last round, for "learn"."""
        design = DESIGNS[name]
        if seen is None:
            return core.prices(self, design, baselines)
        out, miss = [], np.zeros((self.days, T))
        for d in range(self.days):
            fix = miss[max(d - LAG, 0):d].mean(0) if d else np.zeros(T)
            v, use = core.price_day(self, design, baselines[d] + fix, d)
            miss[d] = seen[0][d] + seen[1][d] - baselines[d] - use
            out.append(v)
        return np.array(out)

    def play(self, case, rounds=4):
        """Prosumers respond, the ISO reprices, repeated. Prices move halfway each time."""
        name, behaviour = case.split(":")
        learn, start = name == "learn", time.time()
        r = self.ask(name, behaviour, None)
        v = self.prices(name, r["baselines"], (r["net"], r["use"]) if learn else None)
        reacts = learn or (DESIGNS[name].every and behaviour != "day")
        gaps = []
        for j in range(rounds if reacts else 1):
            if j:
                new = self.prices(name, r["baselines"], (r["net"], r["use"]) if learn else None)
                gaps.append(float(np.abs(new - v).mean()))
                v = 0.5 * (v + new)
            r = self.ask(name, behaviour, v)
        return self.score(r, v, gaps, time.time() - start)

    def score(self, r, v, gaps, seconds):
        """Per prosumer and day, except that extra is one number per prosumer."""
        size = self.n * self.days
        now = [(g.cost(x), g.eue(x)) for g, x in zip(self.grids, r["net"] + r["use"])]
        old = [(g.cost(x), g.eue(x)) for g, x in zip(self.grids, r["net"])]
        cost, eue = (np.array(now) - np.array(old)).sum(0) / size
        meta = dict(profit=r["bills"] / size - cost, gain=-cost - r["wear"] / size, eue=eue,
                    old_eue=np.array(old)[:, 1].sum() / size, error=r["error"] / max(r["on"], 1),
                    moved=r["shifted"] / max(r["on"], 1), cycled=r["cycled"] / size,
                    price_spread=float(np.ptp(v, axis=1).mean()), gaps=gaps, seconds=seconds)
        return {k: float(x) if np.isscalar(x) else x for k, x in meta.items()}, r["extra"]


def file_name(spec, case):
    n, days, seed, private, share, scenario, grid = spec
    safe = case.replace(":", "-").replace("*", "x")
    return f"{grid}_{scenario}_n{n}_d{days}_f{share}_s{seed}_p{private}_{safe}.npz"


def load(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.npz")):
        with np.load(f) as z:
            meta = json.loads(str(z["meta"]))
            out[(*meta.pop("spec"), meta.pop("case"))] = (meta, z["extra"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--days", type=int, default=360)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--private", type=int, nargs="+", default=[0],
                    help="redraw the prosumers, keep weather, outages and other load")
    ap.add_argument("--share", type=float, default=0.3)
    ap.add_argument("--scenario", choices=list(CASES), default="stay")
    ap.add_argument("--grid", choices=list(GRIDS), default="tight")
    ap.add_argument("--cases", nargs="+", help="default: all cases of the scenario")
    ap.add_argument("--coalition", action="store_true", help="the coalition cases instead")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    if a.table:
        from research.h5_strategic.large_table import write
        return write(a.out)
    a.out.mkdir(parents=True, exist_ok=True)
    cases = a.cases or (COALITION + ["learn:whole"] if a.coalition else CASES[a.scenario])
    with ProcessPoolExecutor(a.workers) as pool:
        for private in a.private:
            spec, market = (a.n, a.days, a.seed, private, a.share, a.scenario,
                             a.grid), None
            for case in cases:
                f = a.out / file_name(spec, case)
                if f.exists():
                    continue
                market = market or LargeMarket(spec, pool)
                meta, extra = market.play(case, a.rounds)
                meta.update(spec=spec, case=case, rounds=a.rounds)
                part = f.with_suffix(f".{os.getpid()}.{os.environ.get('SLURM_JOB_ID', 0)}.tmp")
                with open(part, "wb") as g:                 # complete files only
                    np.savez_compressed(g, meta=json.dumps(meta), extra=extra.astype(np.float32))
                os.replace(part, f)
                print(f"{f.name}: profit {meta['profit']:.2f} gain {meta['gain']:.2f} worse off"
                      f" {np.mean(extra > 0.01):.1%} unserved {meta['eue']:+.4f}"
                      f" gaps {[round(x, 4) for x in meta['gaps']]} {meta['seconds']:.0f}s",
                      flush=True)


if __name__ == "__main__":
    main()
