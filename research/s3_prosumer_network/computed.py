"""
The yardstick (README.md): computed best responses, played in the same markets as the network.

    python -m research.s3_prosumer_network.computed --build             # makes results/val.pkl and results/test.pkl

For tariffs of stage 1, without a reaction to demand, research/s2_continuous_game computes the best plan of a prosumer.
That plan assumes a baseline that is fitted over many years. Here it is played with the baseline of the practice market,
the fit of the last 28 days, and pays the same bills as the network. Like the network, it sees prices and not the
shortage.

A test set is a list of markets. Markets of one group have the same prosumers, weather and shortages, and differ only in
the tariff. So differences between two tariffs are not differences between two populations.
"""

import argparse
import pickle
import time
from dataclasses import replace
from pathlib import Path

import numba
import numpy as np
from numba import njit, prange

from research.s2_continuous_game import iso
from research.s2_continuous_game.game import (C0, M0, P0, PW, PZ, SOL, U, WEAR, X, Policy, believed, crowd,
                                              expected_supply, locate, make, measured_supply, memory, on_path)
from research.s2_continuous_game.prosumers import ETA, EV_MAX, K, S, T, _best, solve
from research.s3_prosumer_network.market import G, N, OWNERS, PAST, Case, Market, case, people

RESULTS = Path(__file__).parent / "results"


@njit(parallel=True, cache=True)
def _play(load, shape, kw, cap, fit, phi, end, lam, mu, c, lamp, mup, belief, wi, wf, xs, net, past, pts, sol, Pz, pw):
    """Energy that each battery takes [E, D, T]. past: days before the first played one, in xs and net."""
    E, D = load.shape[0], xs.size - past
    out = np.zeros((E, D, T))
    for i in prange(E):
        W, Z = pw.size, Pz.shape[0]
        mean, ref, slope = np.empty((T, W, Z)), np.empty((T, W, Z)), np.empty(W)
        rate, total = min(cap[i] / 2, 5.0) / 2, load[i].sum()
        for w in range(W):
            slope[w] = phi[i, 0] + phi[i, 1] * pts[w]
            for t in range(T):
                mean[t, w, :] = load[i, t] - kw[i] * sol[t] * pts[w]
                ref[t, w, :] = (total + fit[i, 0]) * shape[i, t] - (kw[i] + fit[i, 1]) * sol[t] * pts[w]
        after = solve(0, lam, mu, mean, ref, slope, c, WEAR, cap[i], rate, 0.0, EV_MAX, Pz, pw, end[i], 20, 1e-4)[0]
        sums, s, row = np.empty(past + D), 0.5 * cap[i], np.empty((S, K + 1))
        for d in range(past):
            sums[d] = net[i, d].sum()
        for d in range(D):
            x, y = xs[d:d + past], sums[d:d + past]
            level, size = y.mean(), 0.0
            if kw[i] > 0:
                b = ((x - x.mean()) * (y - y.mean())).sum() / max(((x - x.mean()) ** 2).sum(), 1e-9)
                level, size = y.mean() - b * x.mean(), -b / sol.sum()
            now, sums[past + d] = xs[past + d], 0.0
            for t in range(T):
                row[:] = 0.0
                for z in range(Z):
                    h = belief[d, t, z]
                    if h > 0:
                        for k in range(S):
                            row[k, 0] += h * ((1 - wf[d]) * after[t, wi[d], z, k, 0] + wf[d] * after[t, wi[d] + 1, z, k, 0])
                n = net[i, past + d, t]
                b, _ = _best(0, lamp[d, t], mup[d, t], n, level * shape[i, t] - size * sol[t] * now, c,
                             phi[i, 0] + phi[i, 1] * now, WEAR, cap[i], rate, s, 0.0, False, 0.0, row, EV_MAX)
                out[i, d, t] = b
                s = min(max(s + (b * ETA if b > 0 else b / ETA), 0.0), cap[i])
                sums[past + d] += n + b
    return out


def best(k: Case, mkt, p):
    """Computed plan for the market k with the prosumers p (only those with a battery decide). Returns (energy of the
    batteries [OWNERS, days, T], their expected use [T, X, U])."""
    pol, mem, who = Policy(k.lam, k.lam - k.gap, k.c), memory(p), np.arange(OWNERS)
    use = crowd(mkt, p, pol, mem, who=who, path=False)["use"].sum(0)
    xs, us = k.xs[PAST:-1], k.us[PAST:-1]
    wi, wf = locate(xs, X)
    posted = on_path(k.lam, wi, wf, *locate(us, U))
    b = _play(k.load, k.shape, k.kw, k.cap, mem.fit[who], mem.phi[who], mem.end[who], k.lam, k.lam - k.gap, k.c, posted,
              posted - k.gap, believed(k.lam, wi, wf, posted), wi, wf, k.xs[:-1], k.net[:, :-1], PAST, X, SOL, PZ, PW)
    return b, use


def replay(cases, actions, peak):
    """Plays fixed battery energies [markets][OWNERS, days, T] in the practice market. Returns the market."""
    w = Market(0, peak, cases=cases)
    b = np.concatenate(actions)
    for d in range(w.days):
        for t in range(T):
            w.play(b[:, d, t] / np.maximum(w.rate, 1e-12))
    return w


def supply(k, mkt, trade):
    """Cost of supply per day from day 29 on. trade [days, T]: all 60 prosumers. The ISO plans generation with the usual
    trade of these prosumers, a linear function of weather and shortage for each time of day, fitted to what they did."""
    xs, us, trade = k.xs[PAST:-1][PAST:], k.us[PAST:-1][PAST:], trade[PAST:]
    usual = np.empty((T, X.size, U.size))
    for t in range(T):
        b = np.linalg.lstsq(np.stack([np.ones_like(xs), xs, us[:, t]], 1), trade[:, t], rcond=None)[0]
        usual[t] = b[0] + b[1] * X[:, None] + b[2] * U
    return measured_supply(replace(mkt, xs=xs, us=us), trade, expected_supply(mkt, usual)["plan"])["cost"]


def build(name, groups, tariffs, days, seed):
    """groups populations with ``tariffs`` tariffs each. Saved with the computed plans and what they cost."""
    start, rng, out = time.time(), np.random.default_rng([seed, 77]), []
    mkt, _ = make(0, N)
    for g in range(groups):
        p, cap = people(rng)
        p = replace(p, cap=cap)
        big = iso.base(mkt, p)["mkt"]                       # power plants that fit this population
        first = None
        for j in range(tariffs):
            k = case(rng, mkt.peak, days, who=(p, cap), reaction=False)
            if first is None:
                first = k
            k = replace(k, xs=first.xs, us=first.us, net=first.net, rest=first.rest)
            b, _ = best(k, mkt, p)
            out.append(dict(case=k, plan=b, group=g, mkt=big))
            print(name, g, j, f"{time.time() - start:.0f} s", flush=True)
    score(out, replay([r["case"] for r in out], [r["plan"] for r in out], mkt.peak))
    for r in out:
        r["computed"] = r.pop("now")
    still = replay([r["case"] for r in out], [0 * r["plan"] for r in out], mkt.peak)
    score(out, still)
    for r in out:
        r["still"] = r.pop("now")
        r["plan"] = r["plan"].astype(np.float32)
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.pkl").write_bytes(pickle.dumps(out))
    gain = np.mean([r["still"]["cost"].mean() - r["computed"]["cost"].mean() for r in out])
    print(f"{name}: {len(out)} markets, {days} days. The computed plan saves {gain:.3f} per battery owner and day "
          f"against an idle battery. {time.time() - start:.0f} s", flush=True)
    return out


def score(tests, w):
    """Adds to each market what was played in w: cost of each battery owner per day, and the ISO's profit per prosumer
    and day (bills of the battery owners minus the cost of supply; the other bills are the same for every plan)."""
    counted = w.days - PAST
    for m, r in enumerate(tests):
        e = slice(m * OWNERS, (m + 1) * OWNERS)
        trade = w.total[m, PAST:PAST + w.days] * w.peak
        r["now"] = dict(cost=w.cost[e] / counted, profit=float((w.bill[e].sum() / counted
                                                                - supply(r["case"], r["mkt"], trade)) / N))


def compare(tests, w):
    """The two conditions of STAGE2.md, number 5, for what was played in w. Returns a dict:
    more      cost per battery owner and day above the computed plan, mean over the markets, and ``worst`` market
    order     mean error of the difference of the ISO's profit between two tariffs for the same prosumers
    share     part of the computed plan's savings that is reached"""
    score(tests, w)
    more = np.array([(r["now"]["cost"] - r["computed"]["cost"]).mean() for r in tests])
    gain = np.array([(r["still"]["cost"] - r["computed"]["cost"]).mean() for r in tests])
    off = np.array([r["now"]["profit"] - r["computed"]["profit"] for r in tests])
    group = np.array([r["group"] for r in tests])
    pairs = [abs(off[i] - off[j]) for i in range(len(off)) for j in range(i) if group[i] == group[j]]
    return dict(more=float(more.mean()), worst=float(more.max()), order=float(np.mean(pairs)), offset=float(off.mean()),
                share=float(1 - more.mean() / gain.mean()))


def load(name):
    return pickle.loads((RESULTS / f"{name}.pkl").read_bytes())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--small", action="store_true", help="a small set for trials on the PC")
    a = ap.parse_args()
    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
    if a.small:
        build("small", 1, 4, 84, 5)
    elif a.build:
        build("val", 2, 3, 112, 1)
        build("test", 4, 5, 364, 2)
