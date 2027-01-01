"""
How good are the computed best responses? (README.md)

    python -m research.s2_continuous_game.check_solver
    python -m research.s2_continuous_game.check_solver --prices     # what it costs to see prices, not the shortage

For single prosumers we solve the whole program with a KNOWN future as one convex problem (exact up to 1e-7).
No real prosumer can pay less. The baseline is the least-squares fit on the same days, so the problem also
contains every way to move the baseline. The distance between this bound and the cost of our solver's policy
contains the value of knowing the future and the error of the solver together.
"""

import argparse
from dataclasses import replace

import numpy as np

from research.n0_prosumer_model.qp import QP
from research.s2_continuous_game.game import (BASE, GAP_MIN, M0, P0, SOL, U, X, Policy, _moments, believed, crowd, hats,
                                              locate, make, memory, on_path)
from research.s2_continuous_game.iso import track
from research.s2_continuous_game.planner import best_plan
from research.s2_continuous_game.prosumers import ETA, EV_MAX, HOME, T


def foresight(path, p, i, pol=BASE):
    """Lowest possible cost per day of prosumer i on the path, with known future and without noise."""
    D, H, G = path.xs.size, path.xs.size * T, SOL.sum()
    net = (p.load[i] - p.kw[i] * SOL * path.xs[:, None]).ravel()
    cap, rate = float(p.cap[i]), min(p.cap[i] / 2, 5.0) / 2
    lam = on_path(pol.lam, *locate(path.xs, X), *locate(path.us, U)).ravel()
    mu = on_path(pol.mu, *locate(path.xs, X), *locate(path.us, U)).ravel()
    qp = QP()
    ch, dis, s = qp.var(H, 0, rate), qp.var(H, 0, rate), qp.var(H, 0, cap)
    home = np.tile(np.arange(T) >= HOME, D) & (p.ev[i] > 0)
    e, buy, sell = qp.var(H, 0, home * EV_MAX), qp.var(H, 0), qp.var(H, 0)
    first, k = np.zeros(H), np.full(H, -1.0)
    first[0], k[0] = cap / 2, 0.0
    qp.eq([(s, 1.0), (np.roll(s, 1), k), (ch, -ETA), (dis, 1 / ETA)], first)
    qp.eq([(buy, 1.0), (sell, -1.0), (ch, -1.0), (dis, 1.0), (e, -1.0)], net)
    day = np.arange(H).reshape(D, T)
    if p.ev[i] > 0:
        qp.eq([(e[day[:, t]], 1.0) for t in range(HOME, T)], np.full(D, float(p.ev[i])))
    qp.linear(np.concatenate([ch, dis]), path.wear / D)
    qp.linear(buy, lam / D)
    qp.linear(sell, -mu / D)
    # fit of the daily sums: level and size. Baseline n = level * shape - size * SOL * x
    M = _moments(path.xs.mean(), (path.xs ** 2).mean())
    level, size = qp.var(1), qp.var(1)
    sums = qp.var(D)
    qp.eq([(sums, 1.0)] + [(v[day[:, t]], a) for t in range(T) for v, a in ((buy, -1.0), (sell, 1.0))], 0.0)
    for v, row in ((level, M[0]), (size, M[1])):        # row @ (mean of y, mean of -G x y)
        w = (row[0] - row[1] * G * path.xs) / D
        qp.eq([(v, 1.0)] + [(sums[d:d + 1], -w[d]) for d in range(D)], 0.0)
    z, up, down = qp.var(H), qp.var(H, 0), qp.var(H, 0)
    shape, sun = np.tile(p.shape[i], D), np.tile(SOL, D) * np.repeat(path.xs, T)
    a, b = np.full(H, level[0]), np.full(H, size[0])
    qp.eq([(up, 1.0), (down, -1.0), (a, -shape), (b, sun)], 0.0)            # baseline = up - down
    qp.eq([(z, 1.0), (buy, -1.0), (sell, 1.0), (up, 1.0), (down, -1.0)], 0.0)
    qp.square(z, pol.c / D)
    qp.linear(up, (P0 - lam) / D)
    qp.linear(down, -(M0 - mu) / D)
    return qp.solve(1e-7).objective


def prices_only(path, p, pol, who, mem):
    """Prosumers that see only prices, against prosumers that also see the shortage, on the same path. mem: memory of the
    search for pol. Returns (share of steps in which the prices show the shortage exactly, more cost per day on
    average, and for the prosumer that loses most)."""
    wi, wf = locate(path.xs, X)
    true = hats(path.us, U).reshape(*path.us.shape, U.size)
    guess = believed(pol.lam, wi, wf, on_path(pol.lam, wi, wf, *locate(path.us, U)))
    cost = [crowd(path, p, pol, mem, who=who, rounds=1, damp=0.0, told=x)["cost"] for x in (False, True)]
    return (np.abs(guess - true).sum(2) < 1e-3).mean(), (cost[0] - cost[1]).mean(), (cost[0] - cost[1]).max()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--people", type=int, default=8)
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--prices", action="store_true")
    a = ap.parse_args()
    mkt, p = make(a.seed, 60)
    p = replace(p, ev=np.where(np.arange(p.n) % 10 == 2, 10.0, 0.0))
    goal = best_plan(mkt, p, mkt.path(1, 60))
    lam, _, mem = track(mkt, p, 0.2, goal["use"], rounds=20)
    pol, path = Policy(lam + P0, lam + P0 - GAP_MIN, 0.2), mkt.path(9, a.days)
    who = np.flatnonzero(p.cap > 0)[:a.people]
    if a.prices:
        crowd(path, p, pol, mem, who=who, path=False)
        print("prices show the shortage in {:.1%} of the steps. Not seeing it costs {:.5f} per day, at most {:.5f}".format(
            *prices_only(path, p, pol, who, mem)))
        return
    print("prosumer  battery panels car | base tariff: solver bound | new tariff: solver bound ignoring the baseline | imitated kW")
    keep = []
    for i in who:
        r = crowd(path, p, who=[i], noise=0.0)["cost"][0]
        x = crowd(path, p, pol, mem.copy(), rounds=20, who=[i], noise=0.0)
        flat = memory(p)                                    # ignores what it does to its baseline
        y = crowd(path, p, pol, flat, rounds=1, damp=0.0, who=[i], noise=0.0)["cost"][0]
        lo, hi = foresight(path, p, i), foresight(path, p, i, pol)
        keep.append((r - lo, x["cost"][0] - hi, y - x["cost"][0], r - x["cost"][0]))
        print(f"{i:4d} {p.cap[i]:8.1f} {p.kw[i]:6.1f} {p.ev[i]:4.0f} | {r:8.3f} {lo:8.3f} | {x['cost'][0]:8.3f} {hi:8.3f} "
              f"{y:8.3f} | {x['seen'][0, 1]:6.2f}", flush=True)
    k = np.mean(keep, 0)
    print(f"mean distance to the bound: base tariff {k[0]:.3f}, new tariff {k[1]:.3f}. Planning for the baseline earns {k[2]:.3f}. "
          f"The tariff saves {k[3]:.3f} per day.")


if __name__ == "__main__":
    main()
