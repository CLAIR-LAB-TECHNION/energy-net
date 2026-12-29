"""
E3, prosumers that do not plan (README.md): do the results hold if they learn from their own bills?

    python -m research.s1_price_game.learners --seeds 0 1 2 --workers 6
    python -m research.s1_price_game.learners --table

A learner sees the step, the weather, the grid state and its battery level, and learns with tabular
Q-learning which of five battery moves is best. Its reward is minus its bill and wear of the step. Nobody
tells it how its consumption moves its baseline. It takes part if an exact planner would.
"""

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
from numba import njit

from research.s1_price_game import iso
from research.s1_price_game.game import baseline, make, net_load, new, old
from research.s1_price_game.prosumers import LEVELS, WEAR, T, _meter, _new, average
from research.s1_price_game.run import C, LONG

OUT = Path(__file__).parent / "results"
JUMP = 4                                # a move is a multiple of 4 of the 40 battery steps
DAYS = (365, 3650, 36500)               # experience: 1, 10 and 100 years


@njit(cache=True)
def learn(lam, mu, net, nhat, c, cap, Pz, pw, days, marks, seed, gamma=0.999):
    """Q-learning on one battery. Returns the greedy tables [len(marks), T, W, Z, LEVELS, 1] after the
    given numbers of days. Moves: -2..2 jumps."""
    np.random.seed(seed)
    W, Z = pw.size, Pz.shape[0]
    d = cap / (LEVELS - 1)
    Q = np.zeros((T, W, Z, LEVELS, 5))
    count = np.zeros((T, W, Z, LEVELS, 5), np.int32)
    out = np.zeros((marks.size, T, W, Z, LEVELS, 1), np.int8)
    cz, cw = np.empty((Z, Z)), np.cumsum(pw)
    for z in range(Z):
        cz[z] = np.cumsum(Pz[z])
    s, z = LEVELS // 2, 1
    w = min(np.searchsorted(cw, np.random.random()), W - 1)
    for day in range(days):
        explore = max(0.05, 1.0 / (1.0 + day / 100.0))
        for t in range(T):
            lo, hi = max(-2, -(s // JUMP)), min(2, (LEVELS - 1 - s) // JUMP)
            if np.random.random() < explore:
                a = np.random.randint(lo, hi + 1)
            else:
                a = lo + np.argmin(Q[t, w, z, s, lo + 2:hi + 3])
            b = _meter(a * JUMP, d)
            g = net[t, w] + b
            cost = _new(g, lam[t, w, z], mu[t, w, z]) + 0.5 * c * (g - nhat[t, w]) ** 2 + WEAR * abs(b)
            y = min(np.searchsorted(cz[z], np.random.random()), Z - 1)
            s2, t2, w2 = s + a * JUMP, (t + 1) % T, w
            if t2 == 0:
                w2 = min(np.searchsorted(cw, np.random.random()), W - 1)
            l2, h2 = max(-2, -(s2 // JUMP)), min(2, (LEVELS - 1 - s2) // JUMP)
            nxt = Q[t2, w2, y, s2, l2 + 2:h2 + 3].min()
            count[t, w, z, s, a + 2] += 1
            rate = count[t, w, z, s, a + 2] ** -0.7
            Q[t, w, z, s, a + 2] += rate * (cost + gamma * nxt - Q[t, w, z, s, a + 2])
            s, z, w = s2, y, w2
        for k in range(marks.size):
            if day + 1 == marks[k]:
                for t in range(T):
                    for v in range(W):
                        for x in range(Z):
                            for l in range(0, LEVELS, JUMP):
                                lo, hi = max(-2, -(l // JUMP)), min(2, (LEVELS - 1 - l) // JUMP)
                                out[k, t, v, x, l, 0] = JUMP * (lo + np.argmin(Q[t, v, x, l, lo + 2:hi + 3]))
    return out


def cost_of(mkt, p, i, move, pol):
    """Exact average cost per day (without m) of fixed battery tables under the program."""
    net, c = net_load(mkt, p, i), pol.menu[0][0]
    g1, g2, gp, pr, wear, add = average(move, np.zeros_like(move), net, float(p.cap[i]), 0, mkt.Pz,
                                        mkt.pz, mkt.pw)
    nh = baseline(mkt, p, i, float(add @ mkt.pw))[:, :, None]
    bill = (old(nh) - new(nh, pol.lam, pol.mu)) * pr + pol.lam * gp + pol.mu * (g1 - gp) \
        + 0.5 * c * (g2 - 2 * nh * g1 + nh ** 2 * pr)
    return float((bill * mkt.pw[:, None]).sum()) + wear


def case(key):
    seed, n = key
    start = time.time()
    mkt, p = make(seed, n)
    long, test = mkt.path(300 + seed, LONG), mkt.path(400 + seed, LONG)
    pol = iso.design(mkt.path(100 + seed, 120), long, iso.typical(p, seed), (C,), fees=False,
                     record=iso.today(long, p)["supply"]["eue"])
    ref = iso.today(test, p)
    ans = iso.answers(test, p, pol)
    r = iso.settle(test, p, pol, ref, ans)
    rows, m = [], pol.menu[0][1]
    for i in np.flatnonzero((p.cap > 0) & (r["pick"] >= 0)):
        nhat = ans[i][0]["nhat"]
        tables = learn(pol.lam, pol.mu, net_load(mkt, p, i), nhat, pol.menu[0][0], float(p.cap[i]), mkt.Pz,
                       mkt.pw, max(DAYS), np.array(DAYS), 1000 * seed + int(i))
        idle = cost_of(test, p, i, np.zeros((T, 3, 5, LEVELS, 1), np.int8), pol)
        rows.append(dict(i=int(i), today=float(ref["cost"][i]), exact=float(r["cost"][i]),
                         idle=idle - m, learned=[cost_of(test, p, i, x, pol) - m for x in tables]))
    return dict(key=key, seconds=time.time() - start, rows=rows)


def table(cases):
    rows = [x for c in cases for x in c["rows"]]
    f = lambda k: np.array([x[k] for x in rows])
    today, lines = f("today"), []
    lines += [f"{len(cases)} markets, {len(rows)} prosumers with a battery that take part. Our tariff without "
              "fees. NIS per day.", "", "| Prosumer | Saves against today | of the exact planner | Pay more than today |",
              "|---|---|---|---|"]
    best = (today - f("exact")).mean()
    for name, cost in [("exact planner", f("exact")), ("battery idle", f("idle"))] + \
            [(f"learner after {d // 365} years", f("learned")[:, k]) for k, d in enumerate(DAYS)]:
        save = today - cost
        lines.append(f"| {name} | {save.mean():.2f} | {100 * save.mean() / best:.0f}% | "
                     f"{100 * (save < -1e-6).mean():.0f}% |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--file", default="e3_local.jsonl")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    rows = [json.loads(x) for f in sorted(OUT.glob("e3_*.jsonl")) for x in f.read_text().splitlines()]
    if a.table:
        text = ["# E3: prosumers that learn", "", "Written by `learners.py --table`.", ""] + table(rows)
        (OUT / "e3.md").write_text("\n".join(text), encoding="utf-8")
        print("\n".join(text))
        return
    done = {tuple(r["key"]) for r in rows}
    with ProcessPoolExecutor(a.workers) as ex, open(OUT / a.file, "a") as f:
        for job in as_completed([ex.submit(case, (s, a.n)) for s in a.seeds if (s, a.n) not in done]):
            r = job.result()
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(r["key"], round(r["seconds"]), "s", flush=True)


if __name__ == "__main__":
    main()
