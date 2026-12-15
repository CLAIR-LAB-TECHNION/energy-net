"""
N1 experiment: coverage and width of conformal RP sets vs. exact/naive RP sets and a
black-box conformal box, for four controllers and three tariff regimes.

    python -m research.n1_conformal_rp.run [--quick] [--controllers exact,mpc]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..e3_rp_certificate.identified_set import afriat_slack
from .conformal import RidgeBox, RPSet, calibration_scores, conformal_quantile, score_new
from .data import CONTROLLERS, REGIMES, generate

RESULTS = Path(__file__).parent / "results"
PEAK = {"log": np.arange(34, 42), "curv": np.arange(34, 42), "peak": np.arange(22, 30)}


def run_controller(controller, n_h, k1, k2, n_test, reps, alpha, seed, width_days):
    pool = k1 + k2
    days = generate(controller, n_h, {"log": pool + n_test, "curv": n_test, "peak": n_test}, seed)
    reg = np.array(days.regime)
    log_idx = np.flatnonzero(reg == "log")
    pool_idx, tests = log_idx[:pool], {"log": log_idx[pool:]}
    for r in ("curv", "peak"):
        tests[r] = np.flatnonzero(reg == r)
    b, pi, lam, c, n, a = days.b, days.pi, days.lam, days.c, days.n, days.a
    rng = np.random.default_rng([seed, 7])
    methods = ("conformal_rp", "naive_rp", "exact_rp", "ridge")
    cover = {m: {r: [] for r in REGIMES} for m in methods}
    joint = {r: [] for r in REGIMES}
    stats = {"rhat": [], "s_d1": []}
    widths = {m: {r: [] for r in REGIMES} for m in ("conformal_rp", "ridge")}
    peak_cert = {r: [] for r in REGIMES}   # (certified aggregate peak, realized) on rep 0
    for rep in range(reps):
        perm = rng.permutation(pool_idx)
        d1, d2 = perm[:k1], perm[k1:]
        rhat_i, sigma, scores_cal = np.zeros(n_h), np.zeros(n_h), []
        new_scores = {r: np.zeros((n_h, tests[r].size)) for r in REGIMES}
        for i in range(n_h):
            b1, pi1 = b[i, d1], pi[i, d1]
            cal = calibration_scores(b1, pi1, b[i, d2], pi[i, d2])
            rhat = conformal_quantile(cal, alpha)
            s_d1 = afriat_slack(b1, pi1)
            stats["rhat"].append(rhat); stats["s_d1"].append(s_d1)
            rhat_i[i] = rhat
            sigma[i] = max(s_d1, 1e-4)
            scores_cal.append(cal)
            ridge = RidgeBox().fit(a[i, d1], c[d1], b[i, d1]).calibrate(a[i, d2], c[d2], b[i, d2], alpha)
            for r in REGIMES:
                for jj, j in enumerate(tests[r]):
                    s_new = score_new(b1, pi1, b[i, j], a[i, j], c[j])
                    new_scores[r][i, jj] = s_new
                    cover["conformal_rp"][r].append(s_new <= rhat + 1e-6)
                    cover["naive_rp"][r].append(s_new <= s_d1 + 1e-6)
                    cover["exact_rp"][r].append(s_new <= 1e-6)
                    cover["ridge"][r].append(ridge.contains(a[i, j], c[j], b[i, j]))
                    if rep == 0 and jj < width_days:
                        widths["ridge"][r].append(2 * ridge.threshold)
                        lo, hi = RPSet(b1, pi1, rhat).ranges(a[i, j], c[j], PEAK[r])
                        widths["conformal_rp"][r].append(float(np.mean(hi[PEAK[r]] - lo[PEAK[r]])))
        # joint certificate over households (N1.1(c))
        jcal = (np.array(scores_cal) / sigma[:, None]).max(axis=0)
        rj = conformal_quantile(jcal, alpha)
        for r in REGIMES:
            joint[r].extend(list((new_scores[r] / sigma[:, None]).max(axis=0) <= rj + 1e-6))
            if rep == 0:
                for jj, j in enumerate(tests[r][:width_days]):
                    cert = np.zeros(PEAK[r].size)
                    for i in range(n_h):
                        _, hi = RPSet(b[i, d1], pi[i, d1], sigma[i] * rj).ranges(a[i, j], c[j], PEAK[r])
                        cert += n[i, j, PEAK[r]] + hi[PEAK[r]]
                    real = days.q[:, j, PEAK[r]].sum(axis=0)
                    peak_cert[r].append((float(cert.max()), float(real.max()),
                                         bool(np.all(real <= cert + 1e-6))))
    out = {"controller": controller,
           "coverage": {m: {r: float(np.mean(v)) for r, v in d.items()} for m, d in cover.items()},
           "joint": {r: float(np.mean(v)) for r, v in joint.items()},
           "rhat_median": float(np.median(stats["rhat"])),
           "s_d1_median": float(np.median(stats["s_d1"])),
           "width": {m: {r: float(np.mean(v)) if v else None for r, v in d.items()}
                     for m, d in widths.items()},
           "peak_cert": peak_cert,
           "n_checks": {r: len(cover["ridge"][r]) for r in REGIMES}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--controllers", default=",".join(CONTROLLERS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=0.1)
    args = ap.parse_args()
    if args.quick:
        n_h, k1, k2, n_test, reps, width_days = 3, 20, 20, 15, 2, 2
    else:
        n_h, k1, k2, n_test, reps, width_days = 8, 40, 40, 40, 10, 4
    t0 = time.time()
    results = []
    for ctrl in args.controllers.split(","):
        res = run_controller(ctrl, n_h, k1, k2, n_test, reps, args.alpha, args.seed, width_days)
        results.append(res)
        print(json.dumps({k: res[k] for k in ("controller", "coverage", "joint", "rhat_median")}),
              flush=True)
    RESULTS.mkdir(exist_ok=True)
    tag = "quick" if args.quick else f"seed{args.seed}"
    (RESULTS / f"run_{tag}.json").write_text(json.dumps(results))
    a = args.alpha
    lines = [f"# N1 conformal RP sets: seed {args.seed}, alpha = {a}\n",
             f"{n_h} households; |D1| = {k1} structure days, |D2| = {k2} calibration days; "
             f"{n_test} test days per regime; {reps} random splits. Target coverage {1 - a:.2f}.\n",
             "Regimes: log = new tariffs from the logging distribution (exchangeable); curv = "
             "curvature 0.3-0.6 instead of 0.02-0.1; peak = price peak moved to midday.\n",
             "| controller | regime | conformal RP | naive RP (slack s(D1)) | exact RP | ridge box | "
             "joint (all households) | width RP / ridge on peak intervals (kWh) | aggregate peak "
             "certified / realized (kWh), all covered |",
             "|---|---|---|---|---|---|---|---|---|"]
    for res in results:
        for r in REGIMES:
            cov = res["coverage"]
            pc = res["peak_cert"][r]
            pc_txt = (f"{np.mean([x[0] for x in pc]):.2f} / {np.mean([x[1] for x in pc]):.2f}, "
                      f"{sum(x[2] for x in pc)}/{len(pc)}") if pc else "-"
            w = res["width"]
            lines.append(f"| {res['controller']} | {r} | {cov['conformal_rp'][r]:.3f} | "
                         f"{cov['naive_rp'][r]:.3f} | {cov['exact_rp'][r]:.3f} | {cov['ridge'][r]:.3f} | "
                         f"{res['joint'][r]:.3f} | {w['conformal_rp'][r]:.3f} / {w['ridge'][r]:.3f} | "
                         f"{pc_txt} |")
    lines.append("\nMedian calibrated threshold r-hat and median s(D1) (cu): " + "; ".join(
        f"{res['controller']}: {res['rhat_median']:.2e}, {res['s_d1_median']:.2e}" for res in results))
    lines.append(f"\nRun time {time.time() - t0:.0f} s.")
    (RESULTS / f"run_{tag}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
