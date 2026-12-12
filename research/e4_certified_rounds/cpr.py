"""
E4: certified Pareto rounds (THEORY.md, Theorem CPR.1).

Stationary repeated days, each one billed. Round k posts to every prosumer the
bill-neutral personal-reference tariff of E2,

    bill_i^k(q) = g^{k-1} . q + c_k/2 ||q - q_i^{k-1}||^2 + K_i^k,

with the black-box price g^{k-1}: the ISO's own expected merit-order price at the
previous aggregate (no bids, no prosumer models). Before posting, the ISO certifies
the round with the revealed-preference sets of E3 built from all earlier rounds:

    certified(c)  <=>  EUE(U^k(c)) <= limit,

where U^k(c) is the per-interval upper end of the identified aggregate set. If no
curvature is certified, the ISO reposts the previous tariff (a hold).

Rules compared:
  * cpr-exact: smallest certified c on a grid: monotonicity-ball screen, then exact
    second-order cone programs on the intervals that could shed load; the closed-form
    curvature c_bar_k of Theorem CPR.1(s) is the last candidate;
  * cpr-ball: the same with the ball screen only (no cone programs);
  * fixed:c: uncertified rounds with a constant curvature (E2 section 4.4 protocol).

Checked every round: individual rationality (a), the profit identity (b), realized EUE
<= certified bound (r), containment of the true responses in the certified ranges, and
the convergence inequality (c). The ISO's worst-case loss D_bar (a certified bound on
the Bregman divergence of G) is reported next to the realized loss.

Run:  python -m research.e4_certified_rounds.cpr [--quick] [--seed S] [--status flat,tou]
      [--rules cpr-exact,cpr-ball,fixed:0.1] [--rounds K] [--margin M] [--workers W]
"""

import argparse
import json
import pathlib
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from energy_net.market import LPBestResponse
from energy_net.market.generation import economic_dispatch
from research.e2_pareto_tariffs.rounds import Context, round_tariff, status_quo
from research.e3_rp_certificate.identified_set import IdentifiedSet, afriat_slack, effective_prices

OUT = pathlib.Path(__file__).resolve().parent / "results"
GRID = (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0)
TOL = 1e-6          # money: solver precision is ~1e-8 relative
RANGE_TOL = 1e-4    # kWh: containment tolerance of the certified ranges


# ----------------------------------------------------------------- the ISO's side
class GridCost:
    """Expected dispatch cost per interval, G(Q) = sum_t G_t(Q_t), and its one-sided slopes."""

    def __init__(self, ctx: Context):
        self.capacity, self.costs, self.voll = ctx.capacity, ctx.costs, ctx.voll
        self.cap_total = ctx.capacity.sum(axis=1)                     # [S, T]
        order = np.argsort(self.costs, kind="stable")
        self.sorted_costs = self.costs[order]
        self.cum = np.cumsum(ctx.capacity[:, order, :], axis=1)       # [S, U, T]

    def evaluate(self, demand):
        """(G_t [T], right slope [T], left slope [T]) of the expected cost at ``demand`` [T]."""
        d = economic_dispatch(demand, self.capacity, self.costs, self.voll)
        cost = (d.generation_cost + self.voll * d.shed).mean(axis=0)
        right = d.marginal_price.mean(axis=0)
        x = np.broadcast_to(np.asarray(demand, float), self.cap_total.shape)
        # left slope: cost of the unit that serves the last kWh (0 at or below zero demand,
        # VoLL once demand exceeds all capacity)
        serves = self.cum >= x[:, None, :] - 1e-9                     # [S, U, T]
        first = np.where(serves.any(axis=1), serves.argmax(axis=1), -1)
        left = np.where(first >= 0, self.sorted_costs[np.maximum(first, 0)], self.voll)
        left = np.where(x <= 1e-9, 0.0, left)
        return cost, right, left.mean(axis=0)

    def eue(self, demand) -> float:
        return float(np.maximum(np.asarray(demand)[None, :] - self.cap_total, 0.0)
                     .sum(axis=1).mean())

    def bregman(self, x, x0, g0, cost0) -> np.ndarray:
        """Per-interval D_t(x) = G_t(x) - G_t(x0) - g0 (x - x0) >= 0 (g0 a slope at x0)."""
        cost_x, _, _ = self.evaluate(x)
        return cost_x - cost0 - g0 * (np.asarray(x) - x0)


# ----------------------------------------------------------------- certification
def _upper_ends(job):
    """Exact upper ends of b_t on the given intervals for one prosumer (process pool worker)."""
    b, pi, slack, limits, a, c, intervals = job
    ident = IdentifiedSet(b, pi, slack=slack, **limits)
    _, hi = ident.bounds(a, c, intervals=intervals, sides=("hi",))
    return hi, ident.fallbacks


class Certifier:
    """Revealed-preference certificates for one round, from the logged (b, pi) pairs."""

    def __init__(self, ctx: Context, grid_cost: GridCost, structure=True, pool=None):
        self.ctx, self.grid_cost, self.structure, self.pool = ctx, grid_cost, structure, pool
        bat = ctx.battery
        self.has_battery = (bat.capacity > 1e-12) & ((bat.charge_rate > 1e-12)
                                                     | (bat.discharge_rate > 1e-12))

    def limits(self, i):
        if not self.structure:
            return {}
        bat = self.ctx.battery
        return dict(lower=-bat.discharge_rate[i], upper=bat.charge_rate[i], energy=0.0)

    def prepare(self, hist_b, hist_pi):
        """Per-prosumer numerical slack (independent of the candidate tariff)."""
        self.hist_b, self.hist_pi = hist_b, hist_pi            # [K, N, T]
        n = hist_b.shape[1]
        self.slack = np.array([max(1e-7, 1.01 * afriat_slack(hist_b[:, i], hist_pi[:, i]))
                               for i in range(n)])

    def ball(self, price, c, b_prev):
        """Ball-box ranges (lo, hi) [N, T] of the device schedules under curvature c."""
        n, t = b_prev.shape
        lo, hi = np.zeros((n, t)), np.zeros((n, t))
        for i in np.flatnonzero(self.has_battery):
            ident = IdentifiedSet(self.hist_b[:, i], self.hist_pi[:, i], slack=self.slack[i],
                                  **self.limits(i))
            lo[i], hi[i] = ident.ball_box(price - c * b_prev[i], c)
        return lo, hi

    def aggregate(self, b):
        return self.ctx.base + (self.ctx.net + b).sum(axis=0)

    def certify(self, price, c, b_prev, limit, exact):
        """Certificate of the round with curvature c (device-space intercept a_i = g - c b_i)."""
        lo, hi = self.ball(price, c, b_prev)
        upper_box = self.aggregate(hi)
        out = dict(c=c, lo=lo, hi=hi, eue_box=self.grid_cost.eue(upper_box), n_socp=0,
                   fallbacks=0, method="ball")
        out["eue_bound"] = out["eue_box"]
        if out["eue_box"] <= limit or not exact:
            out["certified"] = out["eue_box"] <= limit
            return out
        # Intervals where the aggregate could exceed the smallest available capacity.
        at_risk = np.flatnonzero(upper_box > self.grid_cost.cap_total.min(axis=0) + 1e-9)
        hi = hi.copy()
        jobs, who = [], []
        for i in np.flatnonzero(self.has_battery):
            jobs.append((self.hist_b[:, i], self.hist_pi[:, i], self.slack[i], self.limits(i),
                         price - c * b_prev[i], c, at_risk))
            who.append(i)
        results = (self.pool.map(_upper_ends, jobs, chunksize=4) if self.pool is not None
                   else map(_upper_ends, jobs))
        for i, (h, fallbacks) in zip(who, results):
            hi[i] = h
            out["fallbacks"] += fallbacks
        out["n_socp"] = len(jobs) * at_risk.size
        out.update(hi=hi, method="exact", eue_bound=self.grid_cost.eue(self.aggregate(hi)))
        out["certified"] = out["eue_bound"] <= limit
        return out

    def safe_curvature(self, price, b_prev, eue_prev, limit):
        """Theorem CPR.1(s): every c >= c_bar is certified by the latest round's ball alone.

        With u_i = price - pi_i^{k-1} and S_i the pair slack, every upper end is at most
        b_i^{k-1} + ||u_i|| / c + sqrt(S_i / c), so EUE(U) <= EUE(Q^{k-1}) + T sum_i (...).
        """
        margin = limit - eue_prev
        if margin <= 0:
            return np.inf
        t = b_prev.shape[1]
        u = price[None, :] - self.hist_pi[-1]
        act = self.has_battery
        a_coef = t * np.sqrt((u[act] ** 2).sum(axis=1)).sum()
        b_coef = t * np.sqrt(2.0 * self.slack[act]).sum()
        if a_coef <= 0:
            return GRID[0]
        x = (-b_coef + np.sqrt(b_coef ** 2 + 4.0 * a_coef * margin)) / (2.0 * a_coef)  # 1/sqrt(c)
        return float(1.0 / x ** 2) * (1.0 + 1e-6)   # strictly inside, against round-off


# ----------------------------------------------------------------- one run
def run(ctx: Context, rule: str, rounds: int, status: str, margin: float, structure=True,
        pool=None, limit=None, grid=GRID, verbose=True):
    n, t = ctx.load.shape
    gc = GridCost(ctx)
    cert = Certifier(ctx, gc, structure, pool)
    first = LPBestResponse(degradation_cost=ctx.kappa, tie_break="identical")
    responder = LPBestResponse(degradation_cost=ctx.kappa, tie_break="none", quadratic="exact")
    sq = status_quo(status, n, t)
    resp = first.respond(ctx.load, ctx.pv, ctx.battery, sq)
    q_prev = resp.net
    bills_prev = sq.bills(q_prev)
    wear = ctx.kappa * (resp.charge + resp.discharge).sum(axis=1)
    u_prev = bills_prev + wear
    p0 = sq.buy[0]
    agg_prev = ctx.base + q_prev.sum(axis=0)
    cost_t, right, left = gc.evaluate(agg_prev)
    profit_prev = float(bills_prev.sum() + p0 @ ctx.base - cost_t.sum())
    w_prev = float(cost_t.sum() + wear.sum())
    eue_prev = gc.eue(agg_prev)
    limit = eue_prev + margin if limit is None else limit
    dist0_sq = float(((q_prev - ctx.q_star) ** 2).sum())
    hist_b = [q_prev - ctx.net]
    hist_pi = [effective_prices(sq.buy, sq.quadratic, q_prev)]
    tariff_prev, tariff_prev_is_sq = sq, True
    records = [dict(round=0, curvature=None, method="status quo", W=w_prev,
                    gap=w_prev - ctx.w_star, profit=profit_prev, eue=eue_prev, limit=limit,
                    prosumer_cost=float(u_prev.sum()))]
    sum_alpha, conv_lhs, alpha_dpi = 0.0, 0.0, 0.0
    best_gap = w_prev - ctx.w_star
    fixed_c = float(rule.split(":")[1]) if rule.startswith("fixed:") else None
    for k in range(1, rounds + 1):
        started = time.time()
        price = right                                   # g^{k-1}: posted price of round k
        b_prev = q_prev - ctx.net
        cert.prepare(np.stack(hist_b), np.stack(hist_pi))
        chosen, tried, n_socp = None, [], 0
        if fixed_c is not None:
            chosen = cert.certify(price, fixed_c, b_prev, limit, exact=False)  # report only
            chosen["method"] = "fixed (uncertified)"
        elif rule in ("oracle", "oracle-w"):
            # Benchmarks, not implementable: simulate each grid curvature with the true models.
            # oracle: the smallest c whose realized EUE meets the limit;
            # oracle-w: among those, the c with the lowest realized social cost W.
            best = None
            for c in grid:
                trial = responder.respond(ctx.load, ctx.pv, ctx.battery,
                                          round_tariff(price, c, q_prev, bills_prev))
                trial_agg = ctx.base + trial.net.sum(axis=0)
                if gc.eue(trial_agg) > limit:
                    continue
                trial_w = (gc.evaluate(trial_agg)[0].sum()
                           + ctx.kappa * (trial.charge + trial.discharge).sum())
                if best is None or (rule == "oracle-w" and trial_w < best[1]):
                    best = (c, trial_w)
                if rule == "oracle":
                    break
            if best is not None:
                chosen = cert.certify(price, best[0], b_prev, limit, exact=False)  # report only
                chosen["method"] = "hindsight " + rule
        else:
            exact = rule == "cpr-exact"
            c_bar = cert.safe_curvature(price, b_prev, eue_prev, limit)
            candidates = [c for c in grid if c < c_bar] + ([c_bar] if np.isfinite(c_bar) else [])
            for c in candidates:
                out = cert.certify(price, c, b_prev, limit, exact)
                n_socp += out["n_socp"]
                tried.append(dict(c=c, eue_box=out["eue_box"], eue_bound=out["eue_bound"],
                                  certified=out["certified"], method=out["method"]))
                if out["certified"]:
                    chosen = out
                    if c == c_bar and c not in grid:
                        chosen["method"] += " (closed-form c_bar)"
                    break
        cert_time = time.time() - started
        if chosen is None or (rule.startswith("cpr") and not chosen["certified"]):
            c, tariff, held = None, tariff_prev, True     # hold: repost the previous tariff
        else:
            c, held = chosen["c"], False
            tariff = round_tariff(price, c, q_prev, bills_prev)
        responder_k = first if (held and tariff_prev_is_sq) else responder
        resp = responder_k.respond(ctx.load, ctx.pv, ctx.battery, tariff)
        q = resp.net
        bills = tariff.bills(q)
        wear = ctx.kappa * (resp.charge + resp.discharge).sum(axis=1)
        u = bills + wear
        agg = ctx.base + q.sum(axis=0)
        cost_new, right_new, left_new = gc.evaluate(agg)
        profit = float(bills.sum() + p0 @ ctx.base - cost_new.sum())
        w = float(cost_new.sum() + wear.sum())
        eue = gc.eue(agg)
        dq = q - q_prev
        d_q2 = float((dq ** 2).sum())
        d_profit = profit - profit_prev
        # (b) exact identity: dPi = c/2 sum ||dq||^2 - D_G(Q^k, Q^{k-1}) with the posted slope.
        breg = gc.bregman(agg, agg_prev, price, cost_t)
        d_g = float(breg.sum())
        identity_err = (abs(d_profit - (0.5 * c * d_q2 - d_g)) if not held else abs(d_profit))
        rec = dict(round=k, curvature=c, held=held, method="hold" if held else chosen["method"],
                   W=w, gap=w - ctx.w_star, profit=profit, profit_change=d_profit,
                   prosumer_cost=float(u.sum()), eue=eue, limit=limit,
                   ir_max_increase=float((u - u_prev).max()),
                   bregman=d_g, profit_identity_error=identity_err,
                   max_move=float(np.abs(dq).max()), cert_time=cert_time, n_socp=n_socp,
                   tried=tried)
        if not held:
            rec["ir_strong_slack"] = float((u - u_prev + 0.5 * c * (dq ** 2).sum(axis=1)).max())
            lo, hi = chosen["lo"], chosen["hi"]
            b_new = q - ctx.net
            rec["box_containment"] = float(np.mean(np.all(
                (b_new >= lo - RANGE_TOL) & (b_new <= hi + RANGE_TOL), axis=1)))
            upper, lower = cert.aggregate(hi), cert.aggregate(lo)
            rec["aggregate_inside"] = bool(np.all(agg <= upper + 1e-3)
                                           and np.all(agg >= lower - 1e-3))
            rec["eue_bound"] = chosen["eue_bound"]
            rec["eue_box"] = chosen["eue_box"]
            # Certified worst-case ISO loss: D_t is convex with D_t(Q^{k-1}_t) = 0, so its
            # maximum over [lower_t, upper_t] sits at an end.
            d_bar = np.maximum(gc.bregman(lower, agg_prev, price, cost_t),
                               gc.bregman(upper, agg_prev, price, cost_t))
            rec["loss_bound"] = float(d_bar.sum())
            at_risk = upper > gc.cap_total.min(axis=0) + 1e-9
            rec["min_upper_minus_prev_at_risk"] = (float((upper - agg_prev)[at_risk].min())
                                                   if at_risk.any() else None)
            alpha = 1.0 / c
            sum_alpha += alpha
            conv_lhs += alpha * (w - ctx.w_star + d_profit)
            alpha_dpi += alpha * d_profit
            # log the new pair (held rounds repeat an old pair: no information)
            hist_b.append(b_new)
            hist_pi.append(effective_prices(tariff.buy, tariff.quadratic, q))
        best_gap = min(best_gap, w - ctx.w_star)
        rec.update(sum_alpha=sum_alpha, conv_lhs=conv_lhs, conv_rhs=0.5 * dist0_sq,
                   best_gap=best_gap,
                   rate_bound=((0.5 * dist0_sq - alpha_dpi) / sum_alpha if sum_alpha > 0
                               else None))
        records.append(rec)
        if verbose:
            print(f"  {status} {rule} k={k} c={c} {rec['method']} eue={eue:.3f} "
                  f"bound={rec.get('eue_bound', float('nan')):.3f} gap={rec['gap']:.3f} "
                  f"dPi={d_profit:.3f} socp={n_socp} {cert_time:.1f}s", flush=True)
        if not held:
            tariff_prev, tariff_prev_is_sq = tariff, False
        q_prev, bills_prev, u_prev, profit_prev, w_prev = q, bills, u, profit, w
        agg_prev, cost_t, right, left, eue_prev = agg, cost_new, right_new, left_new, eue
    return dict(records=records, w_star=ctx.w_star, dist0_sq=dist0_sq, limit=limit)


def summarize(name, out):
    recs = out["records"][1:]
    w0, w_star = out["records"][0]["W"], out["w_star"]
    posted = [r for r in recs if not r["held"]]
    target = w0 - 0.99 * (w0 - w_star)
    r99 = next((r["round"] for r in recs if r["W"] <= target), None)
    return dict(
        name=name, limit=out["limit"], eue0=out["records"][0]["eue"],
        max_eue=max(r["eue"] for r in recs),
        rounds_over_limit=sum(r["eue"] > out["limit"] + 1e-9 for r in recs),
        holds=sum(r["held"] for r in recs),
        gap0=w0 - w_star, final_gap=recs[-1]["gap"], best_gap=recs[-1]["best_gap"],
        rounds_99=r99,
        curvatures=[r["curvature"] for r in recs],
        max_ir_increase=max(r["ir_max_increase"] for r in recs),
        max_ir_strong_slack=max((r["ir_strong_slack"] for r in posted), default=None),
        min_profit_change=min(r["profit_change"] for r in recs),
        total_profit_change=recs[-1]["profit"] - out["records"][0]["profit"],
        prosumer_gain=out["records"][0]["prosumer_cost"] - recs[-1]["prosumer_cost"],
        max_identity_error=max(r["profit_identity_error"] for r in recs),
        bound_holds=all(r["eue"] <= r["eue_bound"] + 1e-6 for r in posted),
        box_containment=min((r["box_containment"] for r in posted), default=None),
        aggregate_inside=all(r["aggregate_inside"] for r in posted),
        loss_bound_holds=all(r["bregman"] <= r["loss_bound"] + 1e-6 for r in posted),
        convergence_holds=all(r["conv_lhs"] <= r["conv_rhs"] + 1e-6 for r in recs),
        rate_bound_holds=all(r["rate_bound"] is None or r["best_gap"] <= r["rate_bound"] + 1e-6
                             for r in recs),
        n_socp=sum(r["n_socp"] for r in recs),
        cert_time=sum(r["cert_time"] for r in recs),
    )


def fmt(v, spec=".3f"):
    if v is None:
        return "–"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "NO"
    return format(v, spec)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--status", default="flat,tou")
    parser.add_argument("--rules", default=None)
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--limit", type=float, default=None,
                        help="absolute EUE limit (kWh per day) instead of status quo + margin")
    parser.add_argument("--prosumers", type=int, default=40)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--tag", default=None)
    args = parser.parse_args()
    rounds = args.rounds or (6 if args.quick else 30)
    rules = (args.rules.split(",") if args.rules else    # the rules reported in THEORY.md
             ["cpr-exact", "cpr-ball", "oracle", "oracle-w", "fixed:0.1", "fixed:1", "fixed:10",
              "fixed:100"])
    statuses = args.status.split(",")
    tag = args.tag or (("quick" if args.quick else "full") + f"_seed{args.seed}")
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    ctx = Context(seed=args.seed, n_prosumers=args.prosumers)
    pool = ProcessPoolExecutor(args.workers) if args.workers > 1 else None
    summaries, raw = [], {}
    try:
        for status in statuses:
            for rule in rules:
                name = f"{status}, {rule}"
                out = run(ctx, rule, rounds, status, args.margin, pool=pool, limit=args.limit)
                raw[name] = out
                summaries.append(summarize(name, out))
                print(name, {k: v for k, v in summaries[-1].items() if k != "curvatures"},
                      flush=True)
    finally:
        if pool is not None:
            pool.shutdown()
    elapsed = time.time() - started
    lines = [f"# E4: certified Pareto rounds ({tag})", "",
             f"Seed {args.seed}, {args.prosumers} prosumers, share 0.3, 12 capacity scenarios, "
             f"{rounds} billed stationary days. Price of round k = expected merit-order price at "
             f"round k-1's aggregate. Limit = "
             + (f"{args.limit} kWh" if args.limit is not None
                else f"status-quo EUE + {args.margin} kWh")
             + f". Planner W* = {ctx.w_star:.3f}. Run time {elapsed:.0f} s.", "",
             "| run | limit | max EUE | rounds over limit | holds | gap at 0 | final gap | best gap | "
             "rounds to 99% | max IR increase | min profit change | prosumer gain | ISO gain | "
             "bound holds | containment | cone programs |",
             "|" + "---|" * 16]
    for s in summaries:
        lines.append("| " + " | ".join([
            s["name"], fmt(s["limit"], ".2f"), fmt(s["max_eue"], ".2f"),
            str(s["rounds_over_limit"]), str(s["holds"]), fmt(s["gap0"], ".2f"),
            fmt(s["final_gap"], ".3f"), fmt(s["best_gap"], ".3f"), fmt(s["rounds_99"], "d"),
            fmt(s["max_ir_increase"], ".1e"), fmt(s["min_profit_change"], ".2f"),
            fmt(s["prosumer_gain"], ".2f"), fmt(s["total_profit_change"], ".2f"),
            fmt(s["bound_holds"]), fmt(s["box_containment"], ".3f"), str(s["n_socp"])]) + " |")
    lines += ["", "Curvatures posted per round (– = hold):", ""]
    for s in summaries:
        cs = ", ".join("–" if c is None else f"{c:.3g}" for c in s["curvatures"])
        lines.append(f"- {s['name']}: {cs}")
    lines += ["", "Theory checks (all runs): "
              f"max profit-identity error {max(s['max_identity_error'] for s in summaries):.1e}; "
              f"convergence inequality holds: "
              f"{all(s['convergence_holds'] for s in summaries)}; rate bound holds: "
              f"{all(s['rate_bound_holds'] for s in summaries)}; certified ISO-loss bound holds: "
              f"{all(s['loss_bound_holds'] for s in summaries)}.", ""]
    (OUT / f"cpr_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"cpr_{tag}.json").write_text(json.dumps(dict(summaries=summaries, raw=raw,
                                                         args=vars(args)),
                                                    indent=1, default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
