"""
E3: revealed-preference certificates for a new tariff (THEORY.md, C3) and the
safe-deployment rule (#4).

History: each prosumer's metered usage under a mix of tariffs (flat, TOU,
dynamic, personal-reference). From each logged day the ISO computes the
effective marginal price pi_k = grad bill_k(q_k) (no model needed) and, with
the day's net load n_k, the device schedule b_k = q_k - n_k. For a new
personal-reference tariff it computes, per prosumer and interval, the range of
responses consistent with SOME convex device cost (identified_set.py), sums
the upper ends into a certified worst-case aggregate, and bounds the expected
unserved energy (EUE) and generation cost with it.

Checks:
  * the true response lies inside every identified set (containment);
  * realized EUE <= certified EUE bound, realized cost <= certified cost bound;
  * the bounds shrink as history grows (nested data);
  * the #4 loop never deploys an uncertified tariff and never violates the limit.
With noisy net-load estimates the logged pairs are no longer exactly
rationalizable; the sets then use the minimal Afriat slack and we report
the containment rate.

Run:  python -m research.e3_rp_certificate.certificate [--quick]
"""

import argparse
import json
import pathlib
import time

import numpy as np

from energy_net.market import LPBestResponse, PersonalTariffs, designs, make_synthetic_market
from energy_net.market.generation import economic_dispatch
from research.e3_rp_certificate.identified_set import IdentifiedSet, afriat_slack, effective_prices

OUT = pathlib.Path(__file__).resolve().parent / "results"
KINDS = ("flat", "tou", "dynamic", "personal")


class World:
    def __init__(self, seed=0, n_prosumers=40, days=20, share=0.3, n_scenarios=12):
        self.market = make_synthetic_market(n_prosumers=n_prosumers, days=days, seed=seed,
                                            prosumer_energy_share=share)
        self.n_scenarios = n_scenarios
        self.responder = LPBestResponse(degradation_cost=self.market.degradation_cost,
                                        tie_break="none", quadratic="exact")
        self.rng = np.random.default_rng([seed, 3])
        self._plans = {}

    def inputs(self, day):
        return self.market.day_inputs(day)

    def capacity(self, day):
        return self.market.scenarios(day, self.n_scenarios)

    def plan(self, day):
        if day not in self._plans:
            load, pv, _ = self.inputs(day)
            sol = self.market.plan(day, self.capacity(day))
            self._plans[day] = (sol.marginal_cost, load - pv + sol.battery)
        return self._plans[day]

    def history_tariff(self, kind, day) -> PersonalTariffs:
        load, _, _ = self.inputs(day)
        n, t = load.shape
        if kind == "flat":
            return PersonalTariffs.uniform(np.full(t, 0.30), np.full(t, 0.30), n)
        if kind == "tou":
            return designs.time_of_use(n, t)
        if kind == "dynamic":
            phase = self.rng.uniform(0, 2 * np.pi)
            curve = 0.25 + 0.12 * np.sin(2 * np.pi * np.arange(t) / t + phase)
            curve = np.clip(curve + 0.03 * self.rng.standard_normal(t), 0.05, None)
            return PersonalTariffs.uniform(curve, curve, n)
        if kind == "personal":
            price, q_star = self.plan(day)
            c = 1.0 if (day // len(KINDS)) % 2 == 0 else 0.1
            return designs.personal_reference(price, q_star + 0.2 * self.rng.standard_normal(
                q_star.shape), c)
        raise ValueError(kind)

    def respond(self, day, tariffs):
        load, pv, _ = self.inputs(day)
        return self.responder.respond(load, pv, self.market.population.battery, tariffs).net


def device_price(tariffs: PersonalTariffs, net_load: np.ndarray) -> np.ndarray:
    """Marginal price seen by the device at b = 0: a = buy + c n (so pi(b) = a + c b)."""
    return tariffs.buy + tariffs.quadratic[:, None] * net_load


def device_tariff(a: np.ndarray, curvature: float, net_load: np.ndarray) -> PersonalTariffs:
    """The tariff whose device-space marginal price is a + c b on a day with net load n."""
    buy = a - curvature * net_load
    return PersonalTariffs.individual(buy, buy, curvature, np.zeros(a.shape[0]))


def log_day(world, day, tariffs, net_noise=0.0, rng=None):
    """(b [N, T], pi [N, T], q [N, T]) of one logged day; b uses the ISO's net-load estimate."""
    load, pv, _ = world.inputs(day)
    q = world.respond(day, tariffs)
    pi = effective_prices(tariffs.buy, tariffs.quadratic, q)
    n_hat = load - pv
    if net_noise > 0:
        n_hat = n_hat + net_noise * rng.standard_normal(n_hat.shape)
    return q - n_hat, pi, q


def certify(world, day, tariffs, hist_b, hist_pi, net_noise=0.0, rng=None, slack_floor=1e-7,
            structure=False):
    """Identified ranges for every prosumer and the certified aggregate bounds.

    ``structure=True`` adds the storage assumptions (power limit = largest logged |b|,
    no energy creation over the day); otherwise the sets use revealed preference only.
    """
    load, pv, base = world.inputs(day)
    n_hat = load - pv
    if net_noise > 0:
        n_hat = n_hat + net_noise * rng.standard_normal(n_hat.shape)
    n, t = load.shape
    curvature = float(tariffs.quadratic[0])
    lo, hi, slacks = np.empty((n, t)), np.empty((n, t)), np.empty(n)
    sets, fallbacks = [], 0
    for i in range(n):
        slack = max(slack_floor, afriat_slack(hist_b[:, i], hist_pi[:, i]) * 1.01)
        ident = IdentifiedSet(hist_b[:, i], hist_pi[:, i], slack=slack,
                              rate=float(np.abs(hist_b[:, i]).max()) if structure else None,
                              storage=structure)
        a = tariffs.buy[i] + curvature * n_hat[i]
        lo[i], hi[i] = ident.bounds(a, curvature)
        fallbacks += ident.fallbacks
        slacks[i] = slack
        sets.append((ident, a))
    q_lo, q_hi = n_hat + lo, n_hat + hi
    upper = base + q_hi.sum(axis=0)
    lower = base + q_lo.sum(axis=0)
    capacity = world.capacity(day)
    cap_total = capacity.sum(axis=1)  # [S, T]
    eue_bound = float(np.maximum(upper[None, :] - cap_total, 0.0).sum(axis=1).mean())
    d = economic_dispatch(upper, capacity, world.market.fleet.costs, world.market.fleet.voll)
    cost_bound = float((d.generation_cost + world.market.fleet.voll * d.shed).sum(axis=1).mean())
    return dict(q_lo=q_lo, q_hi=q_hi, upper=upper, lower=lower, eue_bound=eue_bound,
                cost_bound=cost_bound, slack=slacks, sets=sets, n_hat=n_hat, curvature=curvature,
                fallbacks=fallbacks)


def realized(world, day, q):
    _, _, base = world.inputs(day)
    demand = base + q.sum(axis=0)
    d = economic_dispatch(demand, world.capacity(day), world.market.fleet.costs,
                          world.market.fleet.voll)
    return dict(aggregate=demand, eue=float(d.shed.sum(axis=1).mean()),
                cost=float((d.generation_cost + world.market.fleet.voll * d.shed)
                           .sum(axis=1).mean()))


def evaluate(world, day, cert, tariffs, tol=1e-4):
    q = world.respond(day, tariffs)
    real = realized(world, day, q)
    inside_box = (q >= cert["q_lo"] - tol) & (q <= cert["q_hi"] + tol)
    contained = [ident.contains(q[i] - cert["n_hat"][i], a, cert["curvature"], tol=1e-5)
                 for i, (ident, a) in enumerate(cert["sets"])]
    return dict(
        curvature=cert["curvature"],
        width_mean=float((cert["q_hi"] - cert["q_lo"]).mean()),
        width_max=float((cert["q_hi"] - cert["q_lo"]).max()),
        aggregate_width_mean=float((cert["upper"] - cert["lower"]).mean()),
        box_containment=float(inside_box.all(axis=1).mean()),
        set_containment=float(np.mean(contained)),
        aggregate_inside=bool(np.all(real["aggregate"] <= cert["upper"] + 1e-3)
                              and np.all(real["aggregate"] >= cert["lower"] - 1e-3)),
        certified_peak=float(cert["upper"].max()), realized_peak=float(real["aggregate"].max()),
        eue_bound=cert["eue_bound"], eue=real["eue"],
        cost_bound=cert["cost_bound"], cost=real["cost"],
        max_slack=float(cert["slack"].max()),
        solver_fallbacks=int(cert["fallbacks"]),
    ), q


def build_history(world, days, net_noise=0.0, rng=None, return_last=False):
    hb, hp, last = [], [], None
    for k, day in enumerate(days):
        tariffs = world.history_tariff(KINDS[k % len(KINDS)], day)
        b, pi, _ = log_day(world, day, tariffs, net_noise, rng)
        hb.append(b); hp.append(pi)
        if float(tariffs.quadratic[0]) == 1.0:
            load, pv, _ = world.inputs(day)
            last = device_price(tariffs, load - pv)
    if return_last:
        return np.stack(hb), np.stack(hp), last
    return np.stack(hb), np.stack(hp)


def baseline_eue(world, day):
    load, pv, base = world.inputs(day)
    return realized(world, day, load - pv)["eue"]


def run_loop(world, rule, hist_b, hist_pi, a_last, first_day, n_days, thetas=(0.0, 0.25, 0.5, 1.0)):
    """Deploy one certified step per day; ``rule`` picks among the certified menu."""
    entries = []
    hb, hp = hist_b.copy(), hist_pi.copy()
    a_prev = a_last
    for day in range(first_day, first_day + n_days):
        limit = baseline_eue(world, day)  # "certified no worse than no flexibility"
        price_d, q_star_d = world.plan(day)
        load_d, pv_d, _ = world.inputs(day)
        net_d = load_d - pv_d
        target_d = device_price(designs.personal_reference(price_d, q_star_d, 1.0), net_d)
        target_cost = realized(world, day, world.respond(day, device_tariff(target_d, 1.0, net_d)))
        best, menu = None, []
        for theta in thetas:
            a_theta = (1 - theta) * a_prev + theta * target_d
            tariffs = device_tariff(a_theta, 1.0, net_d)
            cert = certify(world, day, tariffs, hb, hp, structure=True)
            safe = cert["eue_bound"] <= limit + 1e-9
            menu.append(dict(theta=theta, eue_bound=cert["eue_bound"],
                             cost_bound=cert["cost_bound"], safe=safe))
            if not safe:
                continue
            better = (best is None or (cert["cost_bound"] < best[1]["cost_bound"]
                                       if rule == "lowest cost bound" else theta > best[2]))
            if better:
                best = (tariffs, cert, theta, a_theta)
        if best is None:
            n, t = net_d.shape
            tariffs = PersonalTariffs.uniform(np.full(t, 0.30), np.full(t, 0.30), n)
            q = world.respond(day, tariffs)
            real = realized(world, day, q)
            entry = dict(day=day, choice="flat fallback", limit=limit, eue=real["eue"],
                         cost=real["cost"], eue_bound=None, cost_bound=None)
        else:
            tariffs, cert, theta, a_prev = best
            row, q = evaluate(world, day, cert, tariffs)
            entry = dict(day=day, choice=f"theta={theta}", limit=limit, eue=row["eue"],
                         cost=row["cost"], eue_bound=row["eue_bound"],
                         cost_bound=row["cost_bound"], set_containment=row["set_containment"])
        entry.update(menu=menu, target_cost=target_cost["cost"], target_eue=target_cost["eue"])
        pi = effective_prices(tariffs.buy, tariffs.quadratic, q)
        hb = np.concatenate([hb, (q - net_d)[None]])
        hp = np.concatenate([hp, pi[None]])
        entries.append(entry)
        print("loop", rule, entry, flush=True)
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    tag = "quick" if args.quick else "full"
    n_hist = 8 if args.quick else 12
    curvatures = (0.1, 1.0) if args.quick else (0.03, 0.1, 0.3, 1.0)
    loop_days = 2 if args.quick else 5
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.time()
    world = World(days=n_hist + 1 + loop_days)
    hist_days = list(range(n_hist))
    eval_day = n_hist
    hist_b, hist_pi, a_last = build_history(world, hist_days, return_last=True)
    price, q_star = world.plan(eval_day)

    # 1. Certificates for personal-reference tariffs on a new day (exact net loads).
    rows = []
    for structure in (False, True):
        for c in curvatures:
            tariffs = designs.personal_reference(price, q_star, c)
            cert = certify(world, eval_day, tariffs, hist_b, hist_pi, structure=structure)
            row, _ = evaluate(world, eval_day, cert, tariffs)
            row["history_days"] = n_hist
            row["sets"] = "RP + storage" if structure else "RP only"
            rows.append(row)
            print("certificate", row, flush=True)

    # 1b. Local steps: interpolate, in device space, from the last logged c = 1 tariff
    # towards the target design (planner price and reference) on the new day.
    local = []
    load_e, pv_e, _ = world.inputs(eval_day)
    target = device_price(designs.personal_reference(price, q_star, 1.0), load_e - pv_e)
    for theta in (0.0, 0.25, 0.5, 1.0):
        a_theta = (1 - theta) * a_last + theta * target
        tariffs = device_tariff(a_theta, 1.0, load_e - pv_e)
        cert = certify(world, eval_day, tariffs, hist_b, hist_pi, structure=True)
        row, _ = evaluate(world, eval_day, cert, tariffs)
        row["theta"] = theta
        local.append(row)
        print("local", theta, row, flush=True)

    # 2. Monotonicity in data: nested histories, one tariff.
    mono = []
    c_mono = 0.3
    tariffs = designs.personal_reference(price, q_star, c_mono)
    for k in sorted({max(2, n_hist // 4), n_hist // 2, n_hist}):
        cert = certify(world, eval_day, tariffs, hist_b[:k], hist_pi[:k], structure=True)
        row, _ = evaluate(world, eval_day, cert, tariffs)
        row["history_days"] = k
        mono.append(row)
        print("monotone", k, row, flush=True)

    # 3. Noisy net-load estimates (the ISO does not know n exactly).
    noisy = []
    for sigma in ((0.05,) if args.quick else (0.02, 0.05)):
        rng = np.random.default_rng([11, int(sigma * 1000)])
        nb, npi = build_history(world, hist_days, net_noise=sigma, rng=rng)
        tariffs = designs.personal_reference(price, q_star, 0.3)
        cert = certify(world, eval_day, tariffs, nb, npi, net_noise=sigma, rng=rng,
                       structure=True)
        row, _ = evaluate(world, eval_day, cert, tariffs)
        row["net_noise"] = sigma
        noisy.append(row)
        print("noisy", sigma, row, flush=True)

    # 4. Safe-deployment loop (#4): certify a menu of steps, deploy a certified one, log the day.
    loop = {rule: run_loop(world, rule, hist_b, hist_pi, a_last, eval_day + 1, loop_days)
            for rule in ("lowest cost bound", "largest certified step")}

    elapsed = time.time() - started
    lines = [f"# E3: revealed-preference certificates ({tag})", "",
             f"40 prosumers, share 0.3, {n_hist} history days cycling flat / TOU / dynamic / "
             f"personal-reference tariffs, evaluation on day {eval_day} with personal-reference "
             f"tariffs (planner price and reference). Run time {elapsed:.0f} s.", "",
             "## 1. Certificates on a new day (net loads known)", "",
             "Widths are per prosumer and interval (kWh); the aggregate width is the certified "
             "range of total load per interval. RP only = convexity of the device cost alone; "
             "RP + storage adds the power limit seen in the logs and no energy creation.", "",
             "| sets | c | mean width (kWh) | max width | aggregate width | set containment | "
             "aggregate inside | certified peak | realized peak | EUE bound | EUE | "
             "cost bound | cost |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['sets']} | {r['curvature']} | {r['width_mean']:.3f} | {r['width_max']:.2f} | "
                     f"{r['aggregate_width_mean']:.2f} | {r['set_containment']:.3f} | "
                     f"{'yes' if r['aggregate_inside'] else 'NO'} | {r['certified_peak']:.1f} | "
                     f"{r['realized_peak']:.1f} | {r['eue_bound']:.3f} | {r['eue']:.3f} | "
                     f"{r['cost_bound']:.1f} | {r['cost']:.1f} |")
    lines += ["", "## 1b. Local steps are certified tightly (RP + storage, c = 1)", "",
              "theta interpolates the device-space marginal price from the last logged c = 1 "
              "tariff (theta = 0) to the target design (theta = 1).", "",
              "| theta | mean width (kWh) | aggregate width | set containment | certified peak | "
              "realized peak | EUE bound | EUE |", "|---|---|---|---|---|---|---|---|"]
    for r in local:
        lines.append(f"| {r['theta']} | {r['width_mean']:.3f} | {r['aggregate_width_mean']:.2f} | "
                     f"{r['set_containment']:.3f} | {r['certified_peak']:.1f} | "
                     f"{r['realized_peak']:.1f} | {r['eue_bound']:.3f} | {r['eue']:.3f} |")
    lines += ["", f"## 2. More data, smaller sets (RP + storage, c = {c_mono})", "",
              "| history days | mean width | aggregate width | EUE bound | cost bound | "
              "set containment |", "|---|---|---|---|---|---|"]
    for r in mono:
        lines.append(f"| {r['history_days']} | {r['width_mean']:.3f} | "
                     f"{r['aggregate_width_mean']:.2f} | {r['eue_bound']:.3f} | "
                     f"{r['cost_bound']:.1f} | {r['set_containment']:.3f} |")
    lines += ["", "## 3. Noisy net-load estimates (RP + storage, c = 0.3)", "",
              "| sigma (kWh) | max Afriat slack | mean width | set containment | "
              "aggregate inside | EUE bound | EUE |", "|---|---|---|---|---|---|---|"]
    for r in noisy:
        lines.append(f"| {r['net_noise']} | {r['max_slack']:.2e} | {r['width_mean']:.3f} | "
                     f"{r['set_containment']:.3f} | {'yes' if r['aggregate_inside'] else 'NO'} | "
                     f"{r['eue_bound']:.3f} | {r['eue']:.3f} |")
    lines += ["", "## 4. Safe-deployment loop (#4)", "",
              "Limit = EUE without any battery use that day. Menu = steps theta in "
              "{0, 0.25, 0.5, 1} from the last deployed tariff towards that day's target design "
              "(device space, c = 1), certified with RP + storage sets; flat tariff if none is "
              "certified. Target cost = realized cost had the full target been posted.", ""]
    fmt = (lambda v: "-" if v is None else f"{v:.3f}")
    for rule, entries in loop.items():
        lines += [f"Rule: **{rule}**", "",
                  "| day | deployed | limit | EUE bound | realized EUE | cost bound | "
                  "realized cost | target cost |", "|---|---|---|---|---|---|---|---|"]
        for e in entries:
            lines.append(f"| {e['day']} | {e['choice']} | {e['limit']:.3f} | "
                         f"{fmt(e['eue_bound'])} | {e['eue']:.3f} | {fmt(e['cost_bound'])} | "
                         f"{e['cost']:.3f} | {e['target_cost']:.3f} |")
        lines.append("")
    (OUT / f"certificate_{tag}.md").write_text("\n".join(lines), encoding="utf-8")
    (OUT / f"certificate_{tag}.json").write_text(
        json.dumps(dict(certificates=rows, local=local, monotone=mono, noisy=noisy, loop=loop),
                   indent=1,
                   default=float), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
