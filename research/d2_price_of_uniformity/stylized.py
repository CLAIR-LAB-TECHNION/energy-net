"""
Numerical check of THEORY.md P2-P5 on the stylized instance.

N identical lossless batteries (rate r, energy E = m r, start empty), a flat
valley of length L_v and a flat evening peak of length L_p, quadratic
generation cost a/2 y^2 (marginal cost = a y). Prosumers have no load, so
their net exchange is the battery schedule. Responses are exact LP best
responses (energy_net.market.LPBestResponse).

Run:  python -m research.d2_price_of_uniformity.stylized
"""

import json
import pathlib

import numpy as np

from energy_net.market import BatteryFleet, LPBestResponse, PersonalTariffs
from energy_net.market import designs

OUT = pathlib.Path(__file__).resolve().parent / "results"
T = 48
VALLEY = slice(0, 16)
PEAK = slice(32, 40)
L_V, L_P = 16, 8
D_VALLEY, D_MID, D_PEAK = 50.0, 100.0, 150.0
A = 1.0  # quadratic cost coefficient


def base_load():
    d = np.full(T, D_MID)
    d[VALLEY] = D_VALLEY
    d[PEAK] = D_PEAK
    return d


def cost(aggregate, base):
    return float(0.5 * A * np.sum((base + aggregate) ** 2))


def optimum(n, rate, m):
    """Per-battery first-best schedule (even spreading) and the supporting price."""
    energy = m * rate
    b = np.zeros(T)
    b[VALLEY] = energy / L_V
    b[PEAK] = -energy / L_P
    price = A * (base_load() + n * b)
    return b, price


def fleet(n, rate, m):
    return BatteryFleet.build(np.full(n, m * rate), np.full(n, rate), np.full(n, rate),
                              1.0, 1.0, np.zeros(n))


def respond(n, rate, m, tariffs, tie_break="identical", seed=0):
    zeros = np.zeros((n, T))
    model = LPBestResponse(degradation_cost=1e-3, tie_break=tie_break, seed=seed, quadratic="pwl")
    return model.respond(zeros, zeros, fleet(n, rate, m), tariffs).battery


def delta_formula(n, rate, m, k):
    side = lambda length: max(1.0 / k - m / length, 0.0)
    return 0.5 * A * n ** 2 * rate ** 2 * m * (side(L_V) + side(L_P))


def run_price_of_uniformity(rate=1.0, m=4, ns=(10, 20, 40, 80), ks=(1, 2, 4)):
    rows = []
    base = base_load()
    for n in ns:
        b_star, price = optimum(n, rate, m)
        opt = cost(n * b_star, base)
        passive = cost(np.zeros(T), base)
        assignment_cache = {}
        for k in ks:
            if k == 1:
                tariffs = PersonalTariffs.uniform(price, price, n)
            else:
                assignment = assignment_cache.setdefault(k, np.arange(n) % k)
                tariffs = designs.staggered_groups(price, k, assignment, tilt=1e-3)
            x = respond(n, rate, m, tariffs).sum(axis=0)
            rows.append({
                "N": n, "K": k, "design": "uniform" if k == 1 else f"groups-{k}",
                "excess_cost_sim": cost(x, base) - opt,
                "excess_cost_formula": delta_formula(n, rate, m, k),
                "value_capture": (passive - cost(x, base)) / (passive - opt),
            })
        # personal reference (P5a) and knife-edge checks (P2)
        reference = designs.personal_reference(price, np.tile(b_star, (n, 1)), curvature=0.5)
        x = respond(n, rate, m, reference).sum(axis=0)
        rows.append({"N": n, "K": n, "design": "personal-reference",
                     "excess_cost_sim": cost(x, base) - opt, "excess_cost_formula": 0.0,
                     "value_capture": (passive - cost(x, base)) / (passive - opt)})
        rng = np.random.default_rng(n)
        noise = rng.uniform(-0.05, 0.05, T)  # a tiny common price error
        for name, tariffs, tie in [
            ("uniform, random tie-break", PersonalTariffs.uniform(price, price, n), "random"),
            ("uniform + 0.05 noise, random tie-break",
             PersonalTariffs.uniform(price + noise, price + noise, n), "random"),
            ("personal-reference + 0.05 noise",
             designs.personal_reference(price + noise, np.tile(b_star, (n, 1)), 0.5), "identical"),
        ]:
            x = respond(n, rate, m, tariffs, tie_break=tie, seed=n).sum(axis=0)
            rows.append({"N": n, "K": None, "design": name,
                         "excess_cost_sim": cost(x, base) - opt, "excess_cost_formula": None,
                         "value_capture": (passive - cost(x, base)) / (passive - opt)})
    return rows


def run_reliability(n=40, rate=1.0, m=4, headroom=15.0):
    """P4: valley capacity d_v + h with h < N r; shed = (d + x - kappa)^+ in the valley."""
    base = base_load()
    kappa = base.copy()
    kappa[VALLEY] = D_VALLEY + headroom
    kappa[~np.isin(np.arange(T), np.arange(16))] = np.inf
    b_star, price = optimum(n, rate, m)
    rows = []
    designs_list = [("no storage use (flat price)", None, None)]
    designs_list += [("uniform marginal-cost price", PersonalTariffs.uniform(price, price, n), None)]
    for k in (2, 3, 4):
        designs_list.append((f"{k} staggered groups",
                             designs.staggered_groups(price, k, np.arange(n) % k, tilt=1e-3), k))
    designs_list.append(("personal reference",
                         designs.personal_reference(price, np.tile(b_star, (n, 1)), 0.5), None))
    for name, tariffs, k in designs_list:
        x = np.zeros(T) if tariffs is None else respond(n, rate, m, tariffs).sum(axis=0)
        shed = float(np.maximum(base + x - kappa, 0.0).sum())
        peak_after = float((base + x)[PEAK].max())
        rows.append({"design": name, "valley_shed": shed, "evening_peak": peak_after,
                     "bound_uniform": m * (n * rate - headroom) if k is None and tariffs is not None
                     and name.startswith("uniform") else None})
    return rows


def _table(rows, keys):
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        cells = []
        for key in keys:
            v = r.get(key)
            cells.append("" if v is None else (f"{v:.3g}" if isinstance(v, float) else str(v)))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(exist_ok=True)
    pou = run_price_of_uniformity()
    rel = run_reliability()
    (OUT / "stylized.json").write_text(json.dumps({"price_of_uniformity": pou,
                                                   "reliability": rel}, indent=2))
    text = ["# Stylized results (THEORY.md P2-P5)", "",
            "## Table 1: excess cost over the first-best (simulated vs closed form)", "",
            _table(pou, ["N", "design", "excess_cost_sim", "excess_cost_formula", "value_capture"]),
            "", "## Table 2: reliability (valley headroom 15 < N r = 40)", "",
            _table(rel, ["design", "valley_shed", "bound_uniform", "evening_peak"])]
    (OUT / "stylized.md").write_text("\n".join(text) + "\n")
    print("\n".join(text))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for k, color in zip((1, 2, 4), ("C3", "C1", "C2")):
            sub = [r for r in pou if r["K"] == k]
            ns = [r["N"] for r in sub]
            ax[0].plot(ns, [r["excess_cost_formula"] for r in sub], "-", color=color,
                       label=f"K={k} formula")
            ax[0].plot(ns, [r["excess_cost_sim"] for r in sub], "o", color=color)
            ax[1].plot(ns, [r["value_capture"] for r in sub], "o-", color=color, label=f"K={k}")
        sub = [r for r in pou if r["design"] == "personal-reference"]
        ax[1].plot([r["N"] for r in sub], [r["value_capture"] for r in sub], "s-", color="C0",
                   label="personal reference")
        ax[0].set(xlabel="number of batteries N", ylabel="excess cost", xscale="log", yscale="log",
                  title="Price of uniformity ~ N^2 / K")
        ax[1].set(xlabel="number of batteries N", ylabel="share of flexibility value captured",
                  xscale="log", ylim=(0, 1.05), title="Value capture vs adoption")
        ax[0].legend(fontsize=8)
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / "stylized.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
