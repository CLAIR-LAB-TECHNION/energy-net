"""Tables of the H5 experiment. All money is cu per prosumer and day."""

import numpy as np

TOL = 0.01                      # cu per day: smaller extra costs do not count as worse off


def cells(runs):
    """setting -> design -> behaviour -> list of runs over seeds. setting = (n, days, share,
    drift, wear)."""
    out = {}
    for (seed, n, days, share, drift, wear, design, beh), r in sorted(runs.items()):
        out.setdefault((n, days, share, drift, wear), {}).setdefault(design, {}) \
            .setdefault(beh, []).append(r)
    return out


def measures(rs):
    extra = np.concatenate([r["extra"] for r in rs])
    m = lambda k: float(np.mean([r[k] for r in rs]))
    se = lambda k: float(np.std([r[k] for r in rs], ddof=1) / np.sqrt(len(rs))) if len(rs) > 1 else 0.
    return dict(worse=float(np.mean(extra > TOL)), q95=float(np.quantile(extra, 0.95)),
                saving=-float(extra.mean()), profit=m("profit"), profit_se=se("profit"),
                gain=m("gain"), gain_se=se("gain"), eue=m("eue"), old=m("old_eue"),
                moved=m("moved"), error=m("error"), gap=m("gap"), seeds=len(rs))


def write(runs, out):
    lines = ["# H5: five guarantees with prosumers that plan ahead", "",
             "Money is in cu per prosumer and day, against the old flat tariff.", "",
             "- **Worse off:** share of prosumers with a higher total cost over the program"
             f" (more than {TOL} cu per day).",
             "- **ISO profit:** change of the ISO's profit.",
             "- **Left after protection:** ISO profit minus the smallest flat discount that brings"
             " the share worse off to 5%. The discount is chosen with hindsight, which favours"
             " the design.",
             "- **Gain:** welfare gain, and its share of the gain with a separate battery meter"
             " and day-by-day prosumers.",
             "- **Unserved:** unserved energy, new / old (kWh per day, whole system).",
             "- **Moved:** how far planning moved the baseline (kWh per prosumer and day).",
             "- Behaviours: `day` = every day on its own, `rule` = one-day plans that value"
             " measuring days at past prices, `alone` = one prosumer plans the whole program and"
             " nobody else does (its row reports the planner's own numbers only), `whole` = all"
             " plan the whole program, `half` = every second prosumer does, `coalition` = all"
             " plan and count each other's bills.", ""]
    verdict = []
    for setting, designs in cells(runs).items():
        n, days, share, drift, wear = setting
        ref = designs.get("known", {}).get("day")
        ref = measures(ref)["gain"] if ref else float("nan")
        lines += [f"## {days} days, {n} prosumers, flexible share {share}, drift {drift},"
                  f" wear x{wear:g}", "",
                  "| Baseline rule | Behaviour | Worse off | Mean saving | ISO profit | Left after"
                  " protection | Gain | Unserved | Moved | Seeds |", "|---|---|---|---|---|---|---|---|---|---|"]
        for name, behs in designs.items():
            ok, worst = True, np.inf
            stats = {b: measures(r) for b, r in behs.items()}
            real = {b: s for b, s in stats.items() if b != "alone"}
            m = max(max(s["q95"] for s in real.values()), 0.0)     # one discount for all behaviours
            for b, s in stats.items():
                left = s["profit"] - m
                if b != "alone":
                    worst = min(worst, left)
                    ok &= left >= 0 and s["eue"] <= 1e-6 and s["gain"] >= 0.9 * ref
                    lines.append(f"| {name} | {b} | {s['worse']:.0%} | {s['saving']:.2f} |"
                                 f" {s['profit']:.2f} ({s['profit_se']:.2f}) | {left:.2f} |"
                                 f" {s['gain']:.2f} ({s['gain'] / ref:.0%}) |"
                                 f" {s['old'] + s['eue']:.2f} / {s['old']:.2f} | {s['moved']:.1f} |"
                                 f" {s['seeds']} |")
                else:
                    lines.append(f"| {name} | {b} | {s['worse']:.0%} | {s['saving']:.2f} | | | | |"
                                 f" {s['moved']:.1f} | {s['seeds']} |")
            low = min(s["gain"] for s in real.values()) / ref
            verdict.append((setting, name, "yes" if ok else "no", worst, low, m,
                            "+".join(real)))
        lines.append("")
    head = ["## Verdict per design", "",
            "All five = with one discount for every behaviour that was run: at most 5% worse off,"
            " ISO profit not negative, unserved energy not higher, at least 90% of the reference"
            " gain.", "",
            "| Setting (days, prosumers, share, drift, wear) | Baseline rule | All five |"
            " Discount | Worst left after protection | Worst gain | Behaviours |",
            "|---|---|---|---|---|---|---|"]
    for (n, days, share, drift, wear), name, ok, worst, low, m, b in verdict:
        head.append(f"| {days}, {n}, {share}, {drift}, x{wear:g} | {name} | {ok} | {m:.2f} |"
                    f" {worst:.2f} | {low:.0%} | {b} |")
    (out / "summary.md").write_text("\n".join(lines + head) + "\n", encoding="utf-8")
