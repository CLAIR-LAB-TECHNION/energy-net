"""Tables of the large-market experiment. The rules are fixed in LARGE_MARKET.md."""

import numpy as np

PILOT, TOL, AIM, LIMIT, SHARE, SETTLED = 100, 0.01, 0.03, 0.05, 0.9, 0.01
ONE_METER, SETTINGS = ("frozen", "learn", "own30", "wait"), 8


def group(runs, keep):
    """setting -> design -> behaviour -> [(seed, meta, extra)], setting = (grid, scenario, share,
    days, n)."""
    out = {}
    for (n, days, seed, private, share, scenario, grid, case), (m, x) in sorted(runs.items()):
        design, behaviour = case.split(":")
        if keep(seed, private) and behaviour[0] != "c":
            out.setdefault((grid, scenario, share, days, n), {}).setdefault(design, {}) \
                .setdefault(behaviour, []).append((seed, m, x))
    return out


def discount(pilot, setting, design):
    """Smallest flat discount with at most 3% worse off in the pilot markets, per behaviour."""
    for (grid, scenario, share, days, _), designs in pilot.items():
        if (grid, scenario, share, days) == setting[:4] and design in designs:
            return max(0.0, max(float(np.quantile(np.concatenate([x for *_, x in rs]), 1 - AIM))
                                for rs in designs[design].values()) - TOL)
    return None


def judge(rs, m, ref):
    """(all four hold on average, the four numbers, share of single markets in which all hold)"""
    one = lambda r: np.array([np.mean(r[2] - m > TOL), r[1]["profit"] - m, r[1]["eue"],
                              r[1]["gain"] / ref[r[0]] if r[0] in ref else np.nan])
    x = np.array([one(r) for r in rs])
    good = lambda y: y[0] <= LIMIT and y[1] >= 0 and y[2] <= 1e-6 and y[3] >= SHARE
    avg = x.mean(0)
    known = [ref[r[0]] for r in rs if r[0] in ref]
    avg[3] = np.mean([r[1]["gain"] for r in rs]) / np.mean(known) if known else np.nan
    return good(avg), avg, np.mean([good(y) for y in x])


def verdict(passed):
    """passed: design -> list of True/False over settings."""
    if not passed or any(len(p) < SETTINGS for p in passed.values()):
        return f"no verdict yet, some designs have fewer than {SETTINGS} settings"
    if any(all(p) for p in passed.values()):
        return "one simple design meets all five in every setting: the trade-off is too easy"
    if all(np.mean(p) <= 0.5 for p in passed.values()):
        return "every simple design fails in half of the settings or more: the trade-off is real"
    return "inconclusive"


def write(folder):
    from research.h5_strategic.large_market import load
    runs = load(folder)
    pilot = group(runs, lambda s, p: s >= PILOT and p == 0)
    main = group(runs, lambda s, p: s < PILOT and p == 0)
    lines = ["# H5: large markets of prosumers that plan", "",
             "Money in cu per prosumer and day. Rules and terms: [LARGE_MARKET.md]"
             "(../../LARGE_MARKET.md). The discount comes from separate pilot markets.", ""]
    for n in sorted({s[4] for s in main}):
        passed = {}
        lines += [f"## {n:,} prosumers", "",
                  "| Grid | Scenario | Flexible share | Days | Design | Behaviour | Discount |"
                  " Worse off | ISO profit after it | Unserved energy change (kWh) | Gain |"
                  " Last price change | All hold | Single markets | Markets |",
                  "|" + "---|" * 15]
        for setting, designs in main.items():
            if setting[4] != n:
                continue
            ref = {s: m["gain"] for s, m, _ in designs.get("known", {}).get("day", [])}
            for d in ONE_METER:
                # without moves, "wait" is the same design as "frozen"
                same = "frozen" if d == "wait" and setting[1] == "stay" else d
                m = discount(pilot, setting, same)
                if same not in designs or m is None:
                    continue
                oks = []
                for b, rs in designs[same].items():
                    ok, (w, p, u, g), single = judge(rs, m, ref)
                    gap = max((r[1]["gaps"] or [0.0])[-1] for r in rs)
                    note = "" if gap <= SETTLED else " (not settled)"
                    oks.append(ok)
                    lines.append("| " + " | ".join(map(str, setting[:4])) + f" | {d} | {b} |"
                                 f" {m:.2f} | {w:.1%} | {p:.2f} | {u:+.4f} | {g:.0%} |"
                                 f" {gap:.3f}{note} | {'yes' if ok else 'no'} | {single:.0%} |"
                                 f" {len(rs)} |")
                passed.setdefault(d, []).append(all(oks))
        lines += ["", f"**{n:,} prosumers.** Settings passed under every behaviour: "
                  + ", ".join(f"{d} {sum(p)} of {len(p)}" for d, p in passed.items())
                  + (f". By the rule: {verdict(passed)}." if n == 10000 else ". No verdict at this size."),
                  ""]
    lines += spread(runs) + coalitions(runs)
    (folder.parent / "large_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def spread(runs):
    """Theorem H5.6(b): same public information, prosumers drawn again."""
    cells = {}
    for (n, days, seed, private, share, scenario, grid, case), (m, x) in runs.items():
        cells.setdefault((grid, scenario, share, days, seed, case, n), []).append(
            (np.mean(x > TOL), m["profit"], m["gain"]))
    rows = [(k, np.array(v)) for k, v in sorted(cells.items()) if len(v) > 4]
    if not rows:
        return []
    out = ["## Spread between markets with the same public information", "",
           "Standard deviation over redrawn prosumers, and the same times the root of N. Theory"
           " (H5.6) says that the second number does not grow with N.", "",
           "| Grid | Scenario | Case | Prosumers | Draws | Worse off | ISO profit | Gain |"
           " Worse off x root N | ISO profit x root N |", "|" + "---|" * 10]
    for (grid, scenario, _, _, _, case, n), v in rows:
        s = v.std(0, ddof=1)
        out.append(f"| {grid} | {scenario} | {case} | {n:,} | {len(v)} | {s[0]:.4f} | {s[1]:.4f} |"
                   f" {s[2]:.4f} | {s[0] * n ** .5:.2f} | {s[1] * n ** .5:.2f} |")
    return out + [""]


def coalitions(runs):
    """Theorem H5.8: what the members of a coalition save by exaggerating or hiding."""
    rows = []
    for (*spec, case), (m, x) in sorted(runs.items()):
        if case.startswith("learn:c"):
            size, factor = case[7:].split("*")
            base = runs.get((*spec, "learn:whole"))
            if base:
                k = int(round(float(size) / 100 * spec[0]))
                rows.append((spec[6], spec[0], int(size), float(factor), spec[2],
                             float(base[1][:k].mean() - x[:k].mean())))
    if not rows:
        return []
    out = ["## Coalitions when prices react to usage", "",
           "Extra saving per member and day, compared with members that take prices as given.", "",
           "| Grid | Prosumers | Coalition | Plans as if price differences were | Extra saving |"
           " Markets |", "|" + "---|" * 6]
    for key in sorted({r[:4] for r in rows}):
        v = [r[5] for r in rows if r[:4] == key]
        out.append(f"| {key[0]} | {key[1]:,} | {key[2]}% | x{key[3]} | {np.mean(v):+.4f} | {len(v)} |")
    return out + [""]
