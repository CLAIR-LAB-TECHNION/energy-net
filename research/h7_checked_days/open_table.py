"""Table of README 5b: python -m research.h7_checked_days.open_table

Reads the cluster runs, the reference with planners and results/runs_open*.jsonl. All rows of a
table are averages over the same markets. A rule that has not run in all markets of the others
gets a second table with the markets that every rule has finished."""

import numpy as np

from research.h7_checked_days.run import OPEN, OUT, load

METER = "separate battery meter"
OLD = ["never updated", "announced, constant trust", "secret, constant trust",
       "secret, constant trust 0.37", "daily totals only"]


def main():
    res = load(OUT / "cluster_2026-12-26") | load(OUT, "runs_reference*.jsonl") | load(OUT, "runs_open*.jsonl")
    lines = ["# H7, README 5b: results", "", "Written by `open_table.py`. All prosumers plan the program,"
             " both drifts 25%. Money in cu and energy in kWh, per prosumer and day. **Pass:** gain at"
             " least 90% of the separate meter with planners, profit after protection at least 0,"
             " unserved energy not higher. The discount is the smallest one with which at most 5% of"
             " prosumers pay more. \\* has one day per block at the old tariff.", ""]
    for t, title in (("year", "One year"), ("new", "New prosumers, 120 days")):
        for share in (0.3, 0.6):
            key = lambda s, n: (t, 0.25, share, s, n, "whole")
            done = {n: [s for s in range(10) if key(s, n) in res] for n in OPEN}
            most = max(map(len, done.values()))
            groups = [[n for n in OPEN if len(done[n]) == most], [n for n in OPEN if done[n]]]
            for new in groups if groups[0] != groups[1] else groups[:1]:
                names = [METER, *OLD, *new]
                seeds = [s for s in range(10) if new and all(key(s, n) in res for n in names)]
                if not seeds:
                    continue
                lines += [f"## {title}, flexible share {share}: {len(seeds)} markets", "",
                          "| Rule | Discount | Profit after protection | Lowest / highest market | Gain |"
                          " Battery use | Baseline error | Pass |", "|---|---|---|---|---|---|---|---|"]
                ref = np.mean([res[key(s, METER)]["gain"] for s in seeds])
                for n in names:
                    rs = [res[key(s, n)] for s in seeds]
                    m = max(0.0, np.quantile(np.concatenate([r["extra"] for r in rs]), 0.95))
                    left, gain = np.array([r["profit"] for r in rs]) - m, np.mean([r["gain"] for r in rs]) / ref
                    ok = left.mean() >= 0 and gain >= 0.9 and np.mean([r["eue"] for r in rs]) <= 1e-6
                    off = " \\*" if n in OLD[1:] or n.endswith("one day off") else ""
                    lines.append(f"| {n}{off} | {m:.2f} | {left.mean():.2f} | {left.min():.2f} / {left.max():.2f} |"
                                 f" {gain:.1%} | {np.mean([r['used'] for r in rs]):.1f} |"
                                 f" {np.mean([r['error'] for r in rs]):.1f} | {'**yes**' if ok else 'no'} |")
                lines.append("")
    (OUT / "summary_open.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
