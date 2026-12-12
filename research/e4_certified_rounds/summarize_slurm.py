"""
Summarize the E4 SLURM array (slurm/cpr.sbatch) across seeds.

Reads results/cpr_slurm_*.json and writes results/cpr_slurm_summary.md:
  * the theory checks of Theorem CPR.1 and Corollary CPR.3 over every run (any failure is listed);
  * per status quo, margin and rule: rounds over the limit, holds, the share of the welfare gap
    closed, rounds to 99%, and the prosumers' and the ISO's gains (median and worst over seeds).

Run:  python -m research.e4_certified_rounds.summarize_slurm
"""

import json
import pathlib
from collections import defaultdict

import numpy as np

OUT = pathlib.Path(__file__).resolve().parent / "results"

# (key, test, statement): every run must pass every test.
CHECKS = [
    ("max_ir_increase", lambda v: v <= 1e-7, "(a) no prosumer cost rises"),
    ("max_identity_error", lambda v: v <= 1e-6, "(b) exact profit identity"),
    ("bound_holds", bool, "(r) realized EUE <= certified bound"),
    ("aggregate_inside", bool, "(r) realized aggregate inside the certified range"),
    ("box_containment", lambda v: v is None or v >= 1.0 - 1e-12, "(r) true responses in the sets"),
    ("loss_bound_holds", bool, "Cor. CPR.3: ISO loss <= certified loss"),
    ("convergence_holds", bool, "(c) convergence inequality"),
    ("rate_bound_holds", bool, "(c) rate bound"),
]


def main():
    files = sorted(OUT.glob("cpr_slurm_*.json"))
    if not files:
        raise SystemExit(f"no results/cpr_slurm_*.json in {OUT}")
    groups, failures, n_runs = defaultdict(list), [], 0
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        args = data["args"]
        for s in data["summaries"]:
            n_runs += 1
            status, rule = s["name"].split(", ", 1)
            for key, test, statement in CHECKS:
                if not test(s[key]):
                    failures.append(f"{path.name}, {s['name']}: {statement} ({key} = {s[key]})")
            if rule.startswith("cpr") and s["rounds_over_limit"] > 0:
                failures.append(f"{path.name}, {s['name']}: CPR exceeded its limit")
            closed = 1.0 - s["final_gap"] / s["gap0"] if s["gap0"] > 0 else 1.0
            groups[(status, args["margin"], rule)].append(dict(
                seed=args["seed"], over=s["rounds_over_limit"], holds=s["holds"], closed=closed,
                r99=s["rounds_99"], prosumers=s["prosumer_gain"], iso=s["total_profit_change"]))

    lines = ["# E4: certified Pareto rounds across seeds (SLURM array)", "",
             f"{len(files)} result files, {n_runs} runs.", "",
             "## Theory checks", ""]
    lines += [f"- {statement}: " + ("holds in every run" if not any(
        statement in f for f in failures) else "FAILS (see below)") for _, _, statement in CHECKS]
    lines += ["- CPR never exceeds its limit: " + (
        "holds in every run" if not any("exceeded" in f for f in failures) else "FAILS")]
    if failures:
        lines += ["", "Failures:", ""] + [f"- {f}" for f in failures]
    lines += ["", "## Outcomes (median over seeds; worst in brackets)", "",
              "Gap closed = 1 - final gap / gap at round 0. Rounds to 99%: '–' if never reached.",
              "",
              "| status quo | margin (kWh) | rule | seeds | rounds over limit (total) | holds (total) | "
              "gap closed | rounds to 99% | prosumers' gain | ISO's gain |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for (status, margin, rule), rows in sorted(groups.items(), key=lambda kv: (kv[0][0], kv[0][1],
                                                                              kv[0][2])):
        r99 = [r["r99"] for r in rows if r["r99"] is not None]
        lines.append("| " + " | ".join([
            status, f"{margin:g}", rule, str(len(rows)),
            str(sum(r["over"] for r in rows)), str(sum(r["holds"] for r in rows)),
            f"{np.median([r['closed'] for r in rows]):.3f} ({min(r['closed'] for r in rows):.3f})",
            (f"{np.median(r99):.0f} ({max(r99)})" if len(r99) == len(rows) else
             f"– ({len(r99)} of {len(rows)} reached)"),
            f"{np.median([r['prosumers'] for r in rows]):.1f} "
            f"({min(r['prosumers'] for r in rows):.1f})",
            f"{np.median([r['iso'] for r in rows]):.1f} ({min(r['iso'] for r in rows):.1f})",
        ]) + " |")
    text = "\n".join(lines) + "\n"
    (OUT / "cpr_slurm_summary.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
