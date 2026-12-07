#!/usr/bin/env python3
"""Two checks on the team (researcher, supervisor, ablator): what the score does, and what the fitted simulator does.

  team_variants_table.py [--out results/team-variants.md] [--jobs 3]      (run from scripts/)

2A  T#3, the team scored on raw goodput (runs/glia/t3-both-goodput-glia-r<k>) next to the team and the single agent
    scored on mean latency with the p99 limit, and the single agent scored on raw goodput. Same budget everywhere.
2B  T#2, the team tuned in the simulator WITHOUT our timing fit (runs/glia/t2-both-latency_guard-glia-untuned-r<k>),
    its final policies replayed in the fitted simulator, next to the team tuned in the fitted simulator.
All replays here use the fitted simulator on the held-out window at the load of scripts/summary_table.py.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms_table as at
import glia_table as gt
import summary_table as su

ROOT = at.ROOT


def group(pattern, folder, tag, fam, x):
    """-> [(run, policy path, replay job)] for the finished runs matching `pattern`."""
    trace, blocks, _, _ = at.EVAL[fam]
    out = []
    for run in sorted((ROOT / folder).glob(pattern)):
        if not (run / "result.json").exists():
            continue
        res = json.loads((run / "result.json").read_text())
        pol = run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
        ev = ROOT / ("runs/glia-eval" if folder == "runs/glia" else "runs/arms-eval") / f"{run.name}{tag}-x{x}"
        out.append((run, pol, (ev, trace, blocks, x, at.policy_flags("both", pol))))
    return out


def row(label, items, measures, lru, extra=""):
    ms_ = [m for m in measures if m]
    if not ms_:
        return f"| {label} | 0 | — | — | — | — | — |{extra}"
    return (f"| {label} | {len(ms_)} | {gt.ms([m['goodput'] - lru['goodput'] for m in ms_])} | {gt.ms([100 * (m['e2e'] / lru['e2e'] - 1) for m in ms_], '%', True, 0)} | "
            f"{gt.ms([m['p99'] / lru['p99'] for m in ms_], 'x', False, 2)} | {gt.ms([m['max'] / 1000 for m in ms_], ' s', False, 0)} | "
            f"{gt.ms([gt.code_lines(pol) for _, pol, _ in items], '', False, 0)} |{extra}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/team-variants.md")
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    loads = dict(su.MAIN)
    groups = {
        "a_single_good": group("t3-both-goodput-r[0-9]", "runs/arms", "", "t3", loads["t3"]),
        "a_team_good": group("t3-both-goodput-glia-r[0-9]", "runs/glia", "-final", "t3", loads["t3"]),
        "a_single": group("t3-both-latency_guard-r[0-9]", "runs/arms", "", "t3", loads["t3"]),
        "a_team": group("t3-both-latency_guard-glia-r[0-9]", "runs/glia", "-final", "t3", loads["t3"]),
        "b_team": group("t2-both-latency_guard-glia-r[0-9]", "runs/glia", "-final", "t2", loads["t2"]),
        "b_untuned": group("t2-both-latency_guard-glia-untuned-r[0-9]", "runs/glia", "-final", "t2", loads["t2"]),
    }
    jobs = [job for items in groups.values() for _, _, job in items]
    with ThreadPoolExecutor(args.jobs) as pool:
        done = dict(zip([str(j[0]) for j in jobs], pool.map(at.replay, jobs)))
    m = {k: [done[str(job[0])] for _, _, job in items] for k, items in groups.items()}
    lru3 = su.load(ROOT / "runs/baselines-eval" / f"t3-x{loads['t3']}-lru")
    lru2 = su.load(ROOT / "runs/baselines-eval" / f"t2-x{loads['t2']}-lru")
    head = ["| Arm | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Worst first-token time | Policy, lines of code |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    lines = ["# The team under a raw goodput score, and the team tuned in the untuned simulator (simulator, held-out)", "",
             "Team: researcher, supervisor, ablator; 30 submissions and 60 minutes shared. Single agent: the same budget.",
             "Gains are against LRU with first come first served on the same replay; mean ± sample SD over n identical runs.", "",
             f"## 2A. T#3, {loads['t3']}x: does the team structure alone keep the tail in check?", "",
             f"LRU: goodput {lru3['goodput']:.1f}%, mean latency {lru3['e2e'] / 1000:.1f} s, p99 first-token time {lru3['p99'] / 1000:.1f} s, worst {lru3['max'] / 1000:.1f} s.",
             "Raw goodput: the score is the share of requests inside the targets, with no condition on the tail. The ablator",
             "keeps a removal if goodput stays within 0.5 pp of the best submission's.", "", *head,
             row("Single agent, raw goodput", groups["a_single_good"], m["a_single_good"], lru3),
             row("Team, raw goodput", groups["a_team_good"], m["a_team_good"], lru3),
             row("Single agent, mean latency with the p99 limit", groups["a_single"], m["a_single"], lru3),
             row("Team, mean latency with the p99 limit", groups["a_team"], m["a_team"], lru3), ""]
    # 2B: what each run saw in the simulator it was tuned in
    def tuned_in(items):
        g, lat, base = [], [], []
        for run, _, _ in items:
            res = json.loads((run / "result.json").read_text())
            sel = json.loads((run / "submissions" / f"{res['selected_submission']:03d}" / "report.json").read_text())
            lru = json.loads((run / "submissions/000/report.json").read_text())
            g.append(sel["goodput_pct"] - lru["goodput_pct"])
            lat.append(100 * (sel["latency_mean_ms"] / lru["latency_mean_ms"] - 1))
            base.append(lru["goodput_pct"])
        return f" {base[0]:.1f}% | {gt.ms(g)} | {gt.ms(lat, '%', True, 0)} |" if g else " — | — | — |"
    lines += [f"## 2B. T#2, {loads['t2']}x: tuning in the simulator without our timing fit", "",
              f"Fitted simulator, held-out LRU: goodput {lru2['goodput']:.1f}%, mean latency {lru2['e2e'] / 1000:.1f} s, p99 first-token time {lru2['p99'] / 1000:.1f} s.",
              "The untuned simulator is the same engine with its stock timing tables; it is too fast, so the same load is",
              "lighter there. The last three columns are what the run itself saw on its tune window, in its own simulator.", "",
              head[0] + " LRU goodput on its tune window | Its tune goodput gain | Its tune latency change |", head[1] + "---:|---:|---:|",
              row("Team tuned in the fitted simulator", groups["b_team"], m["b_team"], lru2, tuned_in(groups["b_team"])),
              row("Team tuned in the untuned simulator, replayed in the fitted one", groups["b_untuned"], m["b_untuned"], lru2, tuned_in(groups["b_untuned"])), ""]
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
