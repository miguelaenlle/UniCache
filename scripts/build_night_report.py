#!/usr/bin/env python3
"""The results document of the night of 5 to 6 December: a written summary followed by every table, verbatim.

  build_night_report.py [--out results/night-2026-12-06.md]      (run from scripts/)

The summary is results/night-2026-12-06.head.md (written by hand, numbers copied from the tables below it). Each part
is a result file as its script wrote it, headings moved two levels down; a part whose file does not exist is listed as
missing. Nothing is recomputed here: rebuild a table with its own script, then rebuild this file.
"""
import argparse
import datetime
from pathlib import Path

from build_presentation_data import shift

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
PARTS = [
    ("Which lever matters: eviction only, scheduling only, both (same score)", "levers.md", "scripts/lever_table.py (after scripts/arms_table.py)"),
    ("What the joint agents used: knock-outs of each selected policy", "knockout.md", "scripts/knockout.py"),
    ("The team as the default: single agent against the team on nine traces", "multi-agent.md", "scripts/glia_table.py"),
    ("The team under a raw goodput score (2A) and tuned in the untuned simulator (2B)", "team-variants.md", "scripts/team_variants_table.py"),
    ("A clairvoyant joint reference", "joint-oracle.md", "scripts/joint_oracle.py"),
    ("Team policies on the GPU: scheduling and joint policies against the simulator", "sched-transfer.md", "scripts/sched_transfer.py --jobs ..."),
    ("An agent that edits the whole engine (T#3)", "whole-engine.md", "agent/engine/ (subagent)"),
    ("Online serving, weekly: drift check, deploy gate, memory", "online-drift.md", "scripts/online_drift.py, scripts/online_drift_table.py"),
    ("Online serving, hourly: detector settings, lookback, team re-tune, experience", "online-hourly.md", "scripts/online2/ (subagent)"),
    ("Every agent cell in full (arm x score), per trace", "arms.md", "scripts/arms_table.py"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RES / "night-2026-12-06.md")
    args = ap.parse_args()
    head = RES / "night-2026-12-06.head.md"
    out = [head.read_text().rstrip() if head.exists() else "# Night of 5 to 6 December: results\n\n(summary not written yet)", "",
           f"Built {datetime.datetime.now():%Y-%m-%d %H:%M} by `scripts/build_night_report.py`. The summary above is written by hand; the parts below are the",
           "result files as their scripts wrote them.", "", "| Part | Content | File | Built by |", "|---:|---|---|---|"]
    for i, (title, name, script) in enumerate(PARTS, 1):
        out.append(f"| {i} | {title} | `results/{name}`{'' if (RES / name).exists() else ' (MISSING)'} | `{script}` |")
    for i, (title, name, _) in enumerate(PARTS, 1):
        out.append(f"\n---\n\n## Part {i}. {title}\n")
        p = RES / name
        out.append(shift(p.read_text()) if p.exists() else "Not produced: see the summary for why.")
    args.out.write_text("\n".join(out) + "\n")
    print(f"{args.out.relative_to(ROOT)}: {len(args.out.read_text()):,} bytes")


if __name__ == "__main__":
    main()
