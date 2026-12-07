#!/usr/bin/env python3
"""Session-level times for every policy, from the cached held-out replays of arms_table.py and baselines_table.py.

  session_table.py [--out results/sessions.md]      (run from scripts/, after the other two)

Per session: completion time = first arrival to the last token of its last turn (think time included);
server time = sum of its requests' latencies (think time excluded). In every trace here the simulator sends a
session's next turn a fixed think time after the previous answer ends (UniCache traces: the recorded think
time; FreeInference, Chutes, Bailian: the recorded gap between arrivals), so completion time = server time +
a constant per session. Mean server time per session is mean request latency times requests per session: the
mean carries no new information, the spread across sessions does.
"""
import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

import arms_table as at

ROOT = at.ROOT
MAIN = [("t2", 1.0), ("t1", 0.6), ("t3", 1.365), ("t7", 0.6), ("fi", 3.0), ("ch", 11.0), ("bc", 0.13), ("bt", 0.16), ("mt", 0.22)]
CLOSED = {"t1", "t2", "t3", "t7", "fi", "ch", "bc", "bt", "mt"}
BASE = [("output_first", "Output first"), ("unicache", "UniCache port"), ("sjf", "Shortest prompt first"),
        ("las", "Least attained service (Autellix-style)"), ("session-first", "Returning sessions first"),
        ("continuum-1.0", "Continuum-style, cost weight 1")]
AGENTS = [("kv", "goodput", "Agent, eviction only, goodput-scored"), ("both", "goodput", "Agent, both, goodput-scored"),
          ("both", "latency", "Agent, both, latency-scored"), ("both", "latency_guard", "Agent, both, latency with p99 limit"),
          ("both", "latency_guard2", "Agent, both, latency with p99 limit at two loads"),
          ("both", "session", "Agent, both, scored on multi-turn session time")]


def load(path):
    p = Path(path) / "measure.json"
    m = json.loads(p.read_text()) if p.exists() else None
    return m if m and "sess" in m else None


def ms(xs, unit="%", plus=True, d=0):
    if not xs:
        return "—"
    f = f"+.{d}f" if plus else f".{d}f"
    return f"{st.mean(xs):{f}} ± {st.stdev(xs):.{d}f}{unit}" if len(xs) > 1 else f"{xs[0]:{f}}{unit}"


def slower(m, lru):
    """Share of sessions whose server time is at least twice LRU's and at least 2 s longer."""
    a, b = m["sess"]["server"], lru["sess"]["server"]
    if len(a) != len(b):
        return float("nan")
    return 100 * sum(x >= 2 * y and x - y >= 2000 for x, y in zip(a, b)) / len(a)


def faster(m, lru):
    a, b = m["sess"]["server"], lru["sess"]["server"]
    if len(a) != len(b):
        return float("nan")
    return 100 * sum(2 * x <= y and y - x >= 2000 for x, y in zip(a, b)) / len(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "results/sessions.md")
    args = ap.parse_args()
    be, ae = ROOT / "runs/baselines-eval", ROOT / "runs/arms-eval"
    agents = defaultdict(list)
    for run in sorted((ROOT / "runs/arms").iterdir()):
        m = re.fullmatch(r"([a-z0-9]+)-(kv|sched|both)-(goodput|latency_guard2|latency_guard|latency|session)-r(\d+)", run.name)
        if not m or m.group(1) not in at.EVAL:
            continue
        fam, arm, obj, _ = m.groups()
        for x in at.EVAL[fam][2]:
            r = load(ae / f"{run.name}-x{x}")
            if r:
                agents[(fam, x, arm, obj)].append(r)
    lines = ["# Session-level times (simulator, held-out windows)", "",
             "Server time of a session: the sum of its requests' latencies (arrival to last token). Completion time: first",
             "arrival to the last token of the last turn, think time included (a turn is sent a fixed think time after the",
             "previous answer ends, in every trace). Changes are against LRU with first come, first served. \"2x slower\": share of sessions",
             "whose server time is at least twice LRU's and at least 2 s longer; \"2x faster\" is the reverse. Agents: mean ± SD",
             "over identical repeats.", ""]
    for fam, x in MAIN:
        if fam not in at.EVAL:
            continue
        x = x if x is not None else at.EVAL[fam][2][-1]
        lru = load(be / f"{fam}-x{x}-lru")
        if lru is None:
            continue
        s = lru["sess"]
        head = (f"LRU with first come, first served: {s['n']:,} sessions ({s['multi']:,} with more than one request), goodput {lru['goodput']:.1f}%, "
                f"server time per session mean {s['server_mean'] / 1000:.1f} s, p95 {s['server_p95'] / 1000:.1f} s, p99 {s['server_p99'] / 1000:.1f} s")
        if fam in CLOSED:
            head += f"; completion time mean {s['completion_mean'] / 1000:.1f} s, p95 {s['completion_p95'] / 1000:.1f} s"
        cols = ["Policy", "n", "Goodput gain", "Server time, mean", "Server time, p95", "Server time, p99", "Multi-turn sessions, mean", "2x slower", "2x faster"]
        if fam in CLOSED:
            cols += ["Completion time, mean", "Completion time, p95"]
        lines += [f"## {at.EVAL[fam][3]}, {x}x", "", head + ".", "", "| " + " | ".join(cols) + " |", "|---|---:" + "|---:" * (len(cols) - 2) + "|"]

        def row(label, ms_):
            if not ms_:
                return
            ch = lambda key: ms([100 * (m["sess"][key] / lru["sess"][key] - 1) for m in ms_ if key in m["sess"]])
            cells = [label, str(len(ms_)), ms([m["goodput"] - lru["goodput"] for m in ms_], " pp", True, 1), ch("server_mean"), ch("server_p95"),
                     ch("server_p99"), ch("multi_server_mean"), ms([slower(m, lru) for m in ms_], "%", False, 1), ms([faster(m, lru) for m in ms_], "%", False, 1)]
            if fam in CLOSED:
                cells += [ch("completion_mean"), ch("completion_p95")]
            lines.append("| " + " | ".join(cells) + " |")
        for key, label in BASE:
            m = load(be / f"{fam}-x{x}-{key}")
            row(label, [m] if m else [])
        for arm, obj, label in AGENTS:
            row(label, agents.get((fam, x, arm, obj), []))
        lines.append("")
    text = "\n".join(lines) + "\n"
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
