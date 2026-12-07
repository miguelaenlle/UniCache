#!/usr/bin/env python3
"""Whole-engine agents against policy-interface agents on T#3 (held-out, simulator).

  engine_table.py [--runs runs/engine/t3-engine-r1 ...] [--out results/whole-engine-table.md]     (run from anywhere)

Reads result.json of the whole-engine runs (agent/engine/finalize_engine.py) and of the policy runs of the same cell
(eviction and scheduling, mean latency with the p99 limit): runs/arms/t3-both-latency_guard-r* (single agent) and
runs/glia/t3-both-latency_guard-glia-r* (team). Nothing is replayed.
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as c  # noqa: E402

ROOT = c.ROOT


def ms(xs, fmt, unit):
    if not xs:
        return "—"
    return f"{st.mean(xs):{fmt}} ± {st.stdev(xs):{fmt.lstrip('+')}}{unit}" if len(xs) > 1 else f"{xs[0]:{fmt}}{unit}"


def policy_rows(pattern):
    """(gain pp, latency %, p99 ratio, submissions, policy lines) per finished policy run."""
    rows = []
    for run in sorted(ROOT.glob(pattern)):
        if not (run / "result.json").exists():
            continue
        r = json.loads((run / "result.json").read_text())
        h = r["heldout"]
        policy = run / "submissions" / f"{r['selected_submission']:03d}" / "policy.py"
        rows.append((h["gain_pp"], 100 * (h["agent_latency_mean_ms"] / h["lru_latency_mean_ms"] - 1), h["agent_ttft_p99_ms"] / h["lru_ttft_p99_ms"],
                     r["submissions"], len(policy.read_text().splitlines())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, default=sorted((ROOT / "runs/engine").glob("t3-engine-r[0-9]")))
    ap.add_argument("--out", type=Path, default=ROOT / "results/whole-engine-table.md")
    args = ap.parse_args()
    files = [p for p in (c.BASE_SRC / c.EDITABLE).rglob("*.rs") if p.relative_to(c.BASE_SRC).as_posix() not in c.PROTECTED]
    surface = sum(len(p.read_text().splitlines()) for p in files)
    head = ["| Agent | n | Held-out goodput gain over LRU | Mean latency change | p99 first-token time against LRU's | Submissions used | Builds failed | Rejected by a check | Files in the edit | Lines added | Lines removed |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    lines, eng = [], []
    for run in args.runs:
        if not (run / "result.json").exists():
            lines.append(f"| Whole engine, {run.name} | | not finished | | | | | | | | |")
            continue
        r = json.loads((run / "result.json").read_text())
        h, d, s = r["heldout"], r["diff"], r["by_status"]
        if h["status"] != "ok":
            lines.append(f"| Whole engine, {run.name} | 1 | not valid on held-out: {h['status']} | | | {r['submissions']} | {s['build_failed']} | {s['rejected']} | {d['files_touched']} | {d['lines_added']} | {d['lines_removed']} |")
            continue
        eng.append((h["gain_pp"], h["latency_change_pct"], h["p99_ratio"], r["submissions"], s["build_failed"], s["rejected"] + s["failed"],
                    d["files_touched"] or 0, d["lines_added"] or 0, d["lines_removed"] or 0))
        lines.append(f"| Whole engine, {run.name} (submission {r['selected_submission']}) | 1 | {h['gain_pp']:+.1f} pp | {h['latency_change_pct']:+.0f}% | {h['p99_ratio']:.2f}x | "
                     f"{r['submissions']} | {s['build_failed']} | {s['rejected'] + s['failed']} | {d['files_touched'] or 0} | {d['lines_added'] or 0} | {d['lines_removed'] or 0} |")
    col = lambda rows, i: [row[i] for row in rows]
    if eng:
        lines.append(f"| **Whole engine, mean ± SD** | {len(eng)} | {ms(col(eng, 0), '+.1f', ' pp')} | {ms(col(eng, 1), '+.0f', '%')} | {ms(col(eng, 2), '.2f', 'x')} | "
                     f"{ms(col(eng, 3), '.1f', '')} | {ms(col(eng, 4), '.1f', '')} | {ms(col(eng, 5), '.1f', '')} | {ms(col(eng, 6), '.1f', '')} | {ms(col(eng, 7), '.0f', '')} | {ms(col(eng, 8), '.0f', '')} |")
    for label, pattern in (("Policy interface, team (researcher, supervisor, ablator)", "runs/glia/t3-both-latency_guard-glia-r[0-9]"),
                           ("Policy interface, single agent", "runs/arms/t3-both-latency_guard-r[0-9]")):
        rows = policy_rows(pattern)
        if rows:
            lines.append(f"| {label} | {len(rows)} | {ms(col(rows, 0), '+.1f', ' pp')} | {ms(col(rows, 1), '+.0f', '%')} | {ms(col(rows, 2), '.2f', 'x')} | "
                         f"{ms(col(rows, 3), '.1f', '')} | 0 | | 1 (policy.py: {', '.join(str(x) for x in col(rows, 4))} lines) | | |")
    note = [f"Edit surface: the whole-engine agent may change {len(files)} Rust files with {surface:,} lines (`src/engine/` minus the two timing files); "
            "the policy agents write one Python file against a five-method interface.", ""]
    args.out.write_text("\n".join(note + head + lines) + "\n")
    print("\n".join(note + head + lines))


if __name__ == "__main__":
    main()
