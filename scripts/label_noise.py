#!/usr/bin/env python3
"""How much does one policy's held-out score move when only the session ids are renamed?

  label_noise.py [--labelings 3] [--jobs 6] [--out results/label-noise.md]      (run from scripts/)

A policy that breaks ties by session id (for example by sorting (key, session)) gives a different replay when the
ids are relabelled, and on an overloaded window a different tie can move goodput by several points. This is
noise that the spread over repeated agent runs does not include. For every selected policy of two cells
(eviction only scored on goodput; both scored on latency with the p99 limit) the held-out window is replayed
under K relabelings of the session ids plus the original ids, at the main load of scripts/summary_table.py.
"""
import argparse
import json
import statistics as st
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms_table as at
import summary_table as su

ROOT = at.ROOT
sys.path.insert(0, str(ROOT / "agent"))
from make_run import relabel  # noqa: E402
from submit import policy_flags  # noqa: E402

CELLS = [("kv", "goodput", "Eviction only, goodput-scored"), ("both", "latency_guard", "Both, latency with p99 limit")]
OUT = ROOT / "runs/label-noise"


def replay(job):
    out, trace, blocks, x, flags = job
    s = out / "summary.json"
    if not s.exists():
        subprocess.run([str(at.PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--blocks", str(blocks), "--speedup", str(x),
                        "--timing-model", str(at.TIMING), "--out", str(out), "--sched-build", *flags], capture_output=True)
    if not s.exists():
        return None
    d = json.loads(s.read_text())
    return d["goodput_pct"], d["latency_mean_ms"], d["ttft_p99_ms"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labelings", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--out", type=Path, default=ROOT / "results/label-noise.md")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, meta = [], []
    for fam, x in su.MAIN:
        trace, blocks, _, _ = at.EVAL[fam]
        variants = [("orig", ROOT / "traces" / trace)]
        for k in range(args.labelings):
            dst = OUT / f"{fam}.label{k}.jsonl"
            if not dst.exists():
                relabel(ROOT / "traces" / trace, dst, f"noise{k}-{fam}")
            variants.append((f"label{k}", dst))
        for label, path in variants:
            jobs.append((OUT / f"{fam}-x{x}-lru-{label}", path, blocks, x, ["--policy", "lru"]))
            meta.append((fam, x, "lru", 0, label))
        for arm, obj, _ in CELLS:
            for rep in (1, 2, 3):
                run = ROOT / "runs/arms" / f"{fam}-{arm}-{obj}-r{rep}"
                if not (run / "result.json").exists():
                    continue
                res = json.loads((run / "result.json").read_text())
                policy = run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"
                for label, path in variants:
                    jobs.append((OUT / f"{run.name}-x{x}-{label}", path, blocks, x, policy_flags(arm, policy)))
                    meta.append((fam, x, (arm, obj), rep, label))
    with ThreadPoolExecutor(args.jobs) as pool:
        results = list(pool.map(replay, jobs))
    table = {}
    for (fam, x, cell, rep, label), r in zip(meta, results):
        if r is not None:
            table.setdefault((fam, x, cell), {}).setdefault(rep, {})[label] = r
    lines = ["# Session-label noise: the same policy, the same held-out window, session ids renamed", "",
             f"Simulator. Each selected policy is replayed with the original session ids and under {args.labelings} relabelings.",
             "\"Range within a policy\": largest minus smallest goodput over those replays, averaged over the cell's 3 policies",
             "(largest single range in brackets). \"SD across repeats\": sample SD of goodput over the 3 policies with the",
             "original ids, the spread the result tables report. LRU does not look at session ids; its range should be 0.", "",
             "| Trace, load | Cell | Policies | Range within a policy, goodput pp | SD across repeats, pp | Range within a policy, mean latency % | Policies whose range exceeds 1 pp |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for fam, x in su.MAIN:
        lru = table.get((fam, x, "lru"), {}).get(0, {})
        if lru:
            g = [v[0] for v in lru.values()]
            lines.append(f"| {su.SHORT[fam]}, {x}x | LRU | 1 | {max(g) - min(g):.2f} | | {100 * (max(v[1] for v in lru.values()) / min(v[1] for v in lru.values()) - 1):.1f} | |")
        for arm, obj, name in CELLS:
            reps = table.get((fam, x, (arm, obj)), {})
            if not reps:
                continue
            ranges = [max(v[0] for v in r.values()) - min(v[0] for v in r.values()) for r in reps.values()]
            lat = [100 * (max(v[1] for v in r.values()) / min(v[1] for v in r.values()) - 1) for r in reps.values()]
            orig = [r["orig"][0] for r in reps.values() if "orig" in r]
            sd = f"{st.stdev(orig):.1f}" if len(orig) > 1 else "—"
            lines.append(f"| {su.SHORT[fam]}, {x}x | {name} | {len(reps)} | {st.mean(ranges):.2f} (max {max(ranges):.2f}) | {sd} | "
                         f"{st.mean(lat):.1f} (max {max(lat):.1f}) | {sum(v > 1 for v in ranges)} of {len(ranges)} |")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
