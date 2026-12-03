#!/usr/bin/env python3
"""Build results/stage1.md (tables 1a and 1b of the plan) from the screen CSVs."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FULL = 26434
POLICIES = ["none", "lru", "fifo", "lfu", "lecar", "output_first", "task_aware", "opt"]
ONLINE = ["lru", "fifo", "lfu", "lecar", "output_first", "task_aware"]


def load(tag):
    cells = {}
    for r in csv.DictReader(open(ROOT / f"results/{tag}.csv")):
        key = (r["trace"].replace(".train.jsonl", ""), float(r["speedup"]), int(r["blocks"]))
        cells.setdefault(key, {})[r["policy"]] = r
    return cells


cells = {**load("stage1-x1"), **load("stage1-x0.5")}
out = ["# Stage 1 results: untuned simulator, train halves", "",
       "Run 2026-12-03 on the laptop. Simulator: AISim v0.14.0 fork with the eviction hook. Timing is",
       "AISim's untuned H200 tables for Qwen3-32B-FP8, so latency is not to be read here; only hit ratio,",
       f"recomputed share and run time are. Cache 1x = {FULL:,} blocks of 16 tokens (provisional GH200 size).",
       "Load: arrivals as recorded in the UniCache splits (1x), plus T#1 at half rate.", ""]

out += ["## 1a. Run time", "",
        "Verdict: a replay takes 4 to 10 s including about 3 s of process start, against minutes before.", "",
        "| Trace | Requests | Prompt tokens (M) | Replay wall time, LRU via hook (s) | Native LRU (s) | Peak memory (GB) |",
        "|---|---:|---:|---:|---:|---:|"]
for (trace, speed, blocks), c in cells.items():
    if blocks != FULL or speed != 1.0:
        continue
    lru = c["lru"]
    out.append(f"| {trace} | {int(lru['requests']):,} | {int(lru['prompt_tokens']) / 1e6:.2f} | {float(lru['wall_s']):.1f} | "
               f"{float(lru['native_wall_s']):.1f} | {float(lru['peak_rss_gb']):.2f} |")

n_parity = sum(c["lru"]["lru_matches_native"] == "True" for c in cells.values())
out += ["", f"Hook check: LRU through the hook gave the same per-request records as the engine's own LRU in {n_parity} of {len(cells)} cells.", ""]

rows, candidates = [], 0
for (trace, speed, blocks), c in cells.items():
    h = {p: float(c[p]["hit_ratio_pct"]) for p in POLICIES}
    spread = max(h[p] for p in ONLINE) - min(h[p] for p in ONLINE)
    headroom = h["opt"] - h["lru"]
    ok = spread >= 5 or headroom >= 5
    candidates += ok
    best = max(ONLINE, key=lambda p: h[p])
    rows.append(f"| {trace} | {speed:g}x | {round(blocks / FULL, 2):g}x | " + " | ".join(f"{h[p]:.1f}" for p in POLICIES[1:]) +
                f" | {float(c['lru']['recomputed_after_eviction_pct']):.1f} | {spread:.1f} | {headroom:+.1f} | {best} | {'yes' if ok else 'no'} |")
out += ["## 1b. Hit-ratio spread", "",
        f"Verdict: {candidates} of {len(cells)} (trace, load, cache) cells are candidates (spread or OPT - LRU of at least 5 pp).", "",
        "Token-weighted hit ratio in percent. Spread = best minus worst of the six online policies.",
        "`none` (prefix caching off) is 0.0 in every cell and is left out.", "",
        "| Trace | Load | Cache | lru | fifo | lfu | lecar | output_first | task_aware | OPT | Recomputed after eviction, LRU (%) | Spread (pp) | OPT - LRU (pp) | Best online | Candidate? |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"] + rows
out += ["", "Notes:", "",
        "- `task_aware` is our own rewrite of UniCache's workload-aware idea for this hook (it reads the task label); it is not UniCache's code.",
        "- `output_first` was added because generated tokens are never reused in these replays.",
        "- OPT reads the future from the LRU run of the same cell. It bounds hits, not latency.",
        "- T#1 at 1x is saturated on the untuned timing (LRU mean TTFT 14.6 s; 0.09 s at half rate), and its hit ratio moves with load (67.1% to 82.5%). Load is to be chosen on the tuned simulator.",
        "- Held-out halves are converted but not run yet.", ""]
(ROOT / "results/stage1.md").write_text("\n".join(out))
print("\n".join(out[7:14])); print(len(rows), "rows; candidates", candidates)
