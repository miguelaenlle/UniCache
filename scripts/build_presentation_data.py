#!/usr/bin/env python3
"""One file with every current result table, for whoever writes the slides.

  build_presentation_data.py [--out results/presentation-data.md]      (run from scripts/)

Copies the current result files verbatim (headings moved two levels down), in the order of the talk's claims, under
a header that states the setup, the definitions, which numbers are current and what is weak. Nothing is recomputed
except the trace table of the header, which is read from the cached LRU replays. Rebuild after any table changes.
"""
import argparse
import datetime
from pathlib import Path

import arms_table as at
import summary_table as su

ROOT = at.ROOT
RES = ROOT / "results"
LOG = RES / "overnight-2026-12-04.md"

HEADER = """# Presentation data: every current result in one file

Built {now} by `scripts/build_presentation_data.py` from the files named in each part. Do not edit by hand; edit
the source file or its script and rebuild. Project: coding agents that write prefix-cache (KV cache) eviction and
request-scheduling policies for an LLM server (CS 498). All paths are relative to `kv-sim2real/`.

## 0. Read this first

### Setup

- **Simulator:** AISim v0.14.0 with our eviction hook and a queue-order hook. Its timing model was fitted to one
  GH200 (`models/gh200-qwen3-32b-fp8-v4.json`, Part 13).
- **Real system ("GPU"):** vLLM 0.33.0, Qwen3-32B-FP8, one NVIDIA GH200 on DeltaAI, 32 running sequences, 8,192
  tokens per pass, 16-token KV blocks. The same policy file runs in both through a hook.
- **Reference point:** LRU eviction with first come, first served admission (vLLM's default). Every gain in this
  file is against it on the same replay; on the GPU, against the LRU run of the same job on the same node.
- **Goodput:** share of requests with first token within 2 s and mean gap between tokens within 50 ms.
  **Mean latency:** arrival to last token. **p99 first-token time:** the tail. **Hit ratio:** share of prompt
  tokens served from the cache. Gains are in percentage points (pp); latency changes in percent.
- **Load "Nx":** multiplier on the trace's arrival rate. Each trace is scored near its knee, the load where LRU
  starts to miss the targets (table below). Later turns of a session are sent after the previous answer ends.
- **Agent:** one Claude (Opus) command-line agent edits `policy.py`, submits it to the simulator on a tune
  window, reads a report, and repeats: 30 submissions and 60 minutes. Its best tune submission is scored once on
  a held-out window it never saw. Arms: it may edit eviction only, scheduling (queue order) only, or both.
  Scores: goodput; mean latency; mean latency with a p99 limit (p99 first-token time at most 1.10 times LRU's
  on the tune window).
- **n and SD:** n identical repeats of an agent run; sample SD over them. A hand-written policy has one value.
- **OPT:** Belady's rule on block-use times recorded under LRU. It maximizes hits; it is a reference, not an
  upper bound on goodput, and agents can exceed it.

### Traces, held-out windows and the load each is scored at (LRU from the cached simulator replay)

{traces}

T#1, T#2, T#3: the UniCache trace mixes. T#7: the ALFRED and ShareGPT sessions of T#1. The other
five are public production traces (provenance in Part 14, log sections 29, 33 and 34).

### Which numbers are current

- Part 15 is the night of 5 to 6 December; its first block is a hand-written summary of that night's answers.
- Part 1 (`results/summary-tables.md`) is the headline simulator table, with n = 6 for the two main cells. Where
  a log section before section 42 (Part 14) gives a different value for the same cell, it was computed from the
  first three runs: use Part 1.
- GPU results are in Part 5 (eviction policies, night of 3 to 4 December) and Part 6 (scheduling and joint
  policies, nights of 4 to 6 December). Rows marked "first hook" in Part 5 used a hook with a bug in block ids and
  are excluded from its error summary.
- Not included because superseded: `results/summary-2026-12-04.md`, `results/agent-runs.md`,
  `results/stage1.md`, `results/stage3-before-reject-fix.md`, `results/policy-table*.md`, log sections 1 to 24
  (the chronological record of the first GPU night; its summary is the first block of Part 14).
- Earlier project results (hit ratio only, Llama-3.2-1B, A100) are in `../docs/mid-semester-report.txt`.

### Claims and where their data is

| Claim | Part |
|---|---|
| Agents against hand-written eviction policies, nine traces | 1 (section A), 3 |
| Exposing scheduling to the agent helps; the tail needs a limit | 1 (section B), 2 |
| Where the joint cell's spread comes from: holding requests back | 4, 14 (section 43) |
| Simulator gains transfer to the GPU | 5, 6, 14 (sections 40 and 44) |
| A team of agents: same score, shorter and explained policies | 7, 8, 14 (sections 39 and 41) |
| Online serving: tuned once goes stale, re-tuning does not | 9 |
| Online serving with a drift check, a deploy gate and memory (weekly and hourly) | 15 |
| Which lever matters (eviction, scheduling, both) and what joint agents used | 15 |
| A clairvoyant joint reference; an agent that edits the whole engine | 15 |
| Who pays for the gain; session-level times | 10, 11 |
| Negative results: Bailian thinking's tail | 12, 14 (sections 37, 45, 46) |
| How the simulator was fitted and how far off it is | 13 |

### Weak spots (say them on the slide or leave the claim out)

- GPU evidence covers three UniCache mixes (T#1, T#2, T#3) and one 150 s slice of one production trace
  (Bailian coder). On T#3 the goodput gain does not transfer (+2 to +5 pp on the GPU against +16 to +19 pp
  simulated; latency does). One run per policy per job; two identical runs on one node differ by about 2 pp of goodput.
- On the Bailian coder slice the simulator is about 15% too fast: the GPU at 0.12x matches the simulator at
  0.14x. That load was fitted after seeing the GPU numbers. LFU's goodput gain did not reproduce in one GPU job
  (+3.2 pp against +12.2 pp simulated; an earlier job on another node gave +10.5 pp).
- The joint cell (both, mean latency with the p99 limit) has a large spread on some traces (SD up to 13.4 pp on
  FreeInference). The p99 limit is enforced on the tune window only; on Bailian thinking it does not hold on
  held-out (p99 1.63 times LRU's).
- Eviction-only agents are ahead of the best hand-written policy on four of nine traces, level on four, behind
  on one. "Best hand-written" is picked on the held-out window, which favours the baseline.
- Online serving, session times, the whole-engine agent and all nine-trace tables are simulator only. Of the
  team's policies, five ran on the GPU, one or two runs each (Part 6).
- The team comparison has n = 3 team runs per trace on all nine traces. The team's mean goodput gain is below
  the single agent's on all nine, inside one single-agent SD each time (Part 7, Part 15).
"""

PARTS = [
    ("Headline simulator tables: agents against baselines, what the agent may edit, heuristic data", "summary-tables.md"),
    ("Every agent cell in full (arm x score), per trace", "arms.md"),
    ("Hand-written baselines on the agent's interface, per trace", "baselines.md"),
    ("Policies that hold requests back, and whether they carry over between traces", "hold-back.md"),
    ("GPU against simulator: eviction policies (3 to 4 December)", "transfer-summary.md"),
    ("GPU against simulator: scheduling and joint policies (4 to 6 December)", "sched-transfer.md"),
    ("Single agent against a Glia-style team; role ablation", "multi-agent.md"),
    ("The team's final T#2 policy and its own explanation (ran on the GPU: +29.1 pp)", None),
    ("Online serving", ["online-chutes.md", "online.md"]),
    ("Who pays for the gain on the GPU (by prompt length and turn)", "reward-check.md"),
    ("Session-level times", "sessions.md"),
    ("Checks and negative results: waiting-time cap, session-label noise, simple queue orders, gain by load and cache size",
     ["age-cap.md", "label-noise.md", "sched-sweep.md", "gain-sweep.md"]),
    ("Simulator fidelity: timing fit and predicted against measured levels", ["stage2.md", "tuning-progression.md", "timing-check.md", "stage3.md"]),
    ("Log: summary of the first GPU night, then sections 25 to 47 verbatim (interpretation, provenance, caveats)", "LOG"),
    ("Night of 5 to 6 December: summary, then which lever matters, knock-outs, two checks on the team, a clairvoyant reference, "
     "the whole-engine agent, and the weekly and hourly drift loops",
     ["night-2026-12-06.head.md", "levers.md", "knockout.md", "team-variants.md", "joint-oracle.md", "whole-engine.md", "online-drift.md", "online-hourly.md"]),
]


def shift(text):
    """Move markdown headings two levels down, outside code fences."""
    out, fence = [], False
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            fence = not fence
        out.append("##" + line if line.startswith("#") and not fence else line)
    return "\n".join(out).rstrip() + "\n"


def log_excerpt():
    lines = LOG.read_text().splitlines()
    idx = lambda start: next(i for i, l in enumerate(lines) if l.startswith(start))
    a, b, c = idx("## Summary (as of 09:15"), idx("## 1. "), idx("## 25. ")
    return "\n".join(lines[a:b] + lines[c:]) + "\n"


def trace_table():
    rows = ["| Trace | Held-out window | Cache, blocks | Load | Requests | LRU goodput | LRU mean latency | LRU p99 first-token time |",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for fam, x in su.MAIN:
        _, blocks, _, desc = at.EVAL[fam]
        m = su.load(ROOT / "runs/baselines-eval" / f"{fam}-x{x}-lru")
        rows.append(f"| {su.SHORT[fam]} | {desc.rsplit(', ', 1)[0]} | {blocks + 1:,} | {x}x | {m['n']:,} | {m['goodput']:.1f}% | "
                    f"{m['e2e'] / 1000:.1f} s | {m['p99'] / 1000:.1f} s |")
    return "\n".join(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=RES / "presentation-data.md")
    args = ap.parse_args()
    out = [HEADER.format(now=datetime.datetime.now().strftime("%Y-%m-%d %H:%M"), traces=trace_table())]
    out.append("### Parts\n\n| Part | Content | Source |\n|---:|---|---|")
    for i, (title, src) in enumerate(PARTS, 1):
        names = "`results/overnight-2026-12-04.md`" if src == "LOG" else "policy file and `EXPLAIN.md` of run `t2-both-latency_guard-glia-r3`" if src is None \
            else ", ".join(f"`results/{s}`" for s in ([src] if isinstance(src, str) else src))
        out.append(f"| {i} | {title} | {names} |")
    out.append("")
    for i, (title, src) in enumerate(PARTS, 1):
        out.append(f"\n---\n\n## Part {i}. {title}\n")
        if src == "LOG":
            out.append(shift(log_excerpt()))
        elif src is None:
            pol = ROOT / "kvpolicy/policies/agent_t2_both_latency_guard_glia_r3.py"
            exp = ROOT / "runs/glia/t2-both-latency_guard-glia-r3/ws/EXPLAIN.md"
            out.append(f"Source: `{pol.relative_to(ROOT)}`\n\n```python\n{pol.read_text().rstrip()}\n```\n")
            out.append(f"Source: `{exp.relative_to(ROOT)}` (written by the team's ablator agent, not by us)\n\n{shift(exp.read_text())}")
        else:
            for s in [src] if isinstance(src, str) else src:
                out.append(f"Source: `results/{s}`\n\n{shift((RES / s).read_text())}")
    args.out.write_text("\n".join(out))
    text = args.out.read_text()
    print(f"{args.out.relative_to(ROOT)}: {len(text):,} bytes, {text.count(chr(10)):,} lines, {len(PARTS)} parts")


if __name__ == "__main__":
    main()
