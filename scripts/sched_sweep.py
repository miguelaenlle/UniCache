#!/usr/bin/env python3
"""Simulator sweep: scheduling order x eviction policy, at the configurations that ran on the GPU.

  sched_sweep.py [--jobs 2] [--out results/sched-sweep.md]

One row per (configuration, eviction policy, scheduling order): goodput, mean first-token
time, mean latency, p99 first-token time, and goodput of long prompts (2,000 tokens and
over), which is where an order that favours short prompts would take its gain from.
Runs on the aisim-sched build; "fcfs" is the engine's own order (no hook).
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
CONFIGS = [("T#2 held-out, 8,000 blocks, 1.0x", "unicache-t2.heldout.w420.jsonl", 7999, 1.0, "agent_t2_multi_a"),
           ("T#1 held-out, 13,000 blocks, 0.6x", "unicache-t1.heldout.w240.jsonl", 12999, 0.6, "agent_t1_single_b"),
           ("T#3 held-out, 13,000 blocks, 1.365x", "unicache-t3.heldout.w420.jsonl", 12999, 1.365, "agent_t3_single_b"),
           ("T#3 tune, 13,000 blocks, 1.365x", "unicache-t3.train.w420.jsonl", 12999, 1.365, "agent_t3_single_b")]
SCHEDS = [("fcfs", None, "{}", "First come, first served (vLLM default)"),
          ("sjf", "sjf", "{}", "Shortest prompt first"),
          ("sjf-aged", "sjf", '{"age_tokens_per_s": 500}', "Shortest prompt first, aged 500 tokens/s"),
          ("session-first", "session_first", "{}", "Returning sessions first"),
          ("las", "las", "{}", "Least attained service per session first"),
          ("oracle-sjf", "oracle_sjf", '{"trace": "TRACE"}', "Oracle: shortest output first (true output lengths)")]
LONG = 2000


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def measure(path):
    rs = [json.loads(line) for line in open(path)]
    rs = [r for r in rs if r.get("ttft_ms") is not None]
    good = lambda r: r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50)
    long = [r for r in rs if r["input_length"] >= LONG]
    return {"n": len(rs), "goodput": 100 * sum(map(good, rs)) / len(rs),
            "ttft": sum(r["ttft_ms"] for r in rs) / len(rs), "e2e": sum(r["e2e_latency_ms"] for r in rs) / len(rs),
            "p99": pct([r["ttft_ms"] for r in rs], 0.99), "max": max(r["ttft_ms"] for r in rs),
            "n_long": len(long), "long_goodput": 100 * sum(map(good, long)) / len(long) if long else float("nan"),
            "long_ttft": sum(r["ttft_ms"] for r in long) / len(long) if long else float("nan")}


def cell(job):
    (label, trace, blocks, speedup, _), evict, (sname, sched, params, _) = job
    out = ROOT / "runs/sched/sweep2" / f"{trace.replace('.jsonl', '')}-b{blocks}-x{speedup}-{evict}-{sname}"
    cache = out / "measure.json"
    if not cache.exists():
        cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(ROOT / "traces" / trace), "--policy", evict,
               "--blocks", str(blocks), "--speedup", str(speedup), "--timing-model", str(TIMING), "--out", str(out),
               "--keep-requests", "--sched-build"]
        if sched:
            cmd += ["--sched", sched, "--sched-params", params.replace("TRACE", str(ROOT / "traces" / trace))]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"{out.name}: {proc.stderr[-1500:]}")
        m = measure(out / "requests.jsonl")
        s = json.loads((out / "summary.json").read_text())
        m["hit"] = s["hit_ratio_pct"]
        m["sched_hook"] = s.get("sched_hook")
        cache.write_text(json.dumps(m))
        for name in ("requests.jsonl", "execution-events.jsonl", "prediction.json"):
            (out / name).unlink(missing_ok=True)
    return job, json.loads(cache.read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--out", type=Path, default=ROOT / "results/sched-sweep.md")
    args = ap.parse_args()
    jobs = [(c, e, s) for c in CONFIGS for e in ("lru", c[4]) for s in SCHEDS]
    with ThreadPoolExecutor(args.jobs) as pool:
        done = dict()
        for job, m in pool.map(cell, jobs):
            done[(job[0][0], job[1], job[2][0])] = m
            print(job[0][0], job[1], job[2][0], f"goodput {m['goodput']:.1f} e2e {m['e2e']:.0f}", flush=True)
    lines = ["# Scheduling order x eviction policy (simulator, whole replay)", "",
             "Gains are against first come, first served with LRU eviction in the same configuration.",
             f"Long prompts: {LONG:,} tokens and over.", ""]
    for c in CONFIGS:
        base = done[(c[0], "lru", "fcfs")]
        lines += [f"## {c[0]}", "",
                  "| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for evict in ("lru", c[4]):
            for sname, _, _, slabel in SCHEDS:
                m = done[(c[0], evict, sname)]
                lines.append(f"| {'LRU' if evict == 'lru' else 'Agent (' + evict + ')'} | {slabel} | {m['goodput']:.1f}% | "
                             f"{m['goodput'] - base['goodput']:+.1f} pp | {m['ttft']:,.0f} ms ({100 * (m['ttft'] / base['ttft'] - 1):+.0f}%) | "
                             f"{m['e2e']:,.0f} ms ({100 * (m['e2e'] / base['e2e'] - 1):+.0f}%) | {m['p99'] / 1000:.1f} s | {m['max'] / 1000:.1f} s | "
                             f"{m['long_goodput']:.1f}% ({m['n_long']:,}) | {m['hit']:.1f}% |")
        lines.append("")
    args.out.write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
