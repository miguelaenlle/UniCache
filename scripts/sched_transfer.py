#!/usr/bin/env python3
"""Scheduling transfer: GPU replays with a queue-order policy against the simulator's prediction.

  sched_transfer.py --jobs 3727761 3727800 ... [--out results/sched-transfer.md]      (run from scripts/)

Each job ran several policies on one node (gpu/replay_multi.sbatch, entries TRACE:POLICY[:joint|:<order>]).
Policies are compared with the LRU, first come first served run of the SAME job, on the requests that completed
in every run of the job and in every simulator twin. The simulator twin is the same trace, policy, cache size
minus one block and nominal load, on the build with the scheduling hook.
"""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
MODEL = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("ttft_ms") is None or r.get("terminal_status", "completed") != "completed":
            continue
        rows[(r.get("session_id") or "", r.get("turn_index", 0))] = r
    return rows


def stats(rows, keys):
    rs = [rows[k] for k in keys]
    n = len(rs)
    ttft = sorted(r["ttft_ms"] for r in rs)
    prompt = sum(r["input_length"] for r in rs)
    return {"n": n,
            "goodput": 100 * sum(r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50) for r in rs) / n,
            "e2e": sum(r["e2e_latency_ms"] for r in rs) / n,
            "p99": ttft[min(n - 1, int(0.99 * n))], "max": ttft[-1],
            "hit": 100 * sum(min(r.get("first_admission_reused_input_tokens") or 0, r["input_length"]) for r in rs) / prompt}


def sim_twin(meta):
    policy, sched = meta["policy"], meta.get("sched") or ""
    flags = ["--policy", "lru" if policy == "native" else policy]
    if sched == "joint":
        flags.append("--joint")
    elif sched and sched != "events":
        flags += ["--sched", sched]
    else:
        flags.append("--sched-build")
    blocks = int(meta["blocks"]) - 1
    out = ROOT / "runs/stage3-sim/sched" / f"{meta['trace'].replace('.jsonl', '')}-x{meta['speedup']}-b{blocks}-{policy}-{sched or 'fcfs0'}"
    if not (out / "requests.jsonl").exists():
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(ROOT / "traces" / meta["trace"]), "--blocks", str(blocks),
                        "--speedup", str(meta["speedup"]), "--timing-model", str(MODEL), "--out", str(out), "--keep-requests", *flags],
                       check=True, capture_output=True)
    return load(out / "requests.jsonl")


def label(meta):
    sched = meta.get("sched") or ""
    if sched == "joint":
        return f"{meta['policy']} (eviction and queue order)"
    if sched and sched != "events":
        return f"{meta['policy']} eviction, {sched} order (through the hook)"
    return f"{meta['policy']} eviction, first come first served (no hook)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "results/sched-transfer.md")
    args = ap.parse_args()
    lines = ["# Scheduling on the GPU against the simulator (one GH200, Qwen3-32B-FP8, vLLM 0.33)", "",
             "Each job ran its policies one after another on one node. Gains are against the first LRU, first come first",
             "served run of the same job, over the requests that completed in every run of the job and in every simulator",
             "twin. Simulator: same trace, policy and cache size, nominal load. Hook columns: how many scheduling passes",
             "the queue-order policy was asked in, in how many it changed the queue, requests held back, invalid answers.", ""]
    for job in args.jobs:
        runs = []
        for d in sorted((ROOT / "runs/gpu").glob(f"replay-{job}-*"), key=lambda p: int(p.name.rsplit("-", 1)[1])):
            if not (d / "requests.jsonl").exists() or not (d / "run.json").exists():
                continue
            meta = json.loads((d / "run.json").read_text())
            hook = d / "steplog.jsonl.schedhook.json"
            runs.append({"meta": meta, "gpu": load(d / "requests.jsonl"), "sim": sim_twin(meta), "dir": d,
                         "hook": json.loads(hook.read_text()) if hook.exists() else None})
        if not runs:
            continue
        keys = set.intersection(*[set(r["gpu"]) & set(r["sim"]) for r in runs])
        base = next((r for r in runs if r["meta"]["policy"] in ("lru", "native") and not (r["meta"].get("sched") or "")), runs[0])
        bg, bs = stats(base["gpu"], keys), stats(base["sim"], keys)
        m0 = base["meta"]
        lines += [f"## Job {job}: {m0['trace']}, {m0['speedup']}x, {m0['blocks']} blocks, node {m0.get('node', '?')}", "",
                  f"{len(keys):,} requests compared. LRU with first come, first served: goodput {bg['goodput']:.1f}% on the GPU and {bs['goodput']:.1f}% in the "
                  f"simulator; mean latency {bg['e2e']:,.0f} and {bs['e2e']:,.0f} ms; p99 first-token time {bg['p99'] / 1000:.1f} and {bs['p99'] / 1000:.1f} s; "
                  f"hit ratio {bg['hit']:.1f} and {bs['hit']:.1f}%.", "",
                  "| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for i, r in enumerate(runs, 1):
            g, s = stats(r["gpu"], keys), stats(r["sim"], keys)
            h = r["hook"]
            hook = f"{h['calls']:,} / {h['reordered']:,} / {h['held']:,} / {h['invalid']:,}" if h else "—"
            lines.append(f"| {i} | {label(r['meta'])} | {g['goodput'] - bg['goodput']:+.1f} pp | {s['goodput'] - bs['goodput']:+.1f} pp | "
                         f"{100 * (g['e2e'] / bg['e2e'] - 1):+.0f}% | {100 * (s['e2e'] / bs['e2e'] - 1):+.0f}% | {g['p99'] / 1000:.1f} s | {s['p99'] / 1000:.1f} s | "
                         f"{g['hit'] - bg['hit']:+.1f} pp | {s['hit'] - bs['hit']:+.1f} pp | {hook} |")
        lines.append("")
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
