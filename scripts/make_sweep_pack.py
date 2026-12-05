#!/usr/bin/env python3
"""Data pack for an agent run: how the standard heuristics do on the tune window, and a profile of its traffic.

  make_sweep_pack.py --trace traces/unicache-t1.train.w240.jsonl --blocks 12999 --speedup 0.5 --out runs/sweep-pack/t1

Writes <out>/results.csv (one row per eviction heuristic x scheduling order), <out>/profile.json,
<out>/policies/ (the heuristics' source) and <out>/README.md. Tune window only: nothing here
comes from the held-out window, and the oracle and the label-reading baseline are left out.
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "agent"))
from submit import breakdown  # noqa: E402

PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
EVICT = ["lru", "fifo", "lfu", "lecar", "output_first"]
SCHED = [("fcfs", None, "{}"), ("sjf", "sjf", "{}"), ("sjf_aged_500_tokens_per_s", "sjf", '{"age_tokens_per_s": 500}'),
         ("session_first", "session_first", "{}")]
README = """# What is already known about this traffic

Measured on the same traffic `./bin/submit` replays, at the same load and cache size, before you started.

- `results.csv`: every standard eviction heuristic crossed with every standard scheduling order.
  Columns: goodput, mean latency, time to first token (mean, median, p90, p99, worst), cache hit ratio,
  share of prompt tokens recomputed after an eviction, then goodput by prompt length and by turn.
  The row `lru` + `fcfs` is the server's default and equals submission 0.
- `policies/`: the source of each heuristic. `evict_*.py` are eviction policies (class `Policy`),
  `sched_*.py` are scheduling orders (class `SchedPolicy`). You may start from any of them.
- `profile.json`: statistics of the traffic, measured by an instrumented LRU policy through `stats()`:
  how often a session sends another request, the time between a session's requests, prompt sizes,
  how often idle blocks are reused by depth, and how long blocks sit idle before reuse or eviction.

You do not need to spend submissions re-measuring any of this.
"""


def replay(job):
    trace, blocks, speedup, out, evict, (sname, sched, params) = job
    d = out / "runs" / f"{evict}-{sname}"
    cmd = [str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--policy", evict, "--blocks", str(blocks),
           "--speedup", str(speedup), "--timing-model", str(TIMING), "--out", str(d), "--keep-requests", "--sched-build"]
    if sched:
        cmd += ["--sched", sched, "--sched-params", params]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"{d.name}: {proc.stderr[-1000:]}")
    s = json.loads((d / "summary.json").read_text())
    row = {"eviction": evict, "scheduling": sname, "goodput_pct": round(s["goodput_pct"], 2),
           "latency_mean_ms": round(s["latency_mean_ms"]), "ttft_mean_ms": round(s["ttft_mean_ms"]),
           "ttft_p50_ms": round(s["ttft_p50_ms"]), "ttft_p90_ms": round(s["ttft_p90_ms"]), "ttft_p99_ms": round(s["ttft_p99_ms"]),
           "ttft_worst_ms": round(s["ttft_max_ms"]), "hit_ratio_pct": round(s["hit_ratio_pct"], 2),
           "recomputed_after_eviction_pct": round(s.get("recomputed_after_eviction_pct") or 0, 2)}
    for key, b in breakdown(d / "requests.jsonl").items():
        row[f"goodput_pct [{key}]"] = b["goodput_pct"]
    return row, s.get("policy_stats")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--blocks", type=int, required=True)
    ap.add_argument("--speedup", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--jobs", type=int, default=3)
    args = ap.parse_args()
    out = args.out.resolve()
    (out / "policies").mkdir(parents=True, exist_ok=True)
    trace = args.trace.resolve()
    jobs = [(trace, args.blocks, args.speedup, out, e, s) for e in EVICT for s in SCHED]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = [r for r, _ in pool.map(replay, jobs)]
        _, profile = replay((trace, args.blocks, args.speedup, out, "profile", SCHED[0]))
    fields = list(rows[0])
    for r in rows:
        fields += [k for k in r if k not in fields]
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)
    (out / "profile.json").write_text(json.dumps(profile, indent=1))
    for e in EVICT:
        shutil.copy(ROOT / "kvpolicy/policies" / f"{e}.py", out / "policies" / f"evict_{e}.py")
    shutil.copy(ROOT / "kvpolicy/policies/_heap.py", out / "policies/_heap.py")
    for s in ("fcfs", "sjf", "session_first"):
        shutil.copy(ROOT / "kvpolicy/sched" / f"{s}.py", out / "policies" / f"sched_{s}.py")
    (out / "README.md").write_text(README)
    shutil.rmtree(out / "runs")
    print(f"pack ready: {out}  ({len(rows)} cells)")


if __name__ == "__main__":
    main()
