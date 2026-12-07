#!/usr/bin/env python3
"""One continuous replay of a period under one policy, scored per server-hour.

  hourly.py <period D|E> <name> <policy.py | native>        (run from anywhere; writes runs/online2/cont/<period>/<name>/hours.json)

hours.json: {"<hour>": {"n", "good", "e2e_ms" (sum), "prompt", "reused", "ttft" (sorted ms, rounded)}} for every
server-hour (3,600 s of server time, 8 trace-hours at 8.0x) by request arrival. The per-request file is deleted
after scoring (about 180 MB per replay).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
X, BLOCKS, HOUR_MS = 8.0, 12999, 3600000.0


def hours_of(requests_path):
    out = {}
    for line in open(requests_path):
        r = json.loads(line)
        if r.get("ttft_ms") is None:
            continue
        h = out.setdefault(int(r["arrival_time_ms"] // HOUR_MS), {"n": 0, "good": 0, "e2e_ms": 0.0, "prompt": 0, "reused": 0, "ttft": []})
        h["n"] += 1
        h["good"] += r["ttft_ms"] <= 2000 and (r.get("itl_ms") is None or r["itl_ms"] <= 50)
        h["e2e_ms"] += r["e2e_latency_ms"]
        h["prompt"] += r["input_length"]
        h["reused"] += min(r.get("first_admission_reused_input_tokens") or 0, r["input_length"])
        h["ttft"].append(round(r["ttft_ms"]))
    for h in out.values():
        h["ttft"].sort()
        h["e2e_ms"] = round(h["e2e_ms"])
    return {str(k): out[k] for k in sorted(out)}


def replay(trace, out, policy, schedule=None):
    """policy: 'native' (the default: LRU, first come first served), a policy file, or None with a schedule
    [[start_ms, policy file or 'lru_fcfs'], ...] for the time-switched wrapper (kvpolicy/policies/scheduled.py)."""
    out = Path(out)
    if (out / "hours.json").exists():
        return json.loads((out / "hours.json").read_text())
    if schedule is not None:
        flags = ["--policy", "scheduled", "--params", json.dumps({"schedule": schedule}), "--joint"]
    else:
        flags = ["--policy", "native"] if policy == "native" else ["--policy", str(policy), "--joint"]
    t0 = time.time()
    proc = subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--blocks", str(BLOCKS), "--speedup", str(X),
                           "--timing-model", str(TIMING), "--out", str(out), "--keep-requests", *flags], capture_output=True, text=True)
    if not (out / "requests.jsonl").exists():
        (out / "error.txt").write_text(proc.stderr[-3000:])
        return None
    hours = hours_of(out / "requests.jsonl")
    (out / "hours.json").write_text(json.dumps(hours))
    (out / "requests.jsonl").unlink()
    (out / "wall_s").write_text(f"{time.time() - t0:.0f}\n")
    return hours


if __name__ == "__main__":
    period, name, policy = sys.argv[1:4]
    h = replay(ROOT / f"traces/online2/ch-{period}.jsonl", ROOT / "runs/online2/cont" / period / name, policy)
    print(time.strftime("%T"), period, name, "failed" if h is None else f"{len(h)} hours, {sum(v['n'] for v in h.values()):,} requests, "
          f"goodput {100 * sum(v['good'] for v in h.values()) / sum(v['n'] for v in h.values()):.1f}%", flush=True)
