"""The policy library of the hourly drift study: name -> policy file and the run that produced it."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "runs/online-agents"
RUNS = {"w0-r1": A / "chw-retune-w0-r1", "w0-r2": A / "chw-retune-w0-r2", "w0-r3": A / "chw-retune-w0-r3",
        "w1-r1": A / "chw-retune-w1-r1", "w2-r1": A / "chw-retune-w2-r1", "w3-r1": A / "chw-retune-w3-r1",
        "w4-r1": A / "chw-retune-w4-r1", "ch-r1": ROOT / "runs/arms/ch-both-latency_guard-r1"}
ORIGIN = {"w0-r1": "one agent, tuned on the busiest 3,000 requests of trace week 0", "w0-r2": "one agent, tuned on the busiest 3,000 requests of trace week 0 (repeat 2)",
          "w0-r3": "one agent, tuned on the busiest 3,000 requests of trace week 0 (repeat 3)", "w1-r1": "one agent, tuned on the busiest 3,000 requests of trace week 1",
          "w2-r1": "one agent, tuned on the busiest 3,000 requests of trace week 2", "w3-r1": "one agent, tuned on the busiest 3,000 requests of trace week 3",
          "w4-r1": "one agent, tuned on the busiest 3,000 requests of trace week 4", "ch-r1": "one agent, tuned on a 6-minute window of the same service at a higher load",
          "default": "the server's default: least recently used eviction, first come first served"}


def policy(name):
    """-> path of the library policy `name` ('default': the joint LRU / first come first served file)."""
    if name == "default":
        return ROOT / "kvpolicy/policies/lru_fcfs.py"
    p = Path(name)
    if p.suffix == ".py":
        return p
    run = RUNS[name]
    res = json.loads((run / "result.json").read_text())
    return run / "submissions" / f"{res['selected_submission']:03d}" / "policy.py"


def notes(name):
    run = RUNS.get(name)
    return run / "ws/NOTES.md" if run and (run / "ws/NOTES.md").exists() else None


PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
X, BLOCKS, HOUR_TRACE_MS = 8.0, 12999, 8 * 3600000.0
KEYS = ("requests", "goodput_pct", "latency_mean_ms", "ttft_p99_ms", "hit_ratio_pct", "wall_s")


def slice_hours(period, a, b):
    """-> traces/online2/<period>-h<a>-<b>.jsonl: server-hours [a, b) of the period, timestamps restarted at 0."""
    import subprocess  # noqa: F401
    out = ROOT / f"traces/online2/{period}-h{a}-{b}.jsonl"
    if not out.exists():
        lo, hi = a * HOUR_TRACE_MS, b * HOUR_TRACE_MS
        with open(ROOT / f"traces/online2/ch-{period}.jsonl") as f, open(out, "w") as o:
            for line in f:
                r = json.loads(line)
                if lo <= r["timestamp"] < hi:
                    r["timestamp"] = round(r["timestamp"] - lo, 1)
                    o.write(json.dumps(r, separators=(",", ":")) + "\n")
    return out


def shadow(trace, name):
    """Replay `trace` from an empty cache under library policy `name` (or a policy file) -> summary; cached."""
    import subprocess
    tag = name if not str(name).endswith(".py") else Path(name).parents[2].name + "-" + Path(name).parent.name
    out = ROOT / "runs/online2/shadow" / Path(trace).stem / tag
    if not (out / "summary.json").exists():
        flags = ["--policy", "native"] if name == "default" else ["--policy", str(policy(name)), "--joint"]
        subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(trace), "--blocks", str(BLOCKS), "--speedup", str(X),
                        "--timing-model", str(TIMING), "--out", str(out), *flags], capture_output=True)
    if not (out / "summary.json").exists():
        return None
    s = json.loads((out / "summary.json").read_text())
    return {k: s.get(k) for k in KEYS}
