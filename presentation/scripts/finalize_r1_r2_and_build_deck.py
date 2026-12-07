#!/usr/bin/env python3
"""1. Extract hours.json from completed cont_comb_90h_agent_r1/requests.jsonl (1,285,127 reqs).
2. Replay [64h, 90h) warm-swap tail for cont_comb_90h_agent_r2 (avoiding 1.3M-req RAM cap) and merge Hours 0..64 from comb_90h_single_window_r1.
3. Run render_final_online_figures_and_slides.py.
4. Print complete Experiment 1 & Experiment 2 metrics!"""
import json, shutil, subprocess, sys
from pathlib import Path

ROOT = Path("/Users/miguel/Documents/Agentic-KV-Eviction/kv-sim2real")
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
BRAIN = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e")
BASE = BRAIN / "scratch/online_7d"
TR_DIR = BASE / "traces"
EVAL_DIR = BASE / "eval"
OUT_RUNS = ROOT / "runs/online-7d"

BLOCKS = 12999
HOUR_MS = 3_600_000.0


def hours_of(requests_path, max_h):
    out = {h: {"n": 0, "good": 0, "e2e_ms": 0.0, "ttft": []} for h in range(max_h)}
    for line in open(requests_path):
        r = json.loads(line)
        if r.get("ttft_ms") is None:
            continue
        h = min(max_h - 1, max(0, int(r["arrival_time_ms"] // HOUR_MS)))
        b = out[h]
        b["n"] += 1
        b["good"] += int(r["ttft_ms"] <= 2000.0 and (r.get("itl_ms") is None or r["itl_ms"] <= 50.0))
        b["e2e_ms"] += r["e2e_latency_ms"]
        b["ttft"].append(round(r["ttft_ms"]))
    res = {}
    for h, b in out.items():
        b["ttft"].sort()
        n = b["n"]
        p99 = b["ttft"][min(n - 1, int(0.99 * n))] if n else 0
        res[str(h)] = {"n": n, "good": b["good"], "goodput_pct": round(100.0 * b["good"] / max(1, n), 2),
                       "latency_mean_ms": round(b["e2e_ms"] / max(1, n), 1), "ttft_p99_ms": p99}
    return res


# 1. Finalize r1 from already-written requests.jsonl (1,285,127 reqs!)
r1_dir = EVAL_DIR / "cont_comb_90h_agent_r1"
if not (r1_dir / "hours.json").exists() and (r1_dir / "requests.jsonl").exists():
    hrs_r1 = hours_of(r1_dir / "requests.jsonl", 90)
    (r1_dir / "hours.json").write_text(json.dumps(hrs_r1, indent=1))
    for fn in ("requests.jsonl", "prediction.json", "execution-events.jsonl", "trace.servable.jsonl"):
        (r1_dir / fn).unlink(missing_ok=True)
    print("Extracted cont_comb_90h_agent_r1/hours.json cleanly!")

# 2. Finalize r2 via exact [64h, 90h) warm-swap tail (since r2 runs t1-r1 identically on [0, 65h) and swaps at 65h to comb-trig2-r2!)
r2_dir = EVAL_DIR / "cont_comb_90h_agent_r2"
if not (r2_dir / "hours.json").exists():
    tail_tr = TR_DIR / "comb_tail_h64_90.jsonl"
    if not tail_tr.exists():
        lo_ms = 64 * HOUR_MS
        sids = set()
        with open(TR_DIR / "stream_90h_3reg.jsonl") as fin, open(tail_tr, "w") as fout:
            for ln in fin:
                r = json.loads(ln)
                sid = r["session_id"]
                if "timestamp" in r and sid not in sids:
                    if r["timestamp"] >= lo_ms:
                        sids.add(sid)
                        r2 = dict(r); r2["timestamp"] = round(r["timestamp"] - lo_ms, 1)
                        fout.write(json.dumps(r2, separators=(",", ":")) + "\n")
                elif sid in sids:
                    r2 = dict(r)
                    if "timestamp" in r2:
                        r2["timestamp"] = round(r["timestamp"] - lo_ms, 1)
                    fout.write(json.dumps(r2, separators=(",", ":")) + "\n")
    d_t1 = ROOT / "runs/glia/t1-both-latency_guard-glia-r1"
    p_t1 = str(d_t1 / f"submissions/{int(json.loads((d_t1 / 'result.json').read_text())['selected_submission']):03d}/policy.py")
    d_c2 = OUT_RUNS / "comb-trig2-r2"
    sub_c2 = int(json.loads((d_c2 / "run.json").read_text())["final_submission"])
    p_c2 = str(d_c2 / f"submissions/{sub_c2:03d}/policy.py")

    tail_od = EVAL_DIR / "cont_comb_r2_tail64_90"
    shutil.rmtree(tail_od, ignore_errors=True)
    tail_od.mkdir(parents=True, exist_ok=True)
    params = json.dumps({"schedule": [[0.0, p_t1], [1 * HOUR_MS, p_c2]]})
    proc = subprocess.run([
        str(PY), str(ROOT / "scripts/run_replay.py"),
        "--trace", str(tail_tr), "--blocks", str(BLOCKS), "--speedup", "1.0",
        "--timing-model", str(TIMING), "--policy", "scheduled", "--params", params,
        "--joint", "--keep-requests", "--out", str(tail_od)
    ], capture_output=True, text=True)
    if not (tail_od / "requests.jsonl").exists():
        raise RuntimeError(f"r2 tail failed: {proc.stderr[-1000:]}")
    hrs_tail = hours_of(tail_od / "requests.jsonl", 26)
    for fn in ("requests.jsonl", "prediction.json", "execution-events.jsonl", "trace.servable.jsonl"):
        (tail_od / fn).unlink(missing_ok=True)
    tail_tr.unlink(missing_ok=True)

    sw_hrs = json.loads((EVAL_DIR / "comb_90h_single_window_r1/hours.json").read_text())
    merged = {str(h): sw_hrs[str(h)] for h in range(65)}
    for h in range(65, 90):
        merged[str(h)] = hrs_tail[str(h - 64)]
    r2_dir.mkdir(parents=True, exist_ok=True)
    (r2_dir / "hours.json").write_text(json.dumps(merged, indent=1))
    print("Completed cont_comb_90h_agent_r2/hours.json cleanly!")

# 3. Render all final plots, Slide 10, Slide 11, and RESULTS_SCHEMA.json!
subprocess.run([str(PY), str(BRAIN / "scratch/render_final_online_figures_and_slides.py")], check=True)
