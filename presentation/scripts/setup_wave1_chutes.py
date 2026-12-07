#!/usr/bin/env python3
"""Slice causal Chutes 6.0x windows, initialize Wave 1 runs (ch-wpre-r1 + ch-trig1-r1..3),
and verify Submission 000 baselines before launching Wave 1 in tmux!"""
import json
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/Users/miguel/Documents/Agentic-KV-Eviction/kv-sim2real")
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
BRAIN = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e")
TR_DIR = BRAIN / "scratch/online_7d/traces"
TR_DIR.mkdir(parents=True, exist_ok=True)
OUT_RUNS = ROOT / "runs/online-7d"
OUT_RUNS.mkdir(parents=True, exist_ok=True)

WEEK_MS = 7 * 86_400_000.0
SRV_HR_RAW = 6.0 * 3_600_000.0  # 1 server-hour at 6.0x = 6 raw trace-hours = 21,600,000 ms

# 1. Pre-trace single window right before ch-D.jsonl: [-6h, 0h) of Week 0 (tune) + dummy heldout
wpre_p = TR_DIR / "ch_wpre_6h.jsonl"
dummy_ho = TR_DIR / "ch_dummy_1h.jsonl"
if not wpre_p.exists():
    lo = WEEK_MS - 6 * SRV_HR_RAW
    hi = WEEK_MS
    lo_d = WEEK_MS - 1 * SRV_HR_RAW
    with open(ROOT / "traces/online/ch-all.jsonl") as fin, open(wpre_p, "w") as ft, open(dummy_ho, "w") as fd:
        for ln in fin:
            r = json.loads(ln)
            t = r["timestamp"]
            if lo <= t < hi:
                r2 = dict(r); r2["timestamp"] = round(t - lo, 1)
                ft.write(json.dumps(r2, separators=(",", ":")) + "\n")
                if t >= lo_d:
                    r3 = dict(r); r3["timestamp"] = round(t - lo_d, 1)
                    fd.write(json.dumps(r3, separators=(",", ":")) + "\n")
            elif t >= hi:
                break

# 2. Trigger #1 on ch-D.jsonl (confirmed at t = 15.0h after h13=75.1%, h14=72.7% both >=12pp below B0=88.6%):
#    Lookback = [9.0h, 15.0h) (6 server-hours), Gate = [15.0h, 16.0h) (1 server-hour while agent tunes!)
lb1_p = TR_DIR / "ch_D_h09_15_lb6h.jsonl"
gt1_p = TR_DIR / "ch_D_h15_16_gate1h.jsonl"
if not lb1_p.exists():
    lo_lb, hi_lb, hi_gt = 9 * SRV_HR_RAW, 15 * SRV_HR_RAW, 16 * SRV_HR_RAW
    with open(ROOT / "traces/online2/ch-D.jsonl") as fin, open(lb1_p, "w") as flb, open(gt1_p, "w") as fgt:
        for ln in fin:
            r = json.loads(ln)
            t = r["timestamp"]
            if lo_lb <= t < hi_lb:
                r2 = dict(r); r2["timestamp"] = round(t - lo_lb, 1)
                flb.write(json.dumps(r2, separators=(",", ":")) + "\n")
            elif hi_lb <= t < hi_gt:
                r2 = dict(r); r2["timestamp"] = round(t - hi_lb, 1)
                fgt.write(json.dumps(r2, separators=(",", ":")) + "\n")
            elif t >= hi_gt:
                break

for p in (wpre_p, lb1_p, gt1_p):
    print(f"Sliced {p.name}: {sum(1 for _ in open(p))} requests")

# 3. Create 4 runs in parallel via agent/make_run.py:
#    - ch-wpre-r1 (Single-Window Pre-Trace policy on [-6h, 0h) right before ch-D!)
#    - ch-trig1-r1, ch-trig1-r2, ch-trig1-r3 (Online 3-Role Agent Trigger #1 on [9h, 15h)!)
specs = [
    ("ch-wpre-r1",  wpre_p, dummy_ho),
    ("ch-trig1-r1", lb1_p,  gt1_p),
    ("ch-trig1-r2", lb1_p,  gt1_p),
    ("ch-trig1-r3", lb1_p,  gt1_p),
]


def init_one(spec):
    rname, tune_f, ho_f = spec
    rdir = OUT_RUNS / rname
    if not (rdir / "submissions/000/report.json").exists():
        shutil.rmtree(rdir, ignore_errors=True)
        subprocess.run([
            str(PY), str(ROOT / "agent/make_run.py"),
            "--name", rname, "--tune", str(tune_f), "--heldout", str(ho_f),
            "--speedup", "6.0", "--blocks", "12999",
            "--arm", "both", "--objective", "latency_guard",
            "--minutes", "32", "--max-submissions", "20",
            "--out", str(rdir)
        ], check=True, cwd=ROOT)
    r0 = json.loads((rdir / "submissions/000/report.json").read_text())
    return f"{rname}: sub000 GP={r0['goodput_pct']:.1f}%, lat={r0['latency_mean_ms']/1000:.2f}s, p99={r0['ttft_p99_ms']/1000:.2f}s"


with ThreadPoolExecutor(4) as pool:
    for msg in pool.map(init_one, specs):
        print(" ", msg)
