#!/usr/bin/env python3
"""Re-slice Combined 90h Trigger #1 (t=36h) and Trigger #2 (t=65h) WITHOUT early-exit break,
re-initialize comb-trig1-r{1..3} & comb-trig2-r{1..3}, and verify sub000 baselines!"""
import json, shutil, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/Users/miguel/Documents/Agentic-KV-Eviction/kv-sim2real")
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
BRAIN = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e")
TR_DIR = BRAIN / "scratch/online_7d/traces"
OUT_RUNS = ROOT / "runs/online-7d"
BLOCKS = 12999
HOUR_MS = 3_600_000.0
stream_90h_p = TR_DIR / "stream_90h_3reg.jsonl"


def slice_exact_all(stream_p, windows):
    """Single clean pass over stream_90h_3reg.jsonl (no early break!) extracting all requested (name, lo_h, hi_h, cap) slices."""
    buckets = {nm: {"lo": max(0.0, lo * HOUR_MS - 25_000.0), "hi": hi * HOUR_MS, "cap": cap, "sids": set(), "rows": []}
               for nm, lo, hi, cap in windows}
    for ln in open(stream_p):
        r = json.loads(ln)
        sid = r["session_id"]
        has_t = "timestamp" in r
        t = r["timestamp"] if has_t else None
        for b in buckets.values():
            if has_t and sid not in b["sids"]:
                if b["lo"] <= t < b["hi"]:
                    b["sids"].add(sid)
                    r2 = dict(r); r2["timestamp"] = round(t - b["lo"], 1)
                    b["rows"].append(r2)
            elif sid in b["sids"]:
                r2 = dict(r)
                if has_t:
                    if t >= b["hi"]:
                        continue
                    r2["timestamp"] = round(t - b["lo"], 1)
                b["rows"].append(r2)

    out_paths = {}
    for nm, lo, hi, cap in windows:
        rows = buckets[nm]["rows"]
        if cap and len(rows) > cap:
            ts_all = sorted(r["timestamp"] for r in rows if "timestamp" in r)
            cut_t = ts_all[max(0, len(ts_all) - int(cap * 0.78))]
            sids2 = set()
            out2 = []
            for r in rows:
                r2 = dict(r); sid = r2["session_id"]
                if "timestamp" in r2 and sid not in sids2:
                    if r2["timestamp"] >= cut_t:
                        sids2.add(sid); r2["timestamp"] = round(r2["timestamp"] - cut_t, 1); out2.append(r2)
                elif sid in sids2:
                    if "timestamp" in r2:
                        r2["timestamp"] = round(r2["timestamp"] - cut_t, 1)
                    out2.append(r2)
            rows = out2
        fp = TR_DIR / f"{nm}.jsonl"
        fp.write_text("\n".join(json.dumps(x, separators=(",", ":")) for x in rows) + "\n")
        out_paths[nm] = fp
        print(f"  Exact slice {fp.name}: {len(rows)} reqs")
    return out_paths


# Note: Phase 2 starts at h30 -> Trigger #1 confirmed at t = 36h (lb=[30, 36), gate=[36, 37))!
# Phase 3 starts at h60 -> Coding GP (~62%) drops to Reasoning GP (~38%), >=12pp drop for K=2 consecutive checks confirms at t = 64h (lb=[58, 64), gate=[64, 65))!
paths = slice_exact_all(stream_90h_p, [
    ("comb_exact_h30_36_lb",   30, 36, 13000),
    ("comb_exact_h36_37_gate", 36, 37, 15000),
    ("comb_exact_h58_64_lb",   58, 64, 14000),
    ("comb_exact_h64_65_gate", 64, 65, 16000),
])

specs = [
    (f"comb-trig1-r{r}", paths["comb_exact_h30_36_lb"], paths["comb_exact_h36_37_gate"]) for r in (1, 2, 3)
] + [
    (f"comb-trig2-r{r}", paths["comb_exact_h58_64_lb"], paths["comb_exact_h64_65_gate"]) for r in (1, 2, 3)
]


def init_one(spec):
    rname, tf, hf = spec
    rdir = OUT_RUNS / rname
    shutil.rmtree(rdir, ignore_errors=True)
    subprocess.run([
        str(PY), str(ROOT / "agent/make_run.py"),
        "--name", rname, "--tune", str(tf), "--heldout", str(hf),
        "--speedup", "1.0", "--blocks", str(BLOCKS),
        "--arm", "both", "--objective", "latency_guard",
        "--minutes", "28", "--max-submissions", "20",
        "--out", str(rdir)
    ], check=True, cwd=ROOT, capture_output=True)
    r0 = json.loads((rdir / "submissions/000/report.json").read_text())
    return f"{rname}: sub000 GP={r0['goodput_pct']:.1f}%, lat={r0['latency_mean_ms']/1000:.2f}s, p99={r0['ttft_p99_ms']/1000:.2f}s"


with ThreadPoolExecutor(6) as pool:
    for msg in pool.map(init_one, specs):
        print(" ", msg)
