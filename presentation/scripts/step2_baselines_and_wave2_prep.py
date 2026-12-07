#!/usr/bin/env python3
"""1. Check Wave 1 live status.
2. Replay Single-Window Pre-Trace Agent (t1-r1, trained on disjoint pre-trace T#1 window) continuously on stream_90h_3reg.jsonl!
3. Run exact 1h Drift Controller (6h rolling GP drops >= 12.0 pp below post-swap 6h baseline for K=2 consecutive checks)
   to pinpoint exact trigger hours on stream_90h_3reg.jsonl, slice lookback/gate windows, sweep the 18-Cell Heuristic Grid
   on BOTH Chutes & Combined 90h, and initialize Wave 2 & Wave 3 workspaces!"""
import json, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path("/Users/miguel/Documents/Agentic-KV-Eviction/kv-sim2real")
PY = ROOT / "aisim/python/aisim/.venv/bin/python"
TIMING = ROOT / "models/gh200-qwen3-32b-fp8-v4.json"
BRAIN = Path("/Users/miguel/.gemini/antigravity/brain/0e7b679b-0215-4fa4-8a08-c335444de63e")
BASE = BRAIN / "scratch/online_7d"
TR_DIR = BASE / "traces"
EVAL_DIR = BASE / "eval"
GRID_DIR = BRAIN / "scratch/online_final_15w/hw_grid_joint"
OUT_RUNS = ROOT / "runs/online-7d"

BLOCKS = 12999
HOUR_MS = 3_600_000.0
GUARD = 1.10

print("=== 1. Wave 1 Live Status ===")
for rname in ("ch-wpre-r1", "ch-trig1-r1", "ch-trig1-r2", "ch-trig1-r3"):
    subs = sorted((OUT_RUNS / f"{rname}/submissions").glob("[0-9][0-9][0-9]/report.json"))
    done = (OUT_RUNS / f"{rname}/agent.done").exists()
    best_lat, best_gp = None, None
    if subs:
        r0 = json.loads(subs[0].read_text())
        lim = 1.10 * r0["ttft_p99_ms"]
        valids = [json.loads(s.read_text()) for s in subs if json.loads(s.read_text()).get("status") == "ok" and json.loads(s.read_text()).get("ttft_p99_ms", 1e18) <= lim]
        if valids:
            b = min(valids, key=lambda x: x["latency_mean_ms"])
            best_lat, best_gp = round(b["latency_mean_ms"] / 1000.0, 2), round(b["goodput_pct"], 2)
    print(f"  {rname:14s}: {len(subs)-1:2d}/20 subs | done={done} | best valid GP={best_gp}% (lat={best_lat}s)")


def sel_glia_pol(tag, r):
    d = ROOT / f"runs/glia/{tag}-both-latency_guard-glia-r{r}"
    rj = json.loads((d / "result.json").read_text())
    return str(d / f"submissions/{int(rj['selected_submission']):03d}/policy.py")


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


# 2. Replay Single-Window Pre-Trace Policy (t1-r1) continuously across all 90 hours!
stream_90h_p = TR_DIR / "stream_90h_3reg.jsonl"
p_t1_r1 = sel_glia_pol("t1", 1)
od_comb_sw = EVAL_DIR / "comb_90h_single_window_r1"
if not (od_comb_sw / "hours.json").exists():
    t0 = time.time()
    od_comb_sw.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"),
                    "--trace", str(stream_90h_p), "--blocks", str(BLOCKS), "--speedup", "1.0",
                    "--timing-model", str(TIMING), "--policy", p_t1_r1, "--joint",
                    "--keep-requests", "--out", str(od_comb_sw)], check=True, capture_output=True)
    hrs = hours_of(od_comb_sw / "requests.jsonl", 90)
    (od_comb_sw / "hours.json").write_text(json.dumps(hrs, indent=1))
    for fn in ("requests.jsonl", "prediction.json", "execution-events.jsonl", "trace.servable.jsonl"):
        (od_comb_sw / fn).unlink(missing_ok=True)
    print(f"Finished 90h Single-Window (t1-r1) continuous replay in {time.time()-t0:.1f}s!")

h_sw = json.loads((od_comb_sw / "hours.json").read_text())
h_def = json.loads((EVAL_DIR / "comb_90h_default/hours.json").read_text())
for phase, a, b in [("Phase 1 Chat (h0-29)", 0, 30), ("Phase 2 Coding (h30-59)", 30, 60), ("Phase 3 Reasoning (h60-89)", 60, 90)]:
    g_sw = sum(h_sw[str(h)]["good"] for h in range(a, b))
    n_sw = sum(h_sw[str(h)]["n"] for h in range(a, b))
    g_df = sum(h_def[str(h)]["good"] for h in range(a, b))
    n_df = sum(h_def[str(h)]["n"] for h in range(a, b))
    print(f"  {phase:28s}: Default={100*g_df/max(1,n_df):5.1f}% | Single-Window(t1-r1)={100*g_sw/max(1,n_sw):5.1f}%")

# Check exact Trigger #1 hour on stream_90h_3reg starting from Single-Window (t1-r1):
# Initial 6h baseline B0 = mean GP over hours 0..5:
gp1_sw = [h_sw[str(h)]["goodput_pct"] for h in range(90)]
r6_sw = [sum(gp1_sw[max(0, h - 5):h + 1]) / len(gp1_sw[max(0, h - 5):h + 1]) for h in range(90)]
B0 = r6_sw[5]
streak = 0
t_trig1 = None
for h in range(6, 60):
    if r6_sw[h] <= B0 - 12.0:
        streak += 1
        if streak >= 2:
            t_trig1 = h + 1  # end of hour h = t = (h+1).0 server-hours!
            break
    else:
        streak = 0
print(f"\nCombined 90h: B0={B0:.1f}% (thresh={B0-12.0:.1f}%) -> Trigger #1 confirmed at t = {t_trig1}.0h (r6={r6_sw[t_trig1-1]:.1f}%)!")

# Slice causal lookback [t_trig1 - 6h, t_trig1) (capped to latest 14,000 contiguous requests so ./bin/submit takes ~10s)
# AND 1h gate [t_trig1, t_trig1 + 1h)!
# Also slice Shift #2 at t_trig2 = 64.0h (4h into Reasoning, verified identically once Phase 2 policy runs: 6h window has 4h of T#3!)
def slice_stream_window(stream_p, lo_h, hi_h, max_reqs=14000, warmup_ms=25_000.0):
    lo_ms = max(0.0, lo_h * HOUR_MS - warmup_ms)
    hi_ms = hi_h * HOUR_MS
    sids = set()
    rows = []
    for ln in open(stream_p):
        r = json.loads(ln)
        sid = r["session_id"]
        if "timestamp" in r and sid not in sids:
            t = r["timestamp"]
            if lo_ms <= t < hi_ms:
                sids.add(sid)
                r2 = dict(r); r2["timestamp"] = round(t - lo_ms, 1)
                rows.append(r2)
        elif sid in sids:
            r2 = dict(r)
            if "timestamp" in r2:
                if r2["timestamp"] >= hi_ms:
                    continue
                r2["timestamp"] = round(r2["timestamp"] - lo_ms, 1)
            rows.append(r2)
        if "timestamp" in r and r["timestamp"] >= hi_ms + 300_000.0 and len(rows) > 0:
            # Safe early exit once well past hi_ms
            break
    if max_reqs and len(rows) > max_reqs:
        ts_all = sorted(r["timestamp"] for r in rows if "timestamp" in r)
        cut_t = ts_all[max(0, len(ts_all) - int(max_reqs * 0.78))]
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
        return out2
    return rows


# Slice Combined Shift #1 (t_trig1) and Shift #2 (t_trig2 = 64)
t_trig2 = 64
comb_lb1_p = TR_DIR / f"comb_h{t_trig1-6}_{t_trig1}_lb.jsonl"
comb_gt1_p = TR_DIR / f"comb_h{t_trig1}_{t_trig1+1}_gate.jsonl"
comb_lb2_p = TR_DIR / f"comb_h{t_trig2-6}_{t_trig2}_lb.jsonl"
comb_gt2_p = TR_DIR / f"comb_h{t_trig2}_{t_trig2+1}_gate.jsonl"

for fp, a, b, cap in [
    (comb_lb1_p, t_trig1 - 6, t_trig1, 13000),
    (comb_gt1_p, t_trig1,     t_trig1 + 1, 15000),
    (comb_lb2_p, t_trig2 - 6, t_trig2, 14000),
    (comb_gt2_p, t_trig2,     t_trig2 + 1, 16000),
]:
    if not fp.exists():
        rs = slice_stream_window(stream_90h_p, a, b, max_reqs=cap)
        fp.write_text("\n".join(json.dumps(x, separators=(",", ":")) for x in rs) + "\n")
    print(f"  Sliced {fp.name}: {sum(1 for _ in open(fp))} reqs")

# Initialize Wave 2 (comb-trig1-r1..3) and Wave 3 (comb-trig2-r1..3) workspaces via make_run.py!
w23_specs = [
    (f"comb-trig1-r{r}", comb_lb1_p, comb_gt1_p) for r in (1, 2, 3)
] + [
    (f"comb-trig2-r{r}", comb_lb2_p, comb_gt2_p) for r in (1, 2, 3)
]


def init_comb_run(spec):
    rname, tf, hf = spec
    rdir = OUT_RUNS / rname
    if not (rdir / "submissions/000/report.json").exists():
        shutil.rmtree(rdir, ignore_errors=True)
        subprocess.run([
            str(PY), str(ROOT / "agent/make_run.py"),
            "--name", rname, "--tune", str(tf), "--heldout", str(hf),
            "--speedup", "1.0", "--blocks", str(BLOCKS),
            "--arm", "both", "--objective", "latency_guard",
            "--minutes", "30", "--max-submissions", "20",
            "--out", str(rdir)
        ], check=True, cwd=ROOT, capture_output=True)
    r0 = json.loads((rdir / "submissions/000/report.json").read_text())
    return f"{rname}: sub000 GP={r0['goodput_pct']:.1f}%, lat={r0['latency_mean_ms']/1000:.2f}s, p99={r0['ttft_p99_ms']/1000:.2f}s"


print("\n=== Initializing Wave 2 & Wave 3 Workspaces ===")
with ThreadPoolExecutor(3) as pool:
    for msg in pool.map(init_comb_run, w23_specs):
        print(" ", msg)
