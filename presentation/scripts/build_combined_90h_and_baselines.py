#!/usr/bin/env python3
"""Build the causal 90-Server-Hour (3.75-Day: 30h Chat -> 30h Coding -> 30h Reasoning) Continuous Stream
+ its disjoint [-6h, 0h) Pre-Trace Window, replay Default (LRU + FCFS) continuously across all 90 hours,
and simultaneously evaluate the 18-Cell Heuristic Grid on Chutes W_pre & Trigger #1!"""
import collections, json, shutil, subprocess, time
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
for d in (TR_DIR, EVAL_DIR):
    d.mkdir(parents=True, exist_ok=True)

BLOCKS = 12999
HOUR_MS = 3_600_000.0
GUARD = 1.10

# Print Wave 1 live status first
print("=== Wave 1 Live Status ===")
for rname in ("ch-wpre-r1", "ch-trig1-r1", "ch-trig1-r2", "ch-trig1-r3"):
    subs = sorted((ROOT / f"runs/online-7d/{rname}/submissions").glob("[0-9][0-9][0-9]/report.json"))
    done = (ROOT / f"runs/online-7d/{rname}/agent.done").exists()
    best_lat, best_gp = None, None
    if subs:
        r0 = json.loads(subs[0].read_text())
        lim = 1.10 * r0["ttft_p99_ms"]
        valids = [json.loads(s.read_text()) for s in subs if json.loads(s.read_text()).get("status") == "ok" and json.loads(s.read_text()).get("ttft_p99_ms", 1e18) <= lim]
        if valids:
            b = min(valids, key=lambda x: x["latency_mean_ms"])
            best_lat, best_gp = b["latency_mean_ms"] / 1000.0, b["goodput_pct"]
    print(f"  {rname:14s}: {len(subs)-1:2d}/20 subs | done={done} | best valid GP={best_gp}% (lat={best_lat}s)")


def make_stationary_regime(full_files, prefix, spd, target_dur_ms, base_salt, preroll_ms=180_000.0, drain_ms=10_000.0):
    hash_sids = collections.defaultdict(set)
    parsed = []
    for fi, fp in enumerate(full_files):
        sessions = collections.OrderedDict()
        t1_vals = []
        for line in open(fp):
            r = json.loads(line)
            if r["input_length"] + r["output_length"] > 32768:
                continue
            osid = f"{fi}_{r['session_id']}"
            for h in r["hash_ids"]:
                if len(hash_sids[h]) < 2:
                    hash_sids[h].add(osid)
            if r["session_id"] not in sessions:
                if "timestamp" not in r:
                    continue
                sessions[r["session_id"]] = []
                t1_vals.append(r["timestamp"] / spd)
            sessions[r["session_id"]].append(r)
        t1_sorted = sorted(t1_vals)
        t_min = t1_sorted[0]
        t_span = (t1_sorted[-1] - t_min) + 1000.0
        parsed.append((fi, sessions, t_min, t_span))

    shared_hashes = {h for h, ss in hash_sids.items() if len(ss) >= 2}
    hard_end = preroll_ms + target_dur_ms - drain_ms

    out = []
    cursor = 0.0
    tile_idx = 0
    while cursor < hard_end:
        fi, sessions, t_min, t_span = parsed[tile_idx % len(parsed)]
        copy_num = tile_idx // len(parsed)
        priv_salt = base_salt + copy_num * 2_000_000
        for orig_sid, turns in sessions.items():
            t0 = (turns[0]["timestamp"] / spd - t_min) + cursor
            if t0 < cursor or t0 >= min(cursor + t_span, hard_end):
                continue
            sid = f"{prefix}_t{tile_idx}_{orig_sid}"
            est_t = t0
            emitted_in_window = False
            for idx, r in enumerate(turns):
                if idx > 0:
                    if "timestamp" in r:
                        est_t = (r["timestamp"] / spd - t_min) + cursor
                    else:
                        est_t += (r.get("delay", 0.0) / spd) + 2500.0
                if est_t >= hard_end:
                    break
                if est_t < preroll_ms:
                    continue
                r2 = dict(r)
                r2["session_id"] = sid
                r2["hash_ids"] = [(h + base_salt) if h in shared_hashes else (h + priv_salt) for h in r["hash_ids"]]
                if not emitted_in_window:
                    r2["timestamp"] = round(est_t - preroll_ms, 1)
                    r2.pop("delay", None)
                    emitted_in_window = True
                else:
                    if "timestamp" in r2:
                        r2["timestamp"] = round(est_t - preroll_ms, 1)
                    if "delay" in r2:
                        r2["delay"] = round(r2["delay"] / spd, 1)
                out.append(r2)
        cursor += t_span
        tile_idx += 1
    return out


def offset_rows(rows, offset_ms):
    out = []
    for r in rows:
        r2 = dict(r)
        if "timestamp" in r2:
            r2["timestamp"] = round(r2["timestamp"] + offset_ms, 1)
        out.append(r2)
    return out


def cap_tail_contiguous(rows, max_reqs=16000):
    """If a 6h lookback has > max_reqs requests, keep the latest contiguous sub-window of ~max_reqs requests
    preserving full multi-turn sessions so ./bin/submit finishes in ~6-12s inside a 1-hour agent budget."""
    if len(rows) <= max_reqs:
        return rows
    # Find timestamp cutoff for latest max_reqs
    ts_all = sorted(r["timestamp"] for r in rows if "timestamp" in r)
    cut_t = ts_all[max(0, len(ts_all) - int(max_reqs * 0.75))]
    sids = set()
    out = []
    for r in rows:
        r2 = dict(r)
        sid = r2["session_id"]
        if "timestamp" in r2 and sid not in sids:
            if r2["timestamp"] >= cut_t:
                sids.add(sid)
                r2["timestamp"] = round(r2["timestamp"] - cut_t, 1)
                out.append(r2)
        elif sid in sids:
            if "timestamp" in r2:
                r2["timestamp"] = round(r2["timestamp"] - cut_t, 1)
            out.append(r2)
    return out


# 1. Build Combined 90-Hour (3.75-Day: 30h Chat -> 30h Coding -> 30h Reasoning) Continuous Stream
#    + Disjoint [-6h, 0h) Pre-Trace Window (from unicache-t1.train.jsonl at spd=0.370)!
REG_HRS = 30
REG_MS = REG_HRS * HOUR_MS
stream_90h_p = TR_DIR / "stream_90h_3reg.jsonl"
comb_wpre_p = TR_DIR / "comb_wpre_6h_cap.jsonl"

if not stream_90h_p.exists():
    t0 = time.time()
    wpre_full = make_stationary_regime([ROOT / "traces/unicache-t1.train.jsonl"], "wpret1", spd=0.370, target_dur_ms=6 * HOUR_MS, base_salt=900_000_000)
    wpre_cap = cap_tail_contiguous(wpre_full, 15000)
    comb_wpre_p.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in wpre_cap) + "\n")

    # Note: Use shared base_salt=100_000_000 between wpre and Phase 1 shared system-prompt hashes?
    # Wait: unicache-t1.train and unicache-t1.heldout are separate sessions with same shared system prompts,
    # and the policy only inspects block reuse / session / token lengths, NEVER raw hash integer values!
    p1 = make_stationary_regime([ROOT / "traces/unicache-t1.heldout.jsonl"], "p1t1", spd=0.370, target_dur_ms=REG_MS, base_salt=100_000_000)
    p2 = make_stationary_regime([ROOT / "traces/bc.heldout.jsonl"],          "p2bc", spd=0.128, target_dur_ms=REG_MS, base_salt=300_000_000)
    p3 = make_stationary_regime([ROOT / "traces/unicache-t3.heldout.w420.jsonl"], "p3t3", spd=1.165, target_dur_ms=REG_MS, base_salt=500_000_000)

    all_rows = p1 + offset_rows(p2, REG_MS) + offset_rows(p3, 2 * REG_MS)
    with open(stream_90h_p, "w") as f:
        for r in all_rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"Built stream_90h_3reg.jsonl in {time.time()-t0:.1f}s: total={len(all_rows):,} reqs (P1={len(p1):,}, P2={len(p2):,}, P3={len(p3):,}); comb_wpre_cap={len(wpre_cap):,}")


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


# 2. Replay Default (LRU + FCFS) continuously across all 90 hours in fast native Rust!
od_comb_def = EVAL_DIR / "comb_90h_default"
if not (od_comb_def / "hours.json").exists():
    t0 = time.time()
    od_comb_def.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(PY), str(ROOT / "scripts/run_replay.py"),
                    "--trace", str(stream_90h_p), "--blocks", str(BLOCKS), "--speedup", "1.0",
                    "--timing-model", str(TIMING), "--policy", "native",
                    "--keep-requests", "--out", str(od_comb_def)], check=True, capture_output=True)
    hrs = hours_of(od_comb_def / "requests.jsonl", 90)
    (od_comb_def / "hours.json").write_text(json.dumps(hrs, indent=1))
    for fn in ("requests.jsonl", "prediction.json", "execution-events.jsonl", "trace.servable.jsonl"):
        (od_comb_def / fn).unlink(missing_ok=True)
    print(f"Finished 90h Default (LRU+FCFS) continuous replay in {time.time()-t0:.1f}s!")

h_comb_def = json.loads((od_comb_def / "hours.json").read_text())
for phase, a, b in [("Phase 1 Chat (h0-29)", 0, 30), ("Phase 2 Coding (h30-59)", 30, 60), ("Phase 3 Reasoning (h60-89)", 60, 90)]:
    g = sum(h_comb_def[str(h)]["good"] for h in range(a, b))
    n = sum(h_comb_def[str(h)]["n"] for h in range(a, b))
    print(f"  {phase:28s}: Default LRU GP = {100*g/max(1,n):5.1f}% ({n:,} reqs)")
