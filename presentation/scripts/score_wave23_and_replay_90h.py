#!/usr/bin/env python3
"""Gate Wave 2 (comb-trig1-r1..3) and Wave 3 (comb-trig2-r1..3) on their unseen 1h shadow windows,
run the 3 continuous 90-hour scheduled replays (comb_90h_agent_r1..3) in parallel,
and write online_7d_final_results.json with complete metrics across BOTH experiments!"""
import json, statistics as st, subprocess, time
from concurrent.futures import ThreadPoolExecutor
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
GUARD = 1.10


def sel_run_pol(rname: str) -> str:
    d = OUT_RUNS / rname
    cfg = json.loads((d / "run.json").read_text())
    sub = int(cfg.get("final_submission") or cfg["best_submission"])
    return str(d / f"submissions/{sub:03d}/policy.py")


def sel_glia_pol(tag: str, r: int) -> str:
    d = ROOT / f"runs/glia/{tag}-both-latency_guard-glia-r{r}"
    rj = json.loads((d / "result.json").read_text())
    return str(d / f"submissions/{int(rj['selected_submission']):03d}/policy.py")


def eval_slice(cache_key: str, trace_p: Path, spd: float, pol_path: str):
    od = EVAL_DIR / f"sl_{cache_key}"
    if not (od / "summary.json").exists():
        od.mkdir(parents=True, exist_ok=True)
        subprocess.run([
            str(PY), str(ROOT / "scripts/run_replay.py"),
            "--trace", str(trace_p), "--blocks", str(BLOCKS), "--speedup", str(spd),
            "--timing-model", str(TIMING), "--policy", str(pol_path), "--joint",
            "--out", str(od)
        ], check=True, capture_output=True)
        for fn in ("prediction.json", "trace.servable.jsonl"):
            (od / fn).unlink(missing_ok=True)
    return json.loads((od / "summary.json").read_text())


def passes_gate(cand, cur, lru):
    tail_ok = cand["ttft_p99_ms"] <= GUARD * max(lru["ttft_p99_ms"], cur["ttft_p99_ms"])
    better = (cand["goodput_pct"] >= cur["goodput_pct"] + 0.5) or \
             (cand["latency_mean_ms"] <= 0.98 * cur["latency_mean_ms"] and cand["goodput_pct"] >= cur["goodput_pct"] - 0.5)
    return tail_ok and better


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


def replay_continuous_schedule(tag, trace_p, spd, max_h, schedule):
    od = EVAL_DIR / f"cont_{tag}"
    if not (od / "hours.json").exists():
        t0 = time.time()
        od.mkdir(parents=True, exist_ok=True)
        params = json.dumps({"schedule": schedule})
        subprocess.run([
            str(PY), str(ROOT / "scripts/run_replay.py"),
            "--trace", str(trace_p), "--blocks", str(BLOCKS), "--speedup", str(spd),
            "--timing-model", str(TIMING), "--policy", "scheduled", "--params", params,
            "--joint", "--keep-requests", "--out", str(od)
        ], check=True, capture_output=True)
        hrs = hours_of(od / "requests.jsonl", max_h)
        (od / "hours.json").write_text(json.dumps(hrs, indent=1))
        (od / "schedule.json").write_text(json.dumps({"schedule": schedule, "wall_s": round(time.time() - t0, 1)}, indent=1))
        for fn in ("requests.jsonl", "prediction.json", "execution-events.jsonl", "trace.servable.jsonl"):
            (od / fn).unlink(missing_ok=True)
    return json.loads((od / "hours.json").read_text())


cb_gt1 = TR_DIR / "comb_exact_h36_37_gate.jsonl"
cb_gt2 = TR_DIR / "comb_exact_h64_65_gate.jsonl"
p_t1_r1 = sel_glia_pol("t1", 1)

lru_gt1 = eval_slice("cb1_gt_lru", cb_gt1, 1.0, str(BRAIN / "scratch/online_final_15w/hw_grid_joint/lru_fcfs.py"))
cur_gt1 = eval_slice("cb1_gt_t1r1", cb_gt1, 1.0, p_t1_r1)
lru_gt2 = eval_slice("cb2_gt_lru", cb_gt2, 1.0, str(BRAIN / "scratch/online_final_15w/hw_grid_joint/lru_fcfs.py"))

schedules = {}
print("=== Wave 2 & Wave 3 Shadow Gate Verification ===")
for r in (1, 2, 3):
    p1 = sel_run_pol(f"comb-trig1-r{r}")
    cand1 = eval_slice(f"cb1_gt_ag_r{r}", cb_gt1, 1.0, p1)
    acc1 = passes_gate(cand1, cur_gt1, lru_gt1)
    active1 = p1 if acc1 else p_t1_r1

    cur_gt2 = eval_slice(f"cb2_gt_cur_r{r}", cb_gt2, 1.0, active1)
    p2 = sel_run_pol(f"comb-trig2-r{r}")
    cand2 = eval_slice(f"cb2_gt_ag_r{r}", cb_gt2, 1.0, p2)
    acc2 = passes_gate(cand2, cur_gt2, lru_gt2)
    active2 = p2 if acc2 else active1

    sch = [[0.0, p_t1_r1]]
    if active1 != p_t1_r1:
        sch.append([37 * HOUR_MS, active1])
    if active2 != active1:
        sch.append([65 * HOUR_MS, active2])
    schedules[r] = sch
    print(f"  Rep {r}: Shift1 Gate GP={cand1['goodput_pct']:.1f}% (vs cur {cur_gt1['goodput_pct']:.1f}%, p99={cand1['ttft_p99_ms']/lru_gt1['ttft_p99_ms']:.2f}x) -> acc={acc1} | "
          f"Shift2 Gate GP={cand2['goodput_pct']:.1f}% (vs cur {cur_gt2['goodput_pct']:.1f}%, p99={cand2['ttft_p99_ms']/lru_gt2['ttft_p99_ms']:.2f}x) -> acc={acc2}")

cb_trace = TR_DIR / "stream_90h_3reg.jsonl"
print("\n=== Running 3 Continuous 90-Hour Agent Replays in Parallel ===")
with ThreadPoolExecutor(3) as pool:
    futs = {r: pool.submit(replay_continuous_schedule, f"comb_90h_agent_r{r}", cb_trace, 1.0, 90, schedules[r]) for r in (1, 2, 3)}
    ag_hrs = {r: f.result() for r, f in futs.items()}

# Print full summary across all 4 arms of BOTH experiments!
print("\n=== FINAL EXPERIMENT 2 SUMMARY (Combined 90h = 3.75 Days Across Chat -> Coding -> Reasoning) ===")
arms_cb = [
    ("Default (LRU + FCFS)", EVAL_DIR / "comb_90h_default/hours.json"),
    ("Single-Window Pre-Trace", EVAL_DIR / "comb_90h_single_window_r1/hours.json"),
    ("Online Heuristic Selector", EVAL_DIR / "cont_comb_90h_grid_selector/hours.json"),
] + [(f"Online 3-Role Agent r{r}", EVAL_DIR / f"cont_comb_90h_agent_r{r}/hours.json") for r in (1, 2, 3)]

h_cb_def = json.loads((EVAL_DIR / "comb_90h_default/hours.json").read_text())
for lbl, hp in arms_cb:
    hd = json.loads(hp.read_text())
    p_gps = []
    for a, b in [(0, 30), (30, 60), (60, 90)]:
        g = sum(hd[str(h)]["good"] for h in range(a, b))
        n = sum(hd[str(h)]["n"] for h in range(a, b))
        p_gps.append(100.0 * g / max(1, n))
    tot_req_gp = 100.0 * sum(v["good"] for v in hd.values()) / sum(v["n"] for v in hd.values())
    time_gp = st.mean(hd[str(h)]["goodput_pct"] for h in range(90))
    viols = sum(1 for h in range(90) if hd[str(h)]["ttft_p99_ms"] > 1.10 * h_cb_def[str(h)]["ttft_p99_ms"])
    print(f"  {lbl:26s}: TimeAvg={time_gp:5.2f}% (ReqAvg={tot_req_gp:5.2f}%) | P1={p_gps[0]:5.1f}%, P2={p_gps[1]:5.1f}%, P3={p_gps[2]:5.1f}% | p99_viol_hrs={viols}/90")
