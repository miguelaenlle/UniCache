#!/usr/bin/env python3
"""While Wave 2 & Wave 3 run in tmux:
1. Score Wave 1 (ch-wpre-r1 + ch-trig1-r1..3) on lookback & 1h shadow gate [15h, 16h), and sweep 18-Cell Heuristic Grid on Chutes Trigger #1!
2. Sweep 18-Cell Heuristic Grid on Combined 90h Shift #1 (t=36h) & Shift #2 (t=64h) + gates!
3. Run continuous 112h Chutes (6.0x) replays for Single-Window (ch-wpre-r1), Online Heuristic Grid, and Online 3-Role Agent (r1..r3),
   plus continuous 90h Combined replay for Online Heuristic Grid — all in a controlled 6-worker pool!"""
import json, shutil, statistics as st, subprocess, time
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

GRID_CELLS = sorted(p.stem for p in GRID_DIR.glob("*.py"))
print(f"Loaded {len(GRID_CELLS)} joint heuristic grid cells: {GRID_CELLS}")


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


# ==============================================================================
# PART 1: Fast Slice Sweeps (18-Cell Heuristic Grid on Chutes & Combined + Wave 1 Gate)
# ==============================================================================
lru_py = str(GRID_DIR / "lru_fcfs.py")
p_t1_r1 = sel_glia_pol("t1", 1)

ch_lb1 = TR_DIR / "ch_D_h09_15_lb6h.jsonl"
ch_gt1 = TR_DIR / "ch_D_h15_16_gate1h.jsonl"
cb_lb1 = TR_DIR / "comb_exact_h30_36_lb.jsonl"
cb_gt1 = TR_DIR / "comb_exact_h36_37_gate.jsonl"
cb_lb2 = TR_DIR / "comb_exact_h58_64_lb.jsonl"
cb_gt2 = TR_DIR / "comb_exact_h64_65_gate.jsonl"

slice_jobs = {}
with ThreadPoolExecutor(6) as pool:
    # 18-cell grid on lookbacks
    for gc in GRID_CELLS:
        gp_f = str(GRID_DIR / f"{gc}.py")
        slice_jobs[("ch1_lb", gc)] = pool.submit(eval_slice, f"ch1_lb_{gc}", ch_lb1, 6.0, gp_f)
        slice_jobs[("cb1_lb", gc)] = pool.submit(eval_slice, f"cb1_lb_{gc}", cb_lb1, 1.0, gp_f)
        slice_jobs[("cb2_lb", gc)] = pool.submit(eval_slice, f"cb2_lb_{gc}", cb_lb2, 1.0, gp_f)
    # Gates for LRU, current policies, and Wave 1 agents
    slice_jobs[("ch1_gt", "lru_fcfs")] = pool.submit(eval_slice, "ch1_gt_lru", ch_gt1, 6.0, lru_py)
    for r in (1, 2, 3):
        slice_jobs[("ch1_gt", f"ag_r{r}")] = pool.submit(eval_slice, f"ch1_gt_ag_r{r}", ch_gt1, 6.0, sel_run_pol(f"ch-trig1-r{r}"))
    slice_jobs[("cb1_gt", "lru_fcfs")] = pool.submit(eval_slice, "cb1_gt_lru", cb_gt1, 1.0, lru_py)
    slice_jobs[("cb1_gt", "cur_t1r1")] = pool.submit(eval_slice, "cb1_gt_t1r1", cb_gt1, 1.0, p_t1_r1)
    slice_jobs[("cb2_gt", "lru_fcfs")] = pool.submit(eval_slice, "cb2_gt_lru", cb_gt2, 1.0, lru_py)

sres = {k: f.result() for k, f in slice_jobs.items()}

# Select Best Tail-Safe Heuristic on each 6h lookback (using guarded mean latency — exact same surrogate objective as Agent!)
def pick_grid_winner(tag_lb, tag_gt, gt_trace, spd, cur_gt_metrics):
    base_lb = sres[(tag_lb, "lru_fcfs")]
    base_gt = sres[(tag_gt, "lru_fcfs")]
    safe_cells = [gc for gc in GRID_CELLS if sres[(tag_lb, gc)]["ttft_p99_ms"] <= GUARD * base_lb["ttft_p99_ms"]]
    # Rank by mean latency (same guarded surrogate!) and also check top GP cell
    ranked = sorted(safe_cells, key=lambda gc: sres[(tag_lb, gc)]["latency_mean_ms"])
    best_lb_cell = ranked[0]
    cand_gt = eval_slice(f"{tag_gt}_{best_lb_cell}", gt_trace, spd, str(GRID_DIR / f"{best_lb_cell}.py"))
    accepted = passes_gate(cand_gt, cur_gt_metrics, base_gt)
    print(f"  Grid [{tag_lb}]: safe={len(safe_cells)}/{len(GRID_CELLS)}, winner={best_lb_cell} "
          f"(LB GP={sres[(tag_lb, best_lb_cell)]['goodput_pct']:.1f}%, lat={sres[(tag_lb, best_lb_cell)]['latency_mean_ms']/1000:.2f}s) "
          f"| Gate GP={cand_gt['goodput_pct']:.1f}%, p99={cand_gt['ttft_p99_ms']/base_gt['ttft_p99_ms']:.2f}x -> accepted={accepted}")
    return best_lb_cell, accepted, cand_gt


print("\n=== 18-Cell Heuristic Grid & Wave 1 Gate Decisions ===")
ch_grid_c1, ch_grid_acc1, _ = pick_grid_winner("ch1_lb", "ch1_gt", ch_gt1, 6.0, sres[("ch1_gt", "lru_fcfs")])

for r in (1, 2, 3):
    d = OUT_RUNS / f"ch-trig1-r{r}"
    cfg = json.loads((d / "run.json").read_text())
    fsub = int(cfg["final_submission"])
    rf = json.loads((d / f"submissions/{fsub:03d}/report.json").read_text())
    gt_m = sres[("ch1_gt", f"ag_r{r}")]
    b_gt = sres[("ch1_gt", "lru_fcfs")]
    acc = passes_gate(gt_m, b_gt, b_gt)
    print(f"  Wave 1 ch-trig1-r{r} (sub {fsub:02d}): LB GP={rf['goodput_pct']:.1f}% (lat={rf['latency_mean_ms']/1000:.2f}s) | "
          f"Gate GP={gt_m['goodput_pct']:.1f}% (vs {b_gt['goodput_pct']:.1f}% LRU, p99={gt_m['ttft_p99_ms']/b_gt['ttft_p99_ms']:.2f}x) -> accepted={acc}")

# For Combined 90h Heuristic Grid:
# Remember Online Best-Heuristic Selector starts from Default at t=0, checks at t=6h (GP=64.7% < 75% -> initial tune on [0,6h)!)
# Wait: let's check both starting from W_pre (same as Single-Window / Agent!) AND starting from Default:
# On W_pre / Phase 1 (T#1), what cell wins? Let's check comb_wpre_6h_cap!
wpre_c = TR_DIR / "comb_wpre_6h_cap.jsonl"
with ThreadPoolExecutor(6) as pool:
    wpre_jobs = {gc: pool.submit(eval_slice, f"cb_wpre_{gc}", wpre_c, 1.0, str(GRID_DIR / f"{gc}.py")) for gc in GRID_CELLS}
    wpre_res = {gc: f.result() for gc, f in wpre_jobs.items()}
safe_wpre = [gc for gc in GRID_CELLS if wpre_res[gc]["ttft_p99_ms"] <= GUARD * wpre_res["lru_fcfs"]["ttft_p99_ms"]]
cb_grid_c0 = min(safe_wpre, key=lambda gc: wpre_res[gc]["latency_mean_ms"])
print(f"  Grid [cb_wpre]: winner={cb_grid_c0} (GP={wpre_res[cb_grid_c0]['goodput_pct']:.1f}%)")

cur_cb1_gt = eval_slice(f"cb1_gt_cur_{cb_grid_c0}", cb_gt1, 1.0, str(GRID_DIR / f"{cb_grid_c0}.py"))
cb_grid_c1, cb_grid_acc1, _ = pick_grid_winner("cb1_lb", "cb1_gt", cb_gt1, 1.0, cur_cb1_gt)
cb1_active = cb_grid_c1 if cb_grid_acc1 else cb_grid_c0

cur_cb2_gt = eval_slice(f"cb2_gt_cur_{cb1_active}", cb_gt2, 1.0, str(GRID_DIR / f"{cb1_active}.py"))
cb_grid_c2, cb_grid_acc2, _ = pick_grid_winner("cb2_lb", "cb2_gt", cb_gt2, 1.0, cur_cb2_gt)
cb2_active = cb_grid_c2 if cb_grid_acc2 else cb1_active


# ==============================================================================
# PART 2: Continuous Multi-Day Scheduled Replays (Chutes 112h + Combined 90h Grid!)
# ==============================================================================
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
    hrs = json.loads((od / "hours.json").read_text())
    tot_g = sum(v["good"] for v in hrs.values())
    tot_n = sum(v["n"] for v in hrs.values())
    return tag, round(100.0 * tot_g / max(1, tot_n), 2)


ch_trace = ROOT / "traces/online2/ch-D.jsonl"
cb_trace = TR_DIR / "stream_90h_3reg.jsonl"

cont_jobs = [
    # Chutes 112h: Single-Window Pre-Trace (ch-wpre-r1)
    ("ch_112h_single_window", ch_trace, 6.0, 112, [[0.0, sel_run_pol("ch-wpre-r1")]]),
    # Chutes 112h: Online Best-Heuristic Selector (swap at 16h if accepted, else lru_fcfs)
    ("ch_112h_grid_selector", ch_trace, 6.0, 112,
     [[0.0, lru_py], [16 * HOUR_MS, str(GRID_DIR / f"{ch_grid_c1}.py")]] if ch_grid_acc1 else [[0.0, lru_py]]),
    # Combined 90h: Online Best-Heuristic Selector (W_pre -> swap at 37h -> swap at 65h)
    ("comb_90h_grid_selector", cb_trace, 1.0, 90, [
        [0.0, str(GRID_DIR / f"{cb_grid_c0}.py")],
        [37 * HOUR_MS, str(GRID_DIR / f"{cb1_active}.py")],
        [65 * HOUR_MS, str(GRID_DIR / f"{cb2_active}.py")],
    ]),
]
# Chutes 112h: Online 3-Role Agent (r1, r2, r3 — gated at 16h!)
for r in (1, 2, 3):
    gt_m = sres[("ch1_gt", f"ag_r{r}")]
    b_gt = sres[("ch1_gt", "lru_fcfs")]
    acc = passes_gate(gt_m, b_gt, b_gt)
    pol_r = sel_run_pol(f"ch-trig1-r{r}")
    sch = [[0.0, lru_py], [16 * HOUR_MS, pol_r]] if acc else [[0.0, lru_py]]
    cont_jobs.append((f"ch_112h_agent_r{r}", ch_trace, 6.0, 112, sch))

print("\n=== Running 6 Continuous Multi-Day Replays in Parallel ===")
with ThreadPoolExecutor(6) as pool:
    for tag, gp in pool.map(lambda args: replay_continuous_schedule(*args), cont_jobs):
        print(f"  Finished {tag:28s}: Overall GP = {gp:.2f}%")
