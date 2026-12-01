"""Replay one converted window at several loads and policies (simulator only).

Load k divides every recorded arrival time by k, so the same requests arrive k times faster.
Finished cells are skipped. Results: <out>/x<load>/<POLICY>/ and <out>/sweep.csv.

Usage: python sweep_window.py <window dir with tasks_config.yaml> <out dir> --loads 1 2 4 --policies LRU
       [--jobs 3] plus the run_table5.py engine flags (--model, --block-size, --blocks, --timing,
       --system, --max-num-seqs).
"""
import argparse, csv, json, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_qttft"))
from run_table5 import simulate, latest_result  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("window"); p.add_argument("out")
p.add_argument("--loads", type=float, nargs="+", default=[1.0])
p.add_argument("--policies", nargs="+", default=["LRU"])
p.add_argument("--model", default="models/Llama-3.2-3B-Instruct")
p.add_argument("--block-size", type=int, default=8)
p.add_argument("--blocks", type=int, default=66355)
p.add_argument("--timing", default="aic"); p.add_argument("--system", default="a100_sxm")
p.add_argument("--calibration", default=None)
p.add_argument("--max-num-seqs", type=int, default=32)
p.add_argument("--jobs", type=int, default=3)
a = p.parse_args()
out = Path(a.out).resolve()
base = yaml.safe_load((Path(a.window) / "tasks_config.yaml").read_text())


def done(d):
    return any((x / "latency_summary.json").is_file() for x in d.glob("*/") if (x / "summary.json").is_file())


def cell(job):
    load, pol = job
    d = out / f"x{load:g}" / pol
    if pol == "OPT":
        # Belady on hit ratio: seeded with the no-cache run's future-use map, then refined to a
        # fixed point (scripts/paper_qttft/refine_opt.py), because hits change the prefill order.
        refined = out / f"x{load:g}" / "OPT-refined"
        if not done(refined):
            none = cell((load, "NONE")) and latest_result(out / f"x{load:g}" / "NONE")
            if not done(d):
                simulate("OPT", out / f"x{load:g}" / "NONE" / "tasks_config.yaml", d, a, none / "use_map.json")
            subprocess.run([sys.executable, str(Path(__file__).resolve().parents[1] / "paper_qttft/refine_opt.py"),
                            "--opt-dir", str(d), "--iterations", "4"], check=True, stdout=subprocess.DEVNULL)
        d = refined
    elif not done(d):
        cfg = {"tasks": [dict(t, frozen_arrivals={k: v / load for k, v in t["frozen_arrivals"].items()}) for t in base["tasks"]]}
        d.mkdir(parents=True, exist_ok=True)
        (d / "tasks_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        t0 = time.time()
        simulate(pol, d / "tasks_config.yaml", d, a)
        (d / "wall_s.txt").write_text(f"{time.time() - t0:.0f}")
    r = latest_result(d)
    lat = json.loads((r / "latency_summary.json").read_text())
    hit = json.loads((r / "summary.json").read_text()).get("hit_rate_summary", {"global_hit_rate": 0.0})
    span = max(base["tasks"][0]["frozen_arrivals"].values()) / load
    wall = (d / "wall_s.txt").read_text() if (d / "wall_s.txt").is_file() else ""
    return dict(window=Path(a.window).name, load=load, policy=pol, requests=lat["completed_requests"],
                arrival_span_s=round(span, 1), rps=round(lat["completed_requests"] / span, 3),
                qttft_mean_s=round(lat["ttft_s"]["mean"], 4), qttft_p50_s=round(lat["ttft_s"].get("p50", float("nan")), 4),
                qttft_p90_s=round(lat["ttft_s"]["p90"], 4), hit_ratio=round(hit["global_hit_rate"], 4), replay_wall_s=wall)


jobs = [(l, pol) for l in a.loads for pol in a.policies]
with ThreadPoolExecutor(a.jobs) as pool:
    rows = list(pool.map(cell, jobs))
with open(out / "sweep.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
for r in rows:
    print(" | ".join(f"{k}={v}" for k, v in r.items()))
