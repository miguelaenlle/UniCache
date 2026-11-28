"""Replay an agent trace's tune and eval splits with a few baseline policies (no agent).

Usage: python scripts/paper_repro/split_check.py <splits dir with tune.yaml/eval.yaml> <out> <policy...>
       [--load k] plus the run_table5.py engine flags (--model, --block-size, --blocks, --timing,
       --system, --max-num-seqs). Prints mean QTTFT and minutes whose arrivals waited > 0.5 s on average.
"""
import argparse, csv, json, math, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper_qttft"))
from run_table5 import simulate, latest_result  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("splits"); p.add_argument("out"); p.add_argument("policies", nargs="+")
p.add_argument("--load", type=float, default=1.0)
p.add_argument("--model", default="models/Llama-3.2-3B-Instruct")
p.add_argument("--block-size", type=int, default=8)
p.add_argument("--blocks", type=int, default=66355)
p.add_argument("--timing", default="aic"); p.add_argument("--system", default="a100_sxm")
p.add_argument("--calibration", default=None)
p.add_argument("--max-num-seqs", type=int, default=256)
p.add_argument("--jobs", type=int, default=4)
a = p.parse_args()
out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
cfgs = {}
for split in ("tune", "eval"):
    c = yaml.safe_load((Path(a.splits) / f"{split}.yaml").read_text())
    for t in c["tasks"]:
        t["frozen_arrivals"] = {k: v / a.load for k, v in t["frozen_arrivals"].items()}
        if a.load != 1.0 and float(t.get("sigma") or 0) > 0:
            t["mu"] = float(t["mu"]) - math.log(a.load)
    cfgs[split] = out / f"{split}.yaml"; cfgs[split].write_text(yaml.safe_dump(c))
jobs = [(pol, s) for pol in a.policies for s in cfgs]
with ThreadPoolExecutor(a.jobs) as pool:
    list(pool.map(lambda j: simulate(j[0], cfgs[j[1]], out / j[1] / j[0], a), jobs))
print("| Policy | Split | Mean QTTFT (s) | p90 (s) | Minutes queued (1-min buckets, mean QTTFT > 0.5 s) |")
print("|---|---|---:|---:|---:|")
for pol, s in jobs:
    r = latest_result(out / s / pol)
    lat = json.loads((r / "latency_summary.json").read_text())
    rows = [(float(x["arrival_s"]), float(x["ttft_s"]), float(x["e2e_s"]))
            for x in csv.DictReader(open(r / "latency_requests.csv"))]
    buckets = {}
    for a0, q, _ in rows:
        buckets.setdefault(int(a0 // 60), []).append(q)
    busy = sum(1 for v in buckets.values() if sum(v) / len(v) > 0.5)
    print(f"| {pol} | {s} | {lat['ttft_s']['mean']:.3f} | {lat['ttft_s']['p90']:.3f} | {busy} |")
