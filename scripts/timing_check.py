#!/usr/bin/env python3
"""Compare timing-model versions against every GPU replay, at the nominal arrival rate.

  timing_check.py --models v4 v6 [--out results/timing-check.md]

For each GPU job: LRU's goodput and mean latency on the GPU and under each model
(over the requests that completed in every run of the job, on all sides), and each
policy's gain over LRU. Simulator replays are cached in runs/timing-check/<model>/.
"""
import argparse
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import stage3_table as st

ROOT = st.ROOT


def sim(meta, model, local, sim_policy, name, is_opaque):
    blocks = int(meta["blocks"])
    out = ROOT / "runs/timing-check" / model / f"{meta['trace'].replace('.jsonl', '')}-x{meta['speedup']}-{sim_policy}-b{blocks}"
    if not (out / "requests.jsonl").exists():
        subprocess.run([str(st.PY), str(ROOT / "scripts/run_replay.py"), "--trace", str(local), "--policy", sim_policy,
                        "--blocks", str(blocks - 1), "--speedup", str(meta["speedup"]),
                        "--timing-model", str(ROOT / f"models/gh200-qwen3-32b-fp8-{model}.json"),
                        "--out", str(out), "--keep-requests"], check=True, capture_output=True)
    return st.load(out / "requests.jsonl", name, is_opaque)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["v4", "v6"])
    ap.add_argument("--out", type=Path, default=ROOT / "results/timing-check.md")
    args = ap.parse_args()
    groups = defaultdict(list)
    for run_json in sorted((ROOT / "runs/gpu").glob("replay-*/run.json")):
        meta = json.loads(run_json.read_text())
        req = run_json.parent / "requests.jsonl"
        if not req.exists() or not str(meta.get("blocks") or "").isdigit():
            continue
        name, window, local, is_opaque = st.describe(meta["trace"])
        policy = meta["policy"]
        sim_policy = "lru" if policy == "native" else policy
        first_hook = meta.get("hook") != "kv_hook2" and policy not in ("lru", "native")
        job = str(meta["job"])
        run = {"job": job, "order": meta.get("order", 0), "node": meta.get("node", "?"), "policy": policy,
               "first_hook": first_hook, "gpu": st.load(req, name, is_opaque),
               "sim": {m: sim(meta, m, local, sim_policy, name, is_opaque) for m in args.models}}
        groups[(window.replace("unicache-", "").replace(".jsonl", ""), int(meta["blocks"]), meta["speedup"], job.split("-")[0])].append(run)

    level, gain = [], []
    err_level = {m: [] for m in args.models}
    err_gain = {m: [] for m in args.models}
    for (window, blocks, speedup, job), runs in sorted(groups.items()):
        keys = None
        for r in runs:
            common = set(r["gpu"])
            for m in args.models:
                common &= set(r["sim"][m])
            keys = common if keys is None else keys & common
        if not keys:
            continue
        runs.sort(key=lambda r: (r["order"], r["job"]))
        lrus = [r for r in runs if r["policy"] in ("lru", "native")]
        if not lrus:
            continue
        g = [st.stats(r["gpu"], keys) for r in lrus]
        gb = {k: sum(x[k] for x in g) / len(g) for k in ("goodput", "ttft", "e2e")}
        sb = {m: st.stats(lrus[0]["sim"][m], keys) for m in args.models}
        where = f"{window}, {blocks:,} blocks, {speedup}x | {job} | {runs[0]['node']}"
        level.append(f"| {where} | {gb['goodput']:.1f}% | " + " | ".join(f"{sb[m]['goodput']:.1f}%" for m in args.models) +
                     f" | {gb['ttft']:.0f} | " + " | ".join(f"{sb[m]['ttft']:.0f}" for m in args.models) +
                     f" | {gb['e2e'] / 1e3:.1f} | " + " | ".join(f"{sb[m]['e2e'] / 1e3:.1f}" for m in args.models) + " |")
        for m in args.models:
            err_level[m].append(abs(sb[m]["goodput"] - gb["goodput"]))
        for r in runs:
            if r in lrus or r["first_hook"] and r["policy"] == "agent_t2_multi_a":
                continue  # that first-hook run measured the hook bug, not the simulator
            gp = st.stats(r["gpu"], keys)
            row = f"| {where} | {r['policy']} | {gp['goodput'] - gb['goodput']:+.1f}"
            for m in args.models:
                sp = st.stats(r["sim"][m], keys)
                row += f" | {sp['goodput'] - sb[m]['goodput']:+.1f}"
                err_gain[m].append(abs((sp["goodput"] - sb[m]["goodput"]) - (gp["goodput"] - gb["goodput"])))
            row += f" | {100 * (gp['e2e'] / gb['e2e'] - 1):+.1f}%"
            for m in args.models:
                sp = st.stats(r["sim"][m], keys)
                row += f" | {100 * (sp['e2e'] / sb[m]['e2e'] - 1):+.1f}%"
            gain.append(row + " |")

    ms = args.models
    lines = ["# Timing-model versions against the GPU, at the nominal arrival rate", "",
             "LRU levels (first LRU run of each job in the simulator; mean of the job's LRU runs on the GPU).", "",
             "| Window | Job | Node | Goodput GPU | " + " | ".join(ms) + " | Mean first-token ms GPU | " + " | ".join(ms) +
             " | Mean latency s GPU | " + " | ".join(ms) + " |",
             "|---|---|---|" + "---:|" * (3 + 3 * len(ms)), *level, "",
             "Gain over LRU.", "",
             "| Window | Job | Node | Policy | Goodput gain GPU | " + " | ".join(ms) + " | Mean latency change GPU | " + " | ".join(ms) + " |",
             "|---|---|---|---|" + "---:|" * (2 + 2 * len(ms)), *gain, "",
             "| Mean absolute error | " + " | ".join(ms) + " |", "|---|" + "---:|" * len(ms),
             f"| LRU goodput level ({len(level)} jobs) | " + " | ".join(f"{sum(err_level[m]) / len(err_level[m]):.1f} pp" for m in ms) + " |",
             f"| Goodput gain over LRU ({len(gain)} comparisons) | " + " | ".join(f"{sum(err_gain[m]) / len(err_gain[m]):.1f} pp" for m in ms) + " |"]
    args.out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
