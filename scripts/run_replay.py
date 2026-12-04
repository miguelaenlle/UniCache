#!/usr/bin/env python3
"""Run one simulator replay (trace x policy x cache size) and write summary.json.

  run_replay.py --trace traces/unicache-t2.train.jsonl --policy lru --blocks 26434 --out runs/x

Policies: native (engine's own LRU, no hook), none (prefix caching off), any
built-in name under kvpolicy/policies, or a path to a policy file.
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AISIM = ROOT / "aisim/python/aisim/.venv/bin/aisim"
BLOCK = 16
FULL_BLOCKS = 26434  # provisional GH200 block count; replace with the value vLLM logs at start-up


def config_yaml(trace: Path, blocks: int, prefix_caching: bool, speedup: float, hardware: str, model: str,
                timing_model: Path | None = None) -> str:
    # Untuned: AISim's own tables for `hardware`. Tuned: a model fitted to step times measured on the GH200.
    timing = ""
    if timing_model is not None:
        timing = ("\n      timing: {type: default, estimation_mode: fpm_learned, fallback_policy: deny, "
                  f"estimator_config: {{fpm_learned: {{artifact_path: {timing_model}, adaptation: frozen}}, "
                  "correction: {enabled: false}}}")
    return f"""traffic:
  source: {{type: trace, format: mooncake, paths: [{trace}], block_size: {BLOCK}}}
  load: {{type: trace_timestamps, speedup: {speedup}}}
  stop: null
engine:
  mode: aggregated
  model: {model}
  hardware: {hardware}
  backend: vllm
  context_length: 32768
  workers:
    aggregated:
      parallelism: {{replicas: 1, tensor: 1}}
      scheduler: {{max_batched_tokens: 8192, max_sequences: 32}}
      kv_cache: {{block_size: {BLOCK}, prefix_caching: {str(prefix_caching).lower()}, capacity: {{type: fixed, blocks: {blocks}}}}}{timing}
"""


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def summarize(out: Path, wall_s: float, peak_gb: float, meta: dict) -> dict:
    n = prompt = reused = first_reused = completed = good = 0
    ttft, itl = [], []
    with open(out / "requests.jsonl") as f:
        for line in f:
            r = json.loads(line)
            n += 1
            inp = r["input_length"]
            prompt += inp
            reused += min(r.get("reused_input_tokens") or 0, inp)
            first_reused += min(r.get("first_admission_reused_input_tokens") or 0, inp)
            if r.get("terminal_status") == "completed":
                completed += 1
            if r.get("ttft_ms") is not None:
                ttft.append(r["ttft_ms"])
                mean_itl = r.get("itl_ms")
                if mean_itl is not None:
                    itl.append(mean_itl)
                if r["ttft_ms"] <= 2000.0 and (mean_itl is None or mean_itl <= 50.0):
                    good += 1
    summary = dict(meta)
    summary.update(
        requests=n,
        completed=completed,
        prompt_tokens=prompt,
        hit_ratio_pct=round(100.0 * first_reused / prompt, 3),
        hit_ratio_incl_readmission_pct=round(100.0 * reused / prompt, 3),
        goodput_pct_untuned=round(100.0 * good / n, 3),
        ttft_mean_ms=round(sum(ttft) / len(ttft), 2) if ttft else None,
        ttft_p50_ms=round(percentile(ttft, 0.5), 2) if ttft else None,
        ttft_p90_ms=round(percentile(ttft, 0.9), 2) if ttft else None,
        itl_mean_ms=round(sum(itl) / len(itl), 3) if itl else None,
        wall_s=round(wall_s, 2),
        peak_rss_gb=round(peak_gb, 2),
    )
    stats_path = out / "hook-stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        pol = stats.get("policy", {})
        summary["hook"] = {k: stats[k] for k in ("select_calls", "events", "evictions", "invalid_victims", "lru_fallbacks")}
        summary["recomputed_after_eviction_pct"] = round(
            100.0 * pol.get("prompt_blocks_recomputed_after_eviction", 0) * BLOCK / prompt, 3
        )
        summary["policy_stats"] = pol.get("policy", {})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", type=Path, required=True)
    ap.add_argument("--policy", required=True)
    ap.add_argument("--blocks", type=int, default=FULL_BLOCKS)
    ap.add_argument("--speedup", type=float, default=1.0)
    ap.add_argument("--hardware", default="h200_sxm")
    ap.add_argument("--model", default="Qwen/Qwen3-32B-FP8")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--timing-model", type=Path, help="fitted timing artifact (omit for untuned tables)")
    ap.add_argument("--record", type=Path, help="record block uses here (reference for OPT)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--keep-requests", action="store_true")
    args = ap.parse_args()

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    trace = args.trace.resolve()
    (out / "config.yaml").write_text(
        config_yaml(trace, args.blocks, args.policy != "none", args.speedup, args.hardware, args.model,
                    args.timing_model.resolve() if args.timing_model else None)
    )
    env = dict(os.environ)
    for key in ("KVSIM_POLICY", "KVSIM_POLICY_ARGS", "KVSIM_POLICY_STATS"):
        env.pop(key, None)
    if args.policy not in ("native", "none"):
        hook_args = {
            "policy": args.policy,
            "capacity_blocks": args.blocks,
            "block_size": BLOCK,
            "params": json.loads(args.params),
        }
        if args.record:
            hook_args["record"] = str(args.record.resolve())
        env["KVSIM_POLICY"] = str(ROOT / "kvpolicy/entry.py")
        env["KVSIM_POLICY_ARGS"] = json.dumps(hook_args)
        env["KVSIM_POLICY_STATS"] = str(out / "hook-stats.json")
    cmd = [str(AISIM), "predict", "--stack", "engine", "--config", str(out / "config.yaml"),
           "--capture-per-request", "--output-dir", str(out), "--overwrite"]
    start = time.time()
    with open(out / "replay.log", "w") as log:
        proc = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    wall = time.time() - start
    peak_gb = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9  # bytes on macOS
    if proc.returncode != 0:
        sys.stderr.write((out / "replay.log").read_text()[-3000:])
        sys.exit(proc.returncode)
    meta = {"trace": trace.name, "policy": Path(args.policy).stem, "blocks": args.blocks,
            "speedup": args.speedup, "hardware": args.hardware, "model": args.model,
            "timing": args.timing_model.name if args.timing_model else "untuned"}
    summary = summarize(out, wall, peak_gb, meta)
    if not args.keep_requests:
        for name in ("execution-events.jsonl", "prediction.json"):
            (out / name).unlink(missing_ok=True)
    print(json.dumps({k: summary[k] for k in ("trace", "policy", "blocks", "requests", "hit_ratio_pct",
                                                "ttft_mean_ms", "wall_s", "peak_rss_gb")}
                     | {"recomputed_pct": summary.get("recomputed_after_eviction_pct")}))


if __name__ == "__main__":
    main()
