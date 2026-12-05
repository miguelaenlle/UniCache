#!/usr/bin/env python3
"""Turn a vLLM step log (gpu/steplog.py) into the per-pass records AISim's
timing trainer reads, split into fit and held-out sets by sweep case.

  steplog_to_fpm.py --steplog steplog.jsonl --cases cases.jsonl --out-dir fit/

Writes fpm-fit.jsonl, fpm-heldout.jsonl and passes.csv (one row per pass, for
our own checks).

Duration of a pass.

One pass at a time (server run with --no-async-scheduling): a pass lasts from
when schedule() was entered until its results were ready.

vLLM's default async scheduling: the engine queues pass N+1 while pass N is on
the GPU, and it only sees N's results once N+1 has run too (measured on the
GH200: two queued passes report within 0.3 ms of each other). So when pass N
was queued behind its predecessor, N really ended when the predecessor's
results were *seen*, and it started when the predecessor really ended. Passes
whose true start or end cannot be recovered this way (the first two of a burst
that starts from an idle engine) are left out. What remains is the time the
GPU needed per pass in the mode real serving uses, with the CPU work the
engine hides behind the previous pass already excluded.
"""
import argparse
import csv
import gzip
import json
from pathlib import Path


def open_text(path):
    return gzip.open(path, "rt") if str(path).endswith(".gz") else open(path)


def variance(values):
    if len(values) < 2:
        return 0.0
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / len(values)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steplog", type=Path, required=True)
    ap.add_argument("--cases", type=Path)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--heldout-every", type=int, default=3, help="case ids divisible by this are held out")
    ap.add_argument("--hidden-host-decode-only", action="store_true",
                    help="apply --hidden-host-ms to decode-only passes only: a pass that carries prefill runs "
                         "outside the CUDA graphs and its CPU launch cannot hide behind the previous pass")
    ap.add_argument("--naive-async", action="store_true",
                    help="read an async-mode log as if passes did not overlap (how timing model v1 was made; "
                         "kept to reproduce it, not recommended)")
    ap.add_argument("--hidden-host-ms", default="0,0",
                    help="a,b: subtract a + b * requests ms from each one-pass-at-a-time duration. In normal async "
                         "serving the engine does this CPU work while the previous pass is on the GPU.")
    ap.add_argument("--prefill-extra-ms-per-ktok", type=float, default=0.0,
                    help="add this many ms per 1,000 prefill tokens to every pass that carries prefill. Real replays "
                         "spend more time around prefill than the calibration sweeps show (timing model v6; "
                         "results/overnight-2026-12-04.md, section 19)")
    args = ap.parse_args()

    header, passes = None, []
    for line in open_text(args.steplog):
        record = json.loads(line)
        if record.get("header"):
            header = record  # a restarted server appends a new header; keep the latest
            continue
        if "t_out0" in record:
            record["_offset"] = header["wall_time"] - header["monotonic"]
            passes.append(record)
    passes.sort(key=lambda r: r["t_out0"] + r["_offset"])

    cases = []
    if args.cases and args.cases.exists():
        cases = [json.loads(line) for line in open_text(args.cases)]
        cases.sort(key=lambda c: c["t_setup"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fit = open(args.out_dir / "fpm-fit.jsonl", "w")
    held = open(args.out_dir / "fpm-heldout.jsonl", "w")
    rows = []
    ci = 0
    hidden_a, hidden_b = (float(x) for x in args.hidden_host_ms.split(","))
    is_async = header.get("scheduler") == "AsyncScheduler" and not args.naive_async
    passes.sort(key=lambda r: r["seq"])
    n = len(passes)
    # overlapped[i]: pass i was queued before pass i-1's results were seen
    overlapped = [False] * n
    for i in range(1, n):
        a, b = passes[i - 1], passes[i]
        overlapped[i] = is_async and (b["t_sched1"] + b["_offset"]) < (a["t_out0"] + a["_offset"])
    end = [None] * n
    for i, r in enumerate(passes):
        if overlapped[i]:
            end[i] = passes[i - 1]["t_out0"] + passes[i - 1]["_offset"]
        elif i + 1 < n and overlapped[i + 1]:
            end[i] = None  # first pass of a burst: its results were only seen after the next pass
        else:
            end[i] = r["t_out0"] + r["_offset"]
    skipped = 0
    for i, r in enumerate(passes):
        off = r["_offset"]
        ready = end[i]
        if overlapped[i]:
            start = end[i - 1]
        else:
            start = r["t_sched0"] + off
            if i and end[i - 1] is not None and end[i - 1] > start:
                start = end[i - 1]
        if ready is None or start is None or ready - start <= 0:
            skipped += 1
            continue
        dur = ready - start
        if not is_async and not (args.hidden_host_decode_only and r["prefill"]):
            hidden = (hidden_a + hidden_b * (len(r["prefill"]) + len(r["decode"]))) / 1e3
            dur = max(dur - hidden, 0.25 * dur)
        dur += args.prefill_extra_ms_per_ktok * sum(p[0] for p in r["prefill"]) / 1e6
        # which sweep case this pass belongs to (by the time its results were ready)
        while ci < len(cases) and cases[ci]["t_end"] < ready:
            ci += 1
        case = cases[ci] if ci < len(cases) and cases[ci]["t_setup"] <= ready else None
        extend = [p[0] for p in r["prefill"]] + [1] * len(r["decode"])
        past = [p[1] for p in r["prefill"]] + list(r["decode"])
        sched = {
            "num_prefill_requests": len(r["prefill"]),
            "sum_prefill_tokens": sum(p[0] for p in r["prefill"]),
            "sum_prefill_kv_tokens": sum(p[1] for p in r["prefill"]),
            "var_prefill_length": variance([p[0] for p in r["prefill"]]),
            "num_decode_requests": len(r["decode"]),
            "sum_decode_kv_tokens": sum(r["decode"]),
            "var_decode_kv_tokens": variance(r["decode"]),
            "extend_lengths": extend,
            "past_kv_lengths": past,
        }
        fpm = {"version": 1, "worker_id": "gh200", "dp_rank": 0, "counter_id": r["seq"],
               "wall_time": dur, "scheduled_requests": sched}
        heldout = case is not None and case["case"] % args.heldout_every == 0
        (held if heldout else fit).write(json.dumps(fpm) + "\n")
        rows.append({
            "seq": r["seq"], "t": round(ready, 4), "dur_ms": round(dur * 1e3, 4),
            "host_ms": round((r["t_sched1"] - r["t_sched0"] + r["t_out1"] - r["t_out0"]) * 1e3, 4),
            "n_prefill": sched["num_prefill_requests"], "prefill_tokens": sched["sum_prefill_tokens"],
            "prefill_kv": sched["sum_prefill_kv_tokens"], "n_decode": sched["num_decode_requests"],
            "decode_kv": sched["sum_decode_kv_tokens"], "waiting": r["waiting"], "running": r["running"],
            "kv_usage": r["kv_usage"], "evicted": r.get("evicted", 0), "preempted": r["preempted"],
            "case": case["case"] if case else "", "kind": case["kind"] if case else "",
            "round": case["round"] if case else "", "heldout": int(heldout),
        })
    fit.close()
    held.close()
    with open(args.out_dir / "passes.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    n_held = sum(r["heldout"] for r in rows)
    print(f"{len(rows)} passes ({len(rows) - n_held} fit, {n_held} held-out), {skipped} left out, "
          f"{len(cases)} case runs; {'async' if is_async else 'one pass at a time'}; KV blocks {header['num_gpu_blocks']}")


if __name__ == "__main__":
    main()
