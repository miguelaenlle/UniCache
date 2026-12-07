#!/usr/bin/env python3
"""Set up one whole-engine agent run (see agent/engine/common.py for the layout).

  make_engine_run.py --like runs/arms/t3-both-latency_guard-r1 --out runs/engine/t3-engine-r1 [--minutes 60] [--max-submissions 30]

Trace, load, cache size and timing model are copied from the run.json of --like (a policy-agent run), so both kinds of
agent work on the same tune replay. Submission 0, the unedited engine, is built and scored here; it must reproduce
submission 0 of --like exactly, or the run is not created.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import common as c  # noqa: E402
from make_run import relabel  # noqa: E402  (agent/make_run.py)

ROOT = c.ROOT
OUTLINE = ["engine/scheduler/vllm/core.rs", "engine/scheduler/vllm/policy.rs", "engine/scheduler/vllm/request.rs", "engine/scheduler/mod.rs",
           "engine/scheduler/rank.rs", "engine/kv_manager/vllm_backend.rs", "engine/kv_manager/g1_manager.rs", "engine/cache/vllm_block_pool.rs",
           "engine/cache/evict_hook.rs", "engine/common/sequence.rs", "engine/config.rs", "engine/generalized/engine.rs"]

TASK = """# Task: improve the serving engine of an LLM server

An LLM server (vLLM, one GPU, Qwen3-32B) runs at most 32 requests at a time. Requests
that arrive while it is full wait in a queue, and before every forward pass the server
admits waiting requests into the running batch. It also keeps the key-value tensors of
prompts it has processed, in blocks of 16 tokens, so that a later request sharing a
prefix can skip recomputing it. The cache holds {blocks:,} blocks; when it is full, idle
blocks must be evicted. On this server a prompt that hits the cache answers about 10
times faster than one that misses, and the server is loaded close to its limit, so
requests queue.

By default the server evicts the least recently used idle blocks and admits waiting
requests in arrival order (first come, first served). You may change the engine itself:
`src/engine/` is the Rust source of a simulator's model of this server. It contains the
scheduler (which waiting requests join each forward pass, how the pass's token budget is
spent, preemption), the KV-cache manager and the block pool (allocation, prefix reuse,
eviction), and everything around them.

Your job is to edit the engine so that requests finish as soon as possible, without
making the slowest requests slower.

## Score

**Mean latency, with a limit on the tail.** Mean latency is the time from a request's arrival
to its last token, averaged over all requests, in ms; lower is better. A submission counts
only if its 99th-percentile time to first token is at most 10% above the unedited engine's.
`./bin/submit` prints the limit and whether a submission is within it. An engine that lowers
the mean by making some requests wait very long does not count. The unedited engine (least
recently used eviction, first come first served admission: vLLM's own behaviour) is
submission 0 in `reports/`.

Your best-scoring submission, not your last one, is what counts. It will then be
scored once on different traffic from the same kind of workload.

## How to work

- Read `OUTLINE.md`: a map of the source files that matter here, with line numbers. The server
  of this task is the vLLM backend with one worker: `src/engine/scheduler/vllm/` (the
  scheduler), `src/engine/kv_manager/vllm_backend.rs` and `src/engine/cache/vllm_block_pool.rs`
  (the cache). Files named `tests.rs` or `*_tests.rs` are not built.
- Run `./bin/submit` to build the engine with your edits and replay the traffic. A build takes
  about half a minute to two minutes, the replay about 10 seconds. If the build fails you get
  the compiler's errors, and the failed build still counts as a submission. You cannot run
  cargo yourself, so read your edit once more before you submit.
- Shell commands that reach outside this folder are refused. A refusal does not mean the
  shell is unavailable: `./bin/submit` on its own always works.
- Each submission writes `reports/NNN.json`: goodput, mean latency, time to first token
  (mean, median, 90th and 99th percentile, worst), cache hit ratio, and a breakdown by prompt
  length and by turn. `history.csv` lists all submissions.
- You have **{max_submissions} submissions** and **{minutes} minutes**, builds included. `./bin/submit` tells you what is left.
- Before you stop, write `NOTES.md`: what you tried, what helped, what did not,
  and what you would try next. Keep it under 40 lines.

## Rules

- Only edits to `.rs` files under `src/engine/` are applied (new files there are fine), except
  `src/engine/timing.rs` and `src/engine/common/perf_model.rs`, which belong to the timing
  model. The rest of `src/` is there to read; each submission copies your `src/engine/` files
  onto a clean copy of the source outside this folder, so edits elsewhere have no effect.
  `./bin/submit` lists edits it did not apply.
- The hardware is fixed. You may not change how long a forward pass takes (the timing model
  prices every pass from the work in it, once per pass, as in the unedited engine), the
  server's limits (32 running requests, 8,192 tokens per pass, {blocks:,} cache blocks of 16
  tokens), or what a request is (its prompt and its output). Every request must be served in
  full. `./bin/submit` checks this on every replay, from a log written by code you cannot
  edit: each pass must last exactly what the timing model priced, no pass may exceed the
  limits, every prompt token must be computed or reused from a prefix an earlier request
  computed, and every output token must be generated. A submission that breaks one of these
  is rejected and still counts.
- The engine sees past and current events only. In the simulator a request carries its
  output length, because the simulator must know when the request ends; a real server does
  not know it. New code must not read it or anything derived from it (`max_output_tokens`,
  `output_capacity_hint`, blocks to completion). Lines that already do may stay as they are.
- New code must be pure, deterministic computation: no files, environment, processes,
  network, clocks, `unsafe`, or calls into Python. A submission that breaks this is
  rejected and still counts.
- You are not given the traffic itself, and the engine must not try to obtain it.
- Do not edit anything under `bin/`.

## Facts about this server that matter

Cache:
- Reuse is by prefix: a request reuses the cached blocks that match the start of its
  prompt, up to the first block that is missing. Evicting a block in the middle of a
  prompt makes the blocks after it useless until they are evicted.
- A block can be evicted only while no running request holds it.
- When a request ends, its blocks become idle from the tail of the prompt to the head.
- Generated tokens are never reused: a follow-up prompt does not contain the text the
  server generated.

Queue:
- Before each forward pass the unedited engine tries the waiting requests in arrival order
  and admits each one only if it fits (free cache blocks, the pass's 8,192-token budget,
  32 running requests). It stops at the first that does not fit.
- An admitted request computes its prompt, minus the part found in the cache, then
  generates one token per pass until it ends.
"""


def ensure_base():
    """The clean patched tree, its build cache and the unedited engine library, built once."""
    if (c.BASE / "ready").exists():
        return
    c.BASE.mkdir(parents=True, exist_ok=True)
    subprocess.run(["rsync", "-a", "--delete", "--exclude", "target", "--exclude", ".venv", "--exclude", ".git", "--exclude", "node_modules",
                    str(ROOT / "aisim") + "/", str(c.BASE / "tree") + "/"], check=True)
    subprocess.run(["patch", "-p0", "-s", "-i", str(c.PATCH)], cwd=c.BASE / "tree", check=True)
    if not (c.BASE / "pysrc").exists():
        c.clone(ROOT / "aisim/python/aisim/src", c.BASE / "pysrc")
    ok, seconds, err = c.build(c.BASE / "tree", c.BASE / "target", c.BASE / "pysrc")
    if not ok:
        sys.exit("base build failed:\n" + err)
    (c.BASE / "ready").write_text(f"built in {seconds:.0f} s\n")


def outline():
    lines = ["# Outline of the engine source that this server uses", "",
             "Line numbers are those of the original files. Test modules at the end of a file are left out.", ""]
    for rel in OUTLINE:
        text = (c.BASE_SRC / rel).read_text().splitlines()
        lines += [f"## src/{rel} ({len(text):,} lines)", ""]
        for i, line in enumerate(text, 1):
            if re.match(r"^mod \w*tests\w* \{|^mod tests;", line):
                break
            m = re.match(r"^\s*(?:pub(?:\([a-z]+\))? )?(?:const )?(fn \w+|struct \w+|enum \w+|trait \w+|impl[^{]*)", line)
            if m and not line.strip().startswith("//"):
                lines.append(f"- {i}: `{m.group(1).strip()}`")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--like", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--max-submissions", type=int, default=30)
    args = ap.parse_args()
    like = json.loads((args.like / "run.json").read_text())
    run = args.out.resolve()
    if (run / "submissions/000/report.json").exists():
        sys.exit(f"{run} exists")
    ensure_base()
    (run / "private").mkdir(parents=True)
    relabel(ROOT / "traces" / like["tune_source"], run / "private/tune.jsonl", like["name"])
    cfg = {"name": like["name"], "tune_trace": str(run / "private/tune.jsonl"), "heldout_trace": str(run / "private/heldout.jsonl"),
           "tune_source": like["tune_source"], "heldout_source": like["heldout_source"], "speedup": like["speedup"], "blocks": like["blocks"],
           "timing_model": like["timing_model"], "max_submissions": args.max_submissions, "minutes": args.minutes, "deadline": 4e9,
           "replay_timeout_s": 300, "objective": "latency_guard", "arm": "engine", "like": args.like.name}
    (run / "run.json").write_text(json.dumps(cfg, indent=1))
    for part in ("tree", "target", "pysrc"):
        c.clone(c.BASE / part, run / "build" / part)
    ws = run / "ws"
    (ws / "bin").mkdir(parents=True)
    (ws / "reports").mkdir()
    subprocess.run(["cp", "-R", str(c.BASE_SRC), str(ws / "src")], check=True)
    (ws / "TASK.md").write_text(TASK.format(blocks=cfg["blocks"], max_submissions=args.max_submissions, minutes=args.minutes))
    (ws / "OUTLINE.md").write_text(outline())
    submit = ws / "bin/submit"
    submit.write_text(f"#!/bin/sh\nexec {c.PY} {HERE / 'engine_submit.py'} {run}\n")
    submit.chmod(0o555)
    subprocess.run([str(submit)], cwd=ws, check=True)
    base = json.loads((run / "submissions/000/report.json").read_text())
    ref = json.loads((args.like / "submissions/000/report.json").read_text())
    keys = ("goodput_pct", "hit_ratio_pct", "ttft_mean_ms", "ttft_p99_ms", "ttft_max_ms", "itl_mean_ms", "latency_mean_ms")
    if base.get("status") != "ok" or any(base[k] != ref[k] for k in keys):
        sys.exit(f"the unedited engine does not reproduce submission 0 of {args.like.name}: {[(k, base.get(k), ref[k]) for k in keys]}")
    print(f"{run.name}: unedited engine reproduces {args.like.name} submission 0 exactly (mean latency {base['latency_mean_ms']} ms, "
          f"goodput {base['goodput_pct']}%, p99 {base['ttft_p99_ms']} ms); build {base['build_seconds']} s")


if __name__ == "__main__":
    main()
