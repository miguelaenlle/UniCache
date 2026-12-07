#!/usr/bin/env python3
"""Set up one agent run: a workspace the agent may touch, and private files it may not.

  make_run.py --name t1 --tune traces/unicache-t1.train.w240.jsonl --heldout traces/unicache-t1.heldout.w240.jsonl \\
      --speedup 0.45 --out runs/agents/t1-single

<run>/ws/        TASK.md, interface.md, policy.py (starts as LRU), bin/submit, reports/
<run>/private/   the tune and held-out traces with session ids replaced by opaque ones
<run>/run.json   settings read by agent/submit.py and agent/finalize.py
"""
import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = ROOT / "aisim/python/aisim/.venv/bin/python"

TASK = """# Task: write a KV-cache eviction policy

An LLM server (vLLM, one GPU, Qwen3-32B) keeps the key-value tensors of prompts it
has processed, in blocks of {block} tokens, so that a later request sharing a prefix
can skip recomputing it. The cache holds {blocks:,} blocks. When it is full, blocks
must be evicted, and which ones you evict decides how much work later requests
have to redo. On this server a prompt that hits the cache answers about 10 times
faster than one that misses, and the server is loaded close to its limit, so
extra recomputation turns into queueing.

{goal}

## Score

{score} The starting
policy (least recently used, vLLM's own behaviour) is submission 0 in `reports/`.

Your best-scoring submission, not your last one, is what counts. It will then be
scored once on different traffic from the same kind of workload, and replayed on
a real GPU.

## How to work

- Read `interface.md` (the policy interface, with examples) and `policy.py`.
- Run `./bin/submit` to replay the traffic with the current `policy.py`. It takes
  about 10 to 30 seconds and prints the score.
- Shell commands that reach outside this folder are refused. A refusal does not mean the
  shell is unavailable: `./bin/submit` on its own always works.
- Each submission writes `reports/NNN.json`: goodput, cache hit ratio, share of
  prompt tokens recomputed after an eviction, latency, a breakdown by prompt
  length and by turn, and whatever your policy's `stats()` method returns. Use
  `stats()` to measure things about the traffic; it is your only window into it.
- You have **{max_submissions} submissions** and **{minutes} minutes**. `./bin/submit` tells you what is left.
- Before you stop, write `NOTES.md`: what you tried, what helped, what did not,
  and what you would try next. Keep it under 40 lines.

## Rules

- `policy.py` must be pure computation. Allowed imports: math, heapq, collections,
  itertools, bisect, random, statistics, functools, dataclasses, typing, array,
  operator, and `kvpolicy` (see `interface.md`). No files, network, processes,
  `getattr`/`eval`/`exec`, or double-underscore attributes. A submission that
  breaks this is rejected and still counts.
- The policy sees past and current cache events only. You are not given the
  traffic itself, and the policy must not try to obtain it.
- `session` is an opaque id. It tells you which requests belong together and
  nothing else.
- Keep the policy cheap. On the real server it runs inside the engine on every
  allocation, and slow Python there adds latency that this simulator does not
  charge for. Avoid scanning every cached block on each call.
- Do not edit anything under `bin/`.

## Facts about this server that matter

- Reuse is by prefix: a request reuses the cached blocks that match the start
  of its prompt, up to the first block that is missing. Evicting a block in the
  middle of a prompt makes the blocks after it useless until they are evicted.
- A block can be evicted only while no running request holds it. The policy is
  asked only when the cache needs room.
- When a request ends, its blocks become idle from the tail of the prompt to
  the head.
- Generated tokens are never reused: a follow-up prompt does not contain the
  text the server generated.
"""

GOAL = {"goodput": "Your job is to edit `policy.py` so that the server meets its latency target for\nas many requests as possible.",
        "latency": "Your job is to edit `policy.py` so that requests finish as soon as possible.",
        "latency_guard": "Your job is to edit `policy.py` so that requests finish as soon as possible, without\n"
                         "making the slowest requests slower.",
        "session": "Your job is to edit `policy.py` so that multi-turn sessions finish as soon as possible.",
        "latency_guard2": "Your job is to edit `policy.py` so that requests finish as soon as possible, without\n"
                          "making the slowest requests slower, at this load and at a higher one."}
SCORE = {"goodput": "**Goodput**: the share of requests whose time to first token is at most 2 s and\n"
                    "whose mean time between tokens is at most 50 ms. Higher is better.",
         "latency": "**Mean latency**: the time from a request's arrival to its last token, averaged over\n"
                    "all requests, in ms. Lower is better. Each report also gives goodput (the share of\n"
                    "requests whose time to first token is at most 2 s and whose mean time between tokens\n"
                    "is at most 50 ms) by prompt length and by turn; a policy that lowers the mean by\n"
                    "making one of those groups worse than under the starting policy is not wanted.",
         "latency_guard": "**Mean latency, with a limit on the tail.** Mean latency is the time from a request's arrival\n"
                          "to its last token, averaged over all requests, in ms; lower is better. A submission counts\n"
                          "only if its 99th-percentile time to first token is at most 10% above the starting policy's.\n"
                          "`./bin/submit` prints the limit and whether a submission is within it. A policy that lowers\n"
                          "the mean by making some requests wait very long does not count.",
         "session": "**Multi-turn session time.** A session is the sequence of requests that share a session id; a\n"
                    "client sends each turn a fixed think time after the previous answer ends. The score is the\n"
                    "time a session with more than one request spends in the server (the sum, over its requests,\n"
                    "of arrival to last token), averaged over those sessions, in ms. Lower is better. Each report\n"
                    "also gives the same figure for single-request sessions and the mean latency of all requests.",
         "latency_guard2": "**Mean latency, with a limit on the tail at two loads.** Mean latency is the time from a request's\n"
                           "arrival to its last token, averaged over all requests, in ms; lower is better. Every submission is\n"
                           "replayed twice: on the traffic as it is, and with arrivals 1.3 times faster. A submission counts only\n"
                           "if its 99th-percentile time to first token is at most 10% above the starting policy's in BOTH replays.\n"
                           "`./bin/submit` prints both limits and whether a submission is within them; reports carry the second\n"
                           "replay's tail as `stress_ttft_p99_ms`. The score is the mean latency of the first replay. The policy\n"
                           "will later serve traffic whose load differs from this window's, which is why the second replay exists."}

# ---- arms: what the agent may change ------------------------------------------------
# kv     eviction policy only (scheduling stays first come, first served); the text above
# sched  scheduling order only (eviction stays LRU)
# both   one object that does both
ARM = {"kv": {"classes": ("Policy",), "methods": ()},
       "sched": {"classes": ("SchedPolicy",), "methods": ("order",)},
       "both": {"classes": ("Policy",), "methods": ("order",)}}

SERVER = """An LLM server (vLLM, one GPU, Qwen3-32B) runs at most 32 requests at a time. Requests
that arrive while it is full wait in a queue, and before every forward pass the server
admits waiting requests into the running batch. It also keeps the key-value tensors of
prompts it has processed, in blocks of {block} tokens, so that a later request sharing a
prefix can skip recomputing it. The cache holds {blocks:,} blocks; when it is full, idle
blocks must be evicted. On this server a prompt that hits the cache answers about 10
times faster than one that misses, and the server is loaded close to its limit, so
requests queue."""

TASK_SCHED = """# Task: write a scheduling policy for an LLM server

""" + SERVER + """

By default waiting requests are admitted in arrival order (first come, first served).
`policy.py` decides that order instead. Eviction is not yours to change here: the server
evicts the least recently used idle blocks.

{goal}

## Score

{score} The starting
policy (first come, first served, vLLM's own behaviour) is submission 0 in `reports/`.
""" + "{common}" + """
## Facts about this server that matter

- The policy is asked once per forward pass, before admission, with the requests waiting
  at that moment. The server tries them in the order you return and admits each one only
  if it fits (free cache blocks, the pass's 8,192-token budget, 32 running requests). It
  stops at the first that does not fit.
- A position you leave out of your answer is held back: that request is not admitted in
  this pass, unless the server would otherwise have nothing to run.
- An admitted request computes its prompt, minus the part found in the cache, then
  generates one token per pass until it ends. You are not told how many tokens it will
  generate.
- Reuse is by prefix: a request reuses the cached blocks that match the start of its
  prompt. A session's later requests extend its earlier prompts, so they usually find a
  cached prefix if it has not been evicted in the meantime.
- You see each waiting request's session, prompt length, and whether it was preempted
  (it was running, lost its place and must recompute).
"""

TASK_BOTH = """# Task: write the eviction and scheduling policy of an LLM server

""" + SERVER + """

By default the server evicts the least recently used idle blocks and admits waiting
requests in arrival order (first come, first served). `policy.py` decides both instead:
one object is told what happens to cached blocks, names the blocks to evict, and orders
the waiting queue, so each decision can use what the other knows.

{goal}

## Score

{score} The starting
policy (least recently used eviction, first come first served admission: vLLM's own
behaviour) is submission 0 in `reports/`.
""" + "{common}" + """
## Facts about this server that matter

Cache:
- Reuse is by prefix: a request reuses the cached blocks that match the start of its
  prompt, up to the first block that is missing. Evicting a block in the middle of a
  prompt makes the blocks after it useless until they are evicted.
- A block can be evicted only while no running request holds it. The policy is asked for
  victims only when the cache needs room.
- When a request ends, its blocks become idle from the tail of the prompt to the head.
- Generated tokens are never reused: a follow-up prompt does not contain the text the
  server generated.

Queue:
- `order` is called once per forward pass, before admission, with the requests waiting
  at that moment. The server tries them in the order you return and admits each one only
  if it fits (free cache blocks, the pass's 8,192-token budget, 32 running requests). It
  stops at the first that does not fit.
- A position you leave out of your answer is held back: that request is not admitted in
  this pass, unless the server would otherwise have nothing to run.
- An admitted request computes its prompt, minus the part found in the cache, then
  generates one token per pass until it ends. You are not told how many tokens it will
  generate.
- Cache events reach the policy in batches, just before each call for victims, each with
  its own timestamp. `order` may therefore run before the latest cache events arrive.
"""

COMMON = """
Your best-scoring submission, not your last one, is what counts. It will then be
scored once on different traffic from the same kind of workload, and replayed on
a real GPU.

## How to work

- Read `interface.md` (the policy interface, with examples) and `policy.py`.
- Run `./bin/submit` to replay the traffic with the current `policy.py`. It takes
  about 10 to 30 seconds and prints the score.
- Shell commands that reach outside this folder are refused. A refusal does not mean the
  shell is unavailable: `./bin/submit` on its own always works.
- Each submission writes `reports/NNN.json`: goodput, mean latency, time to first token
  (mean, median, 90th and 99th percentile, worst), cache hit ratio, share of prompt tokens
  recomputed after an eviction, a breakdown by prompt length and by turn, and whatever
  your policy's `stats()` method returns. Use `stats()` to measure things about the
  traffic; it is your only window into it.
- You have **{max_submissions} submissions** and **{minutes} minutes**. `./bin/submit` tells you what is left.
- Before you stop, write `NOTES.md`: what you tried, what helped, what did not,
  and what you would try next. Keep it under 40 lines.

## Rules

- `policy.py` must be pure computation. Allowed imports: math, heapq, collections,
  itertools, bisect, random, statistics, functools, dataclasses, typing, array,
  operator, and `kvpolicy` (see `interface.md`). No files, network, processes,
  `getattr`/`eval`/`exec`, or double-underscore attributes. A submission that
  breaks this is rejected and still counts.
- The policy sees past and current events only. You are not given the traffic itself,
  and the policy must not try to obtain it.
- `session` is an opaque id. It tells you which requests belong together and
  nothing else.
- Keep the policy cheap. On the real server it runs inside the engine on every pass,
  and slow Python there adds latency that this simulator does not charge for.
- Do not edit anything under `bin/`.
"""

INTERFACE_SCHED = """# Policy interface

`policy.py` must define a class `SchedPolicy` with a method `order`.

## kvpolicy/sched_api.py

```python
{sched_api}
```

## Example 1: first come, first served (the starting policy)

```python
{fcfs}
```

## Example 2: shortest prompt first, with aging

```python
{sjf}
```
"""

INTERFACE_BOTH = """

## Scheduling: the same class also defines `order`

```python
{sched_api}
```

## Example 3: a joint policy (the starting policy): least recently used eviction, first come first served admission

```python
{joint}
```
"""

JOINT_START = (ROOT / "kvpolicy/policies/lru_fcfs.py").read_text()

INTERFACE_HEAD = """# Policy interface

`policy.py` must define a class `Policy`. The engine tells it what happens to
cached blocks and asks it which idle blocks to evict when room is needed.

## kvpolicy/api.py

```python
{api}
```

## Example 1: least recently used (the starting policy)

```python
{lru}
```

## Example 2: a helper for policies that rank a block once, when it turns idle

`kvpolicy.policies._heap.HeapPolicy` keeps idle blocks in a heap by `key(block, now)`
and evicts the smallest key. Stale entries are skipped for you.

```python
{heap}
```

```python
{output_first}
```
"""


EXPERIENCE_NOTE = """
## What an earlier run left you

This server's traffic changes over time. An earlier run tuned a policy on the traffic of an earlier period:
`policy.py` starts as that policy (submission 0 in `reports/` is still the server's default), and
`PREVIOUS_NOTES.md` holds its notes on what helped and what did not. The traffic you are scored on is more
recent, so check what still holds. When you write `NOTES.md`, write it for the run that will follow you.
"""

SWEEP_NOTE = """
## Data you already have

`sweep/` holds measurements taken on this same traffic before you started: the score of every
standard heuristic{what}, their source code, and a profile of the traffic. Read `sweep/README.md`
first. It is there so that you do not spend submissions re-measuring what is already known.
"""


def add_sweep_pack(pack: Path, ws: Path, arm: str):
    """Copy the part of a data pack that the arm can use into the workspace, and say so in TASK.md."""
    import csv
    dst = ws / "sweep"
    (dst / "policies").mkdir(parents=True)
    keep = {"kv": lambda r: r["scheduling"] == "fcfs", "sched": lambda r: r["eviction"] == "lru", "both": lambda r: True}[arm]
    rows = [r for r in csv.DictReader(open(pack / "results.csv")) if keep(r)]
    with open(dst / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for src in sorted((pack / "policies").iterdir()):
        if arm == "both" or src.name.startswith({"kv": ("evict_", "_heap"), "sched": ("sched_",)}[arm]):
            shutil.copy(src, dst / "policies" / src.name)
    shutil.copy(pack / "profile.json", dst / "profile.json")
    shutil.copy(pack / "README.md", dst / "README.md")
    what = {"kv": " for eviction", "sched": " for the scheduling order", "both": " for eviction and for the scheduling order, in every combination"}[arm]
    with open(ws / "TASK.md", "a") as f:
        f.write(SWEEP_NOTE.format(what=what))


def relabel(src: Path, dst: Path, salt: str):
    """Copy a trace with session ids replaced by opaque ones (no task names)."""
    with open(src) as f, open(dst, "w") as out:
        for line in f:
            row = json.loads(line)
            row["session_id"] = "s" + hashlib.blake2b((salt + row["session_id"]).encode(), digest_size=6).hexdigest()
            out.write(json.dumps(row, separators=(",", ":")) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--tune", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, required=True)
    ap.add_argument("--speedup", type=float, required=True)
    ap.add_argument("--blocks", type=int, default=12999)
    ap.add_argument("--timing-model", type=Path, default=ROOT / "models/gh200-qwen3-32b-fp8-v4.json")
    ap.add_argument("--untuned-timing", action="store_true", help="replay with the simulator's untuned timing tables instead of a fitted model")
    ap.add_argument("--max-submissions", type=int, default=30)
    ap.add_argument("--minutes", type=int, default=60)
    ap.add_argument("--start-policy", type=Path, help="start policy.py from this file instead of the default (submission 0 is still the default)")
    ap.add_argument("--notes", type=Path, help="notes of an earlier run on earlier traffic, copied in as PREVIOUS_NOTES.md")
    ap.add_argument("--sweep-pack", type=Path, help="folder from scripts/make_sweep_pack.py: heuristic results and a traffic "
                                                    "profile of the tune window, copied into the workspace as sweep/")
    ap.add_argument("--arm", default="kv", choices=list(ARM), help="what the agent may change: eviction, scheduling order, or both")
    ap.add_argument("--objective", default="goodput", choices=["goodput", "latency", "latency_guard", "session", "latency_guard2"],
                    help="what the agent is scored on and what selects its best submission")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    run = args.out.resolve()
    ws, private = run / "ws", run / "private"
    for d in (ws / "bin", ws / "reports", private, run / "submissions"):
        d.mkdir(parents=True, exist_ok=True)
    relabel(args.tune, private / "tune.jsonl", args.name)
    # The held-out window is written by agent/finalize.py after the agent has stopped.
    cfg = {"name": args.name, "tune_trace": str(private / "tune.jsonl"), "heldout_trace": str(private / "heldout.jsonl"),
           "tune_source": args.tune.name, "heldout_source": args.heldout.name, "speedup": args.speedup,
           "blocks": args.blocks, "timing_model": None if args.untuned_timing else str(args.timing_model.resolve()),
           "max_submissions": args.max_submissions, "minutes": args.minutes, "deadline": 4e9, "replay_timeout_s": 300,
           "objective": args.objective, "arm": args.arm, "sweep_pack": str(args.sweep_pack.resolve()) if args.sweep_pack else None}
    (run / "run.json").write_text(json.dumps(cfg, indent=1))
    fill = dict(block=16, blocks=args.blocks, max_submissions=args.max_submissions, minutes=args.minutes,
                goal=GOAL[args.objective], score=SCORE[args.objective])
    pol, sched = ROOT / "kvpolicy/policies", ROOT / "kvpolicy/sched"
    kv_interface = INTERFACE_HEAD.format(
        api=(ROOT / "kvpolicy/api.py").read_text(), lru=(pol / "lru.py").read_text(),
        heap=(pol / "_heap.py").read_text(), output_first=(pol / "output_first.py").read_text())
    sched_api = (ROOT / "kvpolicy/sched_api.py").read_text()
    if args.arm == "kv":
        (ws / "TASK.md").write_text(TASK.format(**fill))
        (ws / "interface.md").write_text(kv_interface)
        shutil.copy(pol / "lru.py", ws / "policy.py")
    elif args.arm == "sched":
        (ws / "TASK.md").write_text(TASK_SCHED.format(common=COMMON.format(**fill), **fill))
        (ws / "interface.md").write_text(INTERFACE_SCHED.format(
            sched_api=sched_api, fcfs=(sched / "fcfs.py").read_text(), sjf=(sched / "sjf.py").read_text()))
        shutil.copy(sched / "fcfs.py", ws / "policy.py")
    else:
        (ws / "TASK.md").write_text(TASK_BOTH.format(common=COMMON.format(**fill), **fill))
        (ws / "interface.md").write_text(kv_interface + INTERFACE_BOTH.format(sched_api=sched_api, joint=JOINT_START))
        (ws / "policy.py").write_text(JOINT_START)
    if args.sweep_pack:
        add_sweep_pack(args.sweep_pack.resolve(), ws, args.arm)
    submit = ws / "bin/submit"
    submit.write_text(f"#!/bin/sh\nexec {PY} {ROOT / 'agent/submit.py'} {run}\n")
    submit.chmod(0o555)
    subprocess.run([str(submit)], check=True, cwd=ws)  # submission 0: the LRU baseline
    if args.start_policy or args.notes:
        # Experiential run: continue from what an earlier run on earlier traffic produced.
        if args.start_policy:
            shutil.copy(args.start_policy, ws / "policy.py")
        if args.notes and args.notes.exists():
            shutil.copy(args.notes, ws / "PREVIOUS_NOTES.md")
        with open(ws / "TASK.md", "a") as f:
            f.write(EXPERIENCE_NOTE)
    print(f"run ready: {run}")


if __name__ == "__main__":
    main()
