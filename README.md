# kv-sim2real: KV eviction policies on a fast simulator

This branch (`experiment/aisim-kv-sim2real`) is separate from the rest of the
UniCache repository: it shares no files with `main`. It holds a fresh setup for
testing prefix-cache (KV) eviction policies on NVIDIA's AISim simulator, with
the goal of checking the simulator's predictions on a real GH200.

Status, 2026-12-03: Stage 1 is done (simulator only, timing not tuned yet).
Results are in [results/stage1.md](results/stage1.md). Nothing has run on a GPU.

## What is here

| Path | What it is |
|---|---|
| `setup.sh` | Clones AISim v0.14.0, applies the hook patch, builds it into `aisim/` (about 5 minutes) |
| `aisim-kv-evict-hook.patch` | Our change to AISim: an eviction hook in its vLLM block pool. One new Rust file plus small edits to seven files |
| `kvpolicy/api.py` | The policy interface: `on_cached`, `on_idle`, `on_hit`, `on_evicted`, `select_victims` |
| `kvpolicy/entry.py` | Bridge between the simulator's hook and a policy object; also counts recomputed blocks |
| `kvpolicy/policies/` | `lru`, `fifo`, `lfu`, `lecar`, `output_first`, `task_aware`, `opt` |
| `scripts/convert_unicache.py` | Converts UniCache agent splits to AISim's Mooncake trace format |
| `scripts/run_replay.py` | Runs one replay (trace × policy × cache size) and writes `summary.json` |
| `scripts/screen.py` | Runs all policies over traces and cache sizes |
| `scripts/stage1_tables.py` | Builds `results/stage1.md` from the screen's CSV files |
| `traces/` | UniCache mixes T#1–T#3 and CodeParrot, train and held-out halves, already converted |
| `results/` | Stage 1 tables and the CSV files behind them |

Not in the branch: the AISim checkout (`aisim/`, rebuilt by `setup.sh`) and the
replay outputs (`runs/`).

## Set up and run

Needs git, [uv](https://docs.astral.sh/uv/), a Rust toolchain and a C compiler.
Tested on macOS (Apple Silicon) only.

```bash
./setup.sh
aisim/python/aisim/.venv/bin/python scripts/run_replay.py \
  --trace traces/unicache-t2.train.jsonl --policy lru --out runs/try/lru
aisim/python/aisim/.venv/bin/python scripts/run_replay.py \
  --trace traces/unicache-t2.train.jsonl --policy path/to/my_policy.py --out runs/try/mine
```

A replay takes 4 to 10 seconds. `--policy` takes a built-in name, a path to a
file that defines a `Policy` class, `native` (the engine's own LRU, no hook) or
`none` (prefix caching off). `--blocks` sets the cache size and `--speedup`
scales the arrival rate.

The whole Stage 1 screen (4 traces × 3 cache sizes × 9 policies):

```bash
aisim/python/aisim/.venv/bin/python scripts/screen.py --tag stage1-x1 --traces traces/*.train.jsonl
```

## Writing a policy

Subclass `kvpolicy.api.Policy` in a file and name the class `Policy`. The
smallest useful example is [kvpolicy/policies/lru.py](kvpolicy/policies/lru.py).

- A block is evictable only while no request holds it (between `on_idle` and
  the next `on_hit`). `select_victims(n, now)` returns up to `n` ids of such
  blocks; anything else is rejected and the engine's own order fills in.
- The policy is asked only when the cache needs room. It cannot evict early.
- Evicting a block in the middle of a prefix makes the blocks after it
  unreachable until they are evicted too.
- A policy sees past and current cache events only. `opt` reads the future from
  a reference run and `task_aware` reads task labels; both are baselines for
  measuring headroom, not something an agent may be given.

## Serving configuration being modeled

One worker, one GH200, Qwen3-32B-FP8, upstream vLLM, 16-token blocks, 32 running
sequences, 8,192 tokens per pass, FCFS. The cache size in the scripts
(26,434 blocks) is a placeholder until it is read from a real vLLM start-up log.

## Known limits

- Timing is AISim's untuned H200 tables. Read hit ratio and run time from the
  current results, not latency or goodput.
- Generated tokens are never reused by the next turn: the next prompt comes
  from the trace, not from what the engine generated.
- Think times follow UniCache's lognormal parameters but are drawn here, so
  they are not UniCache's exact values.
- `task_aware` is a rewrite of UniCache's workload-aware idea for this hook, not
  UniCache's code. Its numbers are not UniCache's.

## Next

Stage 2 measures engine step times on the GH200 and fits the simulator's
timing. Stage 3 replays 3 traces × 3 policies on the GPU and compares.
