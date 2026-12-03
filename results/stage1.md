# Stage 1 results: untuned simulator, train halves

Run 2026-12-03 on the laptop. Simulator: AISim v0.14.0 fork with the eviction hook. Timing is
AISim's untuned H200 tables for Qwen3-32B-FP8, so latency is not to be read here; only hit ratio,
recomputed share and run time are. Cache 1x = 26,434 blocks of 16 tokens (provisional GH200 size).
Load: arrivals as recorded in the UniCache splits (1x), plus T#1 at half rate.

## 1a. Run time

Verdict: a replay takes 4 to 10 s including about 3 s of process start, against minutes before.

| Trace | Requests | Prompt tokens (M) | Replay wall time, LRU via hook (s) | Native LRU (s) | Peak memory (GB) |
|---|---:|---:|---:|---:|---:|
| unicache-t1 | 13,428 | 26.26 | 7.3 | 4.2 | 0.46 |
| unicache-t2 | 5,595 | 7.78 | 4.4 | 3.8 | 0.32 |
| unicache-t3 | 3,469 | 2.22 | 4.4 | 3.8 | 0.29 |
| codeparrot | 2,500 | 1.26 | 3.6 | 4.0 | 0.27 |

Hook check: LRU through the hook gave the same per-request records as the engine's own LRU in 15 of 15 cells.

## 1b. Hit-ratio spread

Verdict: 15 of 15 (trace, load, cache) cells are candidates (spread or OPT - LRU of at least 5 pp).

Token-weighted hit ratio in percent. Spread = best minus worst of the six online policies.
`none` (prefix caching off) is 0.0 in every cell and is left out.

| Trace | Load | Cache | lru | fifo | lfu | lecar | output_first | task_aware | OPT | Recomputed after eviction, LRU (%) | Spread (pp) | OPT - LRU (pp) | Best online | Candidate? |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| unicache-t1 | 1x | 1x | 67.1 | 63.9 | 50.4 | 67.4 | 69.2 | 71.8 | 76.2 | 24.7 | 21.3 | +9.1 | task_aware | yes |
| unicache-t1 | 1x | 0.5x | 34.2 | 30.5 | 35.7 | 34.8 | 35.0 | 36.4 | 44.0 | 57.5 | 5.8 | +9.8 | task_aware | yes |
| unicache-t1 | 1x | 0.25x | 21.5 | 20.0 | 22.0 | 21.8 | 22.2 | 22.2 | 27.6 | 70.3 | 2.3 | +6.1 | output_first | yes |
| unicache-t2 | 1x | 1x | 75.6 | 69.7 | 75.0 | 75.6 | 77.3 | 77.4 | 83.0 | 7.4 | 7.7 | +7.4 | task_aware | yes |
| unicache-t2 | 1x | 0.5x | 69.3 | 59.9 | 66.5 | 69.6 | 71.3 | 71.9 | 79.5 | 13.7 | 12.0 | +10.2 | task_aware | yes |
| unicache-t2 | 1x | 0.25x | 47.0 | 43.4 | 47.3 | 47.3 | 50.3 | 55.1 | 66.8 | 36.0 | 11.7 | +19.8 | task_aware | yes |
| unicache-t3 | 1x | 1x | 30.5 | 28.2 | 33.6 | 30.6 | 36.4 | 36.8 | 51.4 | 20.9 | 8.6 | +20.9 | task_aware | yes |
| unicache-t3 | 1x | 0.5x | 19.7 | 18.1 | 19.8 | 19.9 | 24.4 | 24.7 | 45.3 | 31.8 | 6.6 | +25.7 | task_aware | yes |
| unicache-t3 | 1x | 0.25x | 11.8 | 11.2 | 12.0 | 11.8 | 14.2 | 14.4 | 34.5 | 39.6 | 3.2 | +22.7 | task_aware | yes |
| codeparrot | 1x | 1x | 51.0 | 47.6 | 56.2 | 51.2 | 66.8 | 66.8 | 66.9 | 15.9 | 19.2 | +15.8 | output_first | yes |
| codeparrot | 1x | 0.5x | 31.1 | 30.3 | 37.1 | 31.3 | 42.5 | 42.3 | 62.7 | 35.9 | 12.2 | +31.6 | output_first | yes |
| codeparrot | 1x | 0.25x | 20.3 | 20.1 | 23.4 | 20.4 | 24.9 | 25.2 | 52.0 | 46.7 | 5.1 | +31.8 | task_aware | yes |
| unicache-t1 | 0.5x | 1x | 82.5 | 71.6 | 54.0 | 82.5 | 83.8 | 84.3 | 90.0 | 9.3 | 30.3 | +7.5 | task_aware | yes |
| unicache-t1 | 0.5x | 0.5x | 39.6 | 37.0 | 33.1 | 39.9 | 40.8 | 40.9 | 51.1 | 52.1 | 7.7 | +11.4 | task_aware | yes |
| unicache-t1 | 0.5x | 0.25x | 24.8 | 23.1 | 20.6 | 25.0 | 25.3 | 25.1 | 30.0 | 67.0 | 4.7 | +5.3 | output_first | yes |

Notes:

- `task_aware` is our own rewrite of UniCache's workload-aware idea for this hook (it reads the task label); it is not UniCache's code.
- `output_first` was added because generated tokens are never reused in these replays.
- OPT reads the future from the LRU run of the same cell. It bounds hits, not latency.
- T#1 at 1x is saturated on the untuned timing (LRU mean TTFT 14.6 s; 0.09 s at half rate), and its hit ratio moves with load (67.1% to 82.5%). Load is to be chosen on the tuned simulator.
- Held-out halves are converted but not run yet.
