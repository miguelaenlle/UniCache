# EXPLAIN (ablator)

Starting point: submission 12, mean latency 59741 ms, p99 TTFT 494.8 s (limit 534.6 s).

## Mechanisms in sub-12 policy.py
| # | Mechanism | What it does | Lines (sub 12) |
|---|-----------|--------------|----------------|
| M1 | Output tier | Idle blocks holding generated tokens are evicted first (LRU among them) | 22, 51-52, 77 |
| M2 | LRU over prompt blocks | Then idle prompt blocks are evicted oldest-idle first (hit/never-hit split already off) | 24, 53-54, 58-61, 83 |
| M3 | Shortest-uncached-first admission | Waiting requests ordered by prompt tokens minus cached tokens | 121-128 |
| M4 | Session cache estimate | The "minus 16 x cached prompt blocks of the same session" part of M3 (on_cached/on_evicted bookkeeping) | 25, 41-44, 68-74, 126 |
| M5 | Age cutoff 480 s | Requests waiting > 480 s go first, oldest first | 14, 119-124 |
| M6 | Queue-formed trigger | Until the admission-rate estimator has seen a queue, cutoff = 0 (pure FCFS) | 93-112, 118-120 |
| -- | Dead / measurement code | probe tier (SPLIT_HIT=False), multi/first_req, victims, allidle, _observe stats, stats() | many |

## Ablation results (mean latency; with / without the mechanism)
| # | Verdict | With | Without | Evidence |
|---|---------|------|---------|----------|
| M6 queue-formed trigger + all measurement/dead code | removed | 59741 (sub 12) | 59741 (sub 17) | identical to the ms, p99 494.8 s both |
| M4 session cache estimate | removed | 59741 (sub 17) | 59740 (sub 18) | -1 ms; the code to track it was deleted too |
| M1 output tier | kept | 59740 (sub 18) | 62569 (sub 19) | +4.7%, hit ratio -2.0 pt, p99 512.5 s |
| M2 LRU on prompt blocks (no hit/never-hit split) | kept (from researcher) | 59741 (sub 12) | 60964 with split (sub 11) | split costs 2% at a fixed cutoff |
| M3 exact shortest-first | kept (from researcher) | 59741 (sub 12) | 65819 FCFS (sub 13); 62565 bucketed (sub 14) | the queue order accounts for about 9 of the 15.7 points of gain |
| M5 480 s age cutoff | kept, not ablated | - | - | it bounds the tail; plain SJF would starve long prompts. 480 is already round |

Final check (sub 20, the last submission = final policy.py): mean 59740 ms, p99 TTFT 494.8 s (limit 534.6 s), goodput 79.57%.
The policy is now 50 lines with no fitted constant except 480 s.

## The final policy in plain words
1. Keep idle cached blocks in two lists, each ordered by when the block became idle: blocks holding generated (output) tokens, and blocks holding prompt tokens.
2. A prompt block that gets reused leaves the idle list, and it rejoins at the back when it goes idle again.
3. When the cache needs room, evict the oldest idle output blocks first, because they are never reused.
4. Only when no idle output blocks remain, evict the oldest idle prompt blocks (plain LRU).
5. Before every forward pass, put first any waiting request that has waited more than 480 seconds, oldest first.
6. Order all other waiting requests by prompt length, shortest first.
7. Nothing else is needed: estimates of cached prefixes, session tracking, hit counts and load-scaled cutoffs did not change the score.
8. Risk: the 480 s cutoff is absolute and was fitted to this traffic. On much lighter traffic it may never fire, so long prompts rely on the queue draining.
