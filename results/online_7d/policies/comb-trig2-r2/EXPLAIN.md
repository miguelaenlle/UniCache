# EXPLAIN (ablator)

Start: submission 8, 6400 ms mean latency (baseline LRU+FCFS 7716 ms).
Final: submission 16 = current policy.py, 6380 ms, p99 TTFT 8468 ms (limit 13429).

## Mechanisms (line numbers refer to sub 8's policy.py)

| Mechanism | What it does | Lines (sub 8) | Verdict | Mean with / without |
|---|---|---|---|---|
| Output blocks evicted first | idle blocks of generated tokens go before any prompt block | 43-45 | kept (not re-ablated; sub 1 measured -8.2%) | — |
| Hit tier | prompt blocks hit at least once are evicted only after all never-hit ones | 48-49 | kept (sub 8 vs sub 5 bonus: 6400 vs 6420; vs no protection much worse, see NOTES) | — |
| LRU within tier | oldest idle time evicted first | 45, 49 | kept (core ordering) | — |
| Deeper-first tie-break | on equal idle time, evict deeper blocks first | 45, 49 | removed (sub 16) | 6381 / 6380 |
| HIT_BONUS / TIER / FCFS flags | dead ablation switches | 27-31, 50-51, 110 | removed (sub 14) | no behaviour change |
| Session term in admission | subtract 16 x cached blocks of the request's session from its size | 120-121 | removed (sub 14) | 6400 / 6381 |
| Shortest-uncached-first | non-old requests ranked by prompt tokens not yet computed | 119, 122 | kept (sub 7: FCFS costs +1.7%) | 6420 / 6527 |
| Aging rate | -0.5 tokens of priority per ms waited | 30, 122 | kept (sub 15) | 6381 / 6436 |
| 5 s age cap | requests waiting > 5 s go first, oldest first | 29, 115-117 | kept (not ablated; bounds the tail) | — |
| Counters, stats(), wait tracking | measurement only | 13-25, 35-39, 56-74, 86-106, 127-143 | removed (sub 14) | no behaviour change |

Not done (out of time): ablating the 5 s cap; rounding AGE_RATE was unnecessary (0.5 is already round).
Note: sub 15 (no aging) was inside the 6400 +-1% band, but I restored aging because it cost
55 ms (+0.9%) against sub 14 for one line of code.

## Final policy in plain words
1. Keep a priority queue of idle cache blocks; when space is needed, evict from its front.
2. Blocks holding generated tokens are evicted before any prompt block.
3. Next come prompt blocks that have never been reused, and only then prompt blocks that have been reused at least once.
4. Within each of those three groups, evict the block that has been idle the longest.
5. For admission, any request that has waited more than 5 seconds goes first, oldest first.
6. All other waiting requests are ordered by the number of prompt tokens they still need to compute, minus 0.5 for every millisecond they have waited, smallest first.
