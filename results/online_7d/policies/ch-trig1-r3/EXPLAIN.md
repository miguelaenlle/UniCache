# EXPLAIN (ablator)

Starting point: policy.py = submission 13, mean latency 57494 ms, TTFT p99 519.0 s (limit 534.6 s).

## Mechanisms (line numbers in submission 13's policy.py)

| # | Mechanism | What it does | Lines |
|---|-----------|--------------|-------|
| M1 | Output-first eviction | Idle generated-token blocks are kept in their own list and evicted before any prompt block, oldest first | 21, 37-39, 47, 51, 54 |
| M2 | LRU for prompt blocks | Prompt blocks are evicted in order of the time they became idle (heap with lazy deletion) | 22-24, 40-43, 46, 50, 55-61 |
| M3 | Hit bonus (30 s) | A prompt block that has been hit counts as idle 30 s later than it is | 15, 42 |
| M4 | Shortest-prompt-first admission | Waiting requests sorted by prompt length, shortest first | 79-86 |
| M5 | Age cap (510 s) | Requests waiting more than 510 s go first, in arrival order | 14, 81 |
| M6 | Preempted-first | Preempted requests go to the aged group too | 81 |
| M7 | Measurement (stats) | Counters for admissions, aged admissions, queue length; no effect on decisions | 25-33, 65-78 |

## Ablation results (mean latency, TTFT p99; limit 534.6 s)

| # | Verdict | With | Without | Source |
|---|---------|------|---------|--------|
| M6 + M7 | removed | 57494 ms, 519.0 s (sub 13) | 57494 ms, 519.0 s (sub 17), identical | ablation |
| M3 hit bonus | removed | 57494 ms, 519.0 s (sub 17) | 57329 ms, 518.5 s (sub 18), -0.3% | ablation; at cap 470 s it was worth 1.0% (sub 15), so its effect is within noise |
| M2 heap -> ordered dict | simplified | 57329 ms (sub 18) | 57329 ms (sub 19), identical | once the bonus is gone, the heap is the same as plain LRU |
| M1 output-first | kept | 61592 ms (sub 7) | 64852 ms (sub 2), +5.3% | researcher's subs at cap 430 s; not re-ablated (too large to lose) |
| M4 + M5 SJF with age cap | kept | 64852 ms (sub 2, cap 430 s) | 70893 ms (sub 0, FCFS) | researcher's subs |
| M5 cap value 510 s | kept | 57494 ms (510 s) | 58166 ms (505 s), 59035 (490 s), 59020 (470 s) | researcher; 500 s would be a rounder number, but 505 s already costs 1.2%. SJF with no cap was never run; the cap is what bounds p99 |

Final: sub 19, 57329 ms (-19.1% vs baseline 70893 ms), p99 518.5 s, 16.1 s (3%) under the limit.
Code went from 86 to 48 lines: no heap, no stamps, no counters, one constant.
Caveat: the 510 s cap was tuned against this trace's p99 limit. On new traffic the 3% margin
could be lost; a cap of 470 s (59.0 s mean, 487 s p99) is the safer choice.

## The final policy in plain words

1. Keep two lists of idle cached blocks, both oldest-idle first: blocks holding generated tokens, and blocks holding prompt tokens.
2. When a block becomes idle, put it at the end of its list. When a request reuses it or it is evicted, take it out.
3. When the cache needs n blocks, evict the oldest generated-token blocks first, since these are never reused.
4. Only if there are not enough of those, evict the oldest idle prompt blocks.
5. Before each forward pass, split the waiting requests in two: those that have waited more than 510 seconds, and the rest.
6. Put the long-waiting group first, in arrival order.
7. Put the rest after them, sorted by prompt length, shortest first.
8. Use nothing else: no session ids, no hit counts, no output-length guesses.
