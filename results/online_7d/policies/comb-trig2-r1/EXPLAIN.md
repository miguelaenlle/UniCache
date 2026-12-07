# EXPLAIN (ablator)

Starting point: submission 8 / 16 policy, mean latency 6148 ms, p99 TTFT 8734 (limit 13429).

## Mechanisms (line numbers refer to policy.py as of submission 8/16)

| # | Mechanism | What it does | Lines |
|---|-----------|--------------|-------|
| M1 | Output-first eviction | idle generated-token blocks are evicted before any prompt block | 54-55, 79-81, 90 |
| M2 | Probation / protected split | prompt blocks never reused are evicted (LRU) before reused ones | 56-59, 91-92 |
| M3 | Multi-session protection | blocks of a session seen with 2+ requests go to protected even with 0 hits | 29-30, 46-50, 56 |
| M4 | Second chance | protected blocks with hits >= 2 (HOT_HITS) are skipped once at the LRU end | 8, 57, 94-108 |
| M5 | Age cap | requests waiting > 8 s (AGE_CAP_MS) or preempted go first, in arrival order | 6, 138-145 |
| M6 | Shortest-first admission | the rest sorted by prompt tokens | 146-149 |
| M7 | Cache-aware SJF key | subtracts 16 x the session's cached prompt blocks from the prompt length | 27, 43-44, 72-78, 147-148 |
| -- | Measurement only | all_idle, _measure, counters, stats(): no decision uses them | 31-39, 84-89, 112-133, 151-158 |

## Ablation results (mean latency; replay is deterministic, so small differences are real)

| Mechanism | Verdict | With | Without | Evidence |
|-----------|---------|------|---------|----------|
| M1 output-first | kept | 6148 | 6384 (+3.8%) | sub 18 |
| M2 probation/protected | kept (not re-ablated; adding it gave -9.1%) | 6482 | 7132 | subs 2 -> 3 |
| M3 multi-session protection | kept | 6148 | 6399 (+4.1%, hit 32 -> 21%) | sub 17 |
| M4 second chance, HOT_HITS=2 | kept (3: 6175, 1: 6212) | 6148 | 6482 | subs 6 -> 7, 8, 9 |
| M5 age cap 8 s | kept: required for the p99 limit | 6148 | 6012 but p99 29.7 s, illegal | sub 11 |
| M6 shortest-first | kept (adding it with M1 gave -7.1%) | 7166 | 7716 | sub 1 |
| M7 cache-aware SJF key | **removed** (within 1%) | 6148 | 6179 (+0.5%) | subs 10, 19 |
| measurement code | **removed** (inert) | - | - | sub 19 = sub 10 exactly |

Constants are already round (8000 ms, 2 hits); the cap curve was flat at 6 s (6150) vs 8 s
(6148), so I did not spend a submission on it. Final: submission 19, 6179 ms, p99 TTFT 8810 ms
(limit 13429), 76 lines, down from 158.
Cost of M7's removal: turns 6-20 goodput falls (95% -> 72% in sub 10); the mean barely moves.

## The final policy in plain words

1. Keep idle cache blocks in three lists, each in the order they became idle: generated-token blocks, "probation" prompt blocks, and "protected" prompt blocks.
2. A prompt block is protected if it has been reused at least once, or if its session has already sent two or more different requests; otherwise it goes to probation.
3. When room is needed, evict generated-token blocks first, then probation blocks, then protected blocks, oldest first within each list.
4. A protected block that was reused two or more times is skipped once when it reaches the front, and moves to the back of the protected list without its pass.
5. If every remaining protected block was just skipped, evict them in order anyway.
6. A block that is reused leaves all lists until it goes idle again.
7. Before each pass, put requests that were preempted or have waited more than 8 seconds first, oldest first.
8. Order all other waiting requests by prompt length, shortest first.
