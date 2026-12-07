# EXPLAIN (ablator)

Starting point: submission 15 (= 16), mean latency 6310 ms, p99 TTFT 7874 (limit 13429).

## Mechanisms (line numbers refer to policy.py of submission 15)

| # | Mechanism | What it does | Lines |
|---|-----------|--------------|-------|
| M1 | Output tier | Idle blocks holding generated tokens are evicted first (oldest idle first) | 72-73, 116-117 |
| M2 | Multi-session cold tier | Never-hit prompt blocks of sessions seen with >= 2 requests go next | 63-69, 76-77, 118-121 |
| M3 | Single cold tier | Other never-hit prompt blocks go next | 80-81, 137-140 |
| M4 | Hot tier | Prompt blocks hit at least once are evicted last | 74-75, 141-144 |
| M5 | Insertion-ordered LRU | Each tier is a dict in idle order; a hit removes the block from its tier | 83-97 |
| M6 | FCFS admission | `order` returns arrival order | 161-162 |
| D  | Dead code | SJF + aging (AGE_MS), session discount, DEPTH_SPLIT, HOT_RATIO, sess_blocks; all disabled | 8-11, 98-104, 122-136, 163-178 |
| S  | Measurement | stats() counters (waits, head ages, hot occupancy) | 15-29, 41-58, 107-115, 149-160, 180-193 |

## Ablation results (mean latency with -> without; baseline LRU+FCFS 7716 ms)

| Mechanism | Verdict | With | Without | Source |
|-----------|---------|------|---------|--------|
| D dead code + S measurement | removed | 6310 | 6310 | sub 17 (and 16) |
| M1 separate output tier | removed (merged into the first tier with M2) | 6310 | 6310 | sub 17 |
| M1' output blocks evicted first at all | kept | 6310 | 6838 (+8.4%) | sub 19 |
| M2 multi-session never-hit blocks first | kept | 6310 | 6391 (+1.3%) | sub 12 vs 15 (researcher) |
| M4 hit blocks protected (evicted last) | kept | 6310 | 7389 (+17.1%) | sub 18 |
| M6 FCFS instead of SJF + aging | kept (simpler) | 6391 (FCFS) | 6386 (SJF) | sub 12 vs 6 (researcher); FCFS has lower p99 |

Not tested (no budget left): the ">= 2 requests" threshold (2 is already the smallest round value),
and treating M3 as plain LRU merged with M2 (equivalent to removing M2, measured above).
The final policy (sub 20) scored 6310 ms, p99 TTFT 7874 ms, the same as sub 15. It is about 50 lines, down from 193.

## Final policy in plain words

1. Admit waiting requests in arrival order. Do not reorder the queue.
2. Sort idle cache blocks into three groups and evict from the first non-empty group, oldest idle first.
3. Group 1 (evict first): blocks holding generated tokens, and prompt blocks that were never reused
   if they belong to a session that has already sent two or more requests.
4. Group 2: other prompt blocks that have never been reused.
5. Group 3 (evict last): prompt blocks that have been reused at least once.
6. A block that gets reused leaves its group, and when it goes idle again it joins group 3.
7. Count a session's requests by watching which request computes its prompt blocks.
8. Why: reused blocks are worth much more than any others (+17% latency without group 3), and generated-token blocks are never
   reused (0 hits, sub 16). Group 1 for multi-turn blocks gains 1.3%, but why is not understood (first hits fell, prefill work was unchanged).
