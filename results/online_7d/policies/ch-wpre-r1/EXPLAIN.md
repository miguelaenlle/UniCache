# EXPLAIN: final policy (submission 14 = behaviour of 009)

## Mechanisms in submission 9

| # | Mechanism | What it does | Lines (009) | Verdict | Mean with | Mean without |
|---|-----------|--------------|-------------|---------|-----------|--------------|
| 1 | Counters / stats() | q>32 running, held blocks, head-no-fit, ties, preempted seen | 18-21, 32-34, 58-70, 73-79 | removed | 67698 | 67698 (014) |
| 2 | Held-block tracking | counts non-idle cached blocks (only fed counters) | 17, 25, 30, 40-41 | removed | 67698 | 67698 (014) |
| 3 | LRU eviction via lazy heap | evict oldest-idle block; stale heap entries skipped by stamp | 13-15, 36-37, 42-54 | kept (core) | - | - |
| 4 | Same-time tie-break: later request first | among blocks idle at the same engine time, blocks computed by the later request are evicted first | 16, 26-27, 35, 37 (`-r`) | kept | 67698 | 68578 (000/006/013, +1.3%) |
| 5 | Within-request order tail before head | `seq` in the heap key keeps vLLM's tail-to-head idle order | 31, 37 | kept (part of LRU; not tested separately) | - | - |
| 6 | FCFS admission | waiting queue in arrival order | 71 | kept (all reorderings tried, 002-005, 007, were +3.6% to +16%) | - | - |

Mechanism 4 was not resubmitted: removing it gives exactly plain LRU + FCFS, which the replay
(deterministic) has scored three times at 68578 ms, beyond the 1% tolerance. Shadow counters in
013 show why it helps: on the same idle set, the blocks it saves are mostly deep (>=512) and 32.5%
of them were recomputed later under plain LRU; the blocks it gives up instead are shallow and only
2.5% were hit later. Because a reused prefix block keeps the id of the old request that computed
it, "later request first" amounts to protecting shared, older prefix blocks. The reverse rule
(010) cost +3.6% and turns 21+ goodput -8. Caveat: perturbations of the tie-break order move the
mean about +-1.3% here, so expect a smaller gain on new traffic.

No round-constant step: the final policy has no fitted constants.

## Final policy in plain words

1. Admit waiting requests strictly in arrival order (first come, first served), never reordering or holding any back.
2. Give each request a sequence number the first time one of its blocks is cached.
3. When a cached block becomes idle (no running request holds it), record the time it went idle.
4. To free space, evict the idle block that went idle longest ago (least recently used).
5. When several blocks went idle at the same moment, evict first those computed by the request with the highest sequence number (the most recent request).
6. Among blocks of the same request that went idle at the same moment, keep the server's own order (tail of the prompt before its head).
7. A block that is reused or evicted is no longer idle and drops out of the candidate list until it turns idle again.
8. Final score: 67698 ms mean latency, p99 TTFT 410400 ms (limit 455179 ms), against 68578 ms for plain LRU + FCFS.
