# EXPLAIN (ablator)

Start: submission 9, mean 31070 ms, p99 TTFT 51468 (limit 58344). Final: submission 19
(= policy.py), mean 30869 ms, p99 52053, goodput 75.4%, hit 19.5%. Baseline (LRU+FCFS) 35774 ms.
Noise band measured in sub 16: about ±1% mean, ±3k p99 for a neutral change.

## Mechanisms of submission 9

| Mechanism | What it does | Lines (sub 9) | Verdict | Mean with / without |
|---|---|---|---|---|
| Output tier | idle generated-token blocks evicted first | 53-54, 82-88 | kept | 31078 / 31617 (sub 15, +1.7%, p99 +5.2k) |
| Cold first-turn tier | never-hit prompt blocks of a session's 1st request evicted next | 57-60 | kept | part of tiered eviction: subs 6/7 ≥2.8% each |
| Cold multi-turn tier | never-hit blocks of a session's 2nd+ request evicted after those | 57-58, 48-50 | kept | 31425 / 32330 (sub 7 vs sub 4, -2.8%) |
| Hit tier | prompt blocks hit at least once evicted last; LRU inside every tier | 55-56, 64-67 | kept | tiered eviction vs LRU: sub 6, -5.0% |
| Depth split (SHALLOW=32) | first-turn cold blocks deeper than 512 tokens evicted before shallow ones | 11, 60 | **removed** | 31070 / 31195 (sub 17, +0.4%) |
| Session-cache term in SJF | subtracts the session's cached tokens from the prompt | 29, 47, 75-80, 114-117 | **removed** | 31070 / 31078 (sub 11, +0.03%) |
| Diagnostics (regret, waits, counters) | stats only, no effect on decisions | 31-38, 42-44, 91-100, 123-134 | **removed** | identical decisions (sub 16) |
| 40 s hard aging cap (AGE_MS) | requests waiting >40 s jump the queue in arrival order | 7, 111 | **removed** | 31195 / 30695 (sub 18, -1.6%; worst TTFT 61.5k -> 86.7k, p99 still 52.5k) |
| 10% prompt term (1.1×prompt) | inflates the prompt length in the SJF key | 117 | **removed** | 30695 / 30869 (sub 19, +0.6%) |
| Shortest-prompt-first with linear aging (0.25 tokens/ms) | admission key = prompt - 0.25·wait_ms | 8, 118-121 | kept | SJF+aging vs FCFS: about -4.9% (sub 4 vs 6); rate 0.18 / 0.35 both worse (subs 13, 14) |
| Preempted first | preempted requests go first, in queue order | 111 | kept (not tested; needed so preemption does not starve) | n/a |

All removals were within 1% of 31070 and within the p99 limit. Sub 18 (no cap) has the best
mean, but sub 19 differs from it by less than the noise band, so the simpler sub 19 is final.
One thing to watch: without the cap, the single worst TTFT is about 85 s instead of about 60 s.
The p99 is unaffected.

## Final policy in plain words
1. Cached blocks that no running request uses sit in four LRU lists, and evictions always take the oldest block of the first non-empty list.
2. List 1 holds blocks of generated text, which are never reused.
3. List 2 holds prompt blocks that have never been hit and belong to a session's first request.
4. List 3 holds never-hit prompt blocks of a session that has already sent two or more requests.
5. List 4 holds prompt blocks that have been hit at least once; a block that gets hit while idle leaves its list until it is idle again.
6. To count a session's requests, note each new request id that writes prompt blocks for that session.
7. When admitting, put preempted requests first, in queue order.
8. Order everyone else by prompt length in tokens minus 0.25 × milliseconds waited, smallest first.
