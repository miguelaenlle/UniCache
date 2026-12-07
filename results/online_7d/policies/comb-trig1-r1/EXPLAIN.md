# EXPLAIN (ablator)

Started from submission 12 (mean 31307 ms, p99 TTFT 54634, limit 58344).
Rule: keep a removal if mean stays within 1% of 31307 and p99 stays within the limit.
Final policy = submission 19 (identical to 17): mean 31612 ms (+0.97%), p99 55927 ms (margin 2.4 s).

## Mechanisms (line numbers refer to the final policy.py)

| Mechanism | What it does | Lines | Verdict | Mean with / without |
|---|---|---|---|---|
| Output-first eviction | Idle output blocks (never reused) are evicted before any prompt block, oldest first | 19, 36-38, 46, 50, 54 | kept | 31307 / 31698 (sub 16, +1.25%) |
| Hit tier | Each past hit of a prompt block (up to 6) delays its eviction by 90 s of idle time | 42-43 | kept (not re-ablated) | 31387 at cap 3 / 31978 at cap 1 (subs 9, 11) |
| Session tier | Blocks of a session that has had >1 request get one more 90 s tier | 23, 26-33, 42 | kept (not re-ablated) | 31387 / 32036 (sub 14, +2.1%, on sub 9) |
| Preempted first | Preempted requests go to the head of the queue, oldest first | 69 | kept | 31612 / 32340 (sub 18, +2.3%) |
| Starvation cap | Requests waiting >35 s go to the head, oldest first | 69-70 | kept (not re-ablated; it bounds p99) | measured by the researcher, subs 1/5 |
| Shortest-first + aging | The rest ordered by remaining prompt tokens minus 0.15 tok per ms waited | 72-73 | kept | aging off cost +2.5% (sub 7) |
| Session-cache discount | Subtracted the session's cached prompt tokens from the admission cost | (deleted) | removed | 31307 / 31612 (sub 17, +0.97%, p99 54.6 -> 55.9 s) |
| Measurement / stats() | Counters, wait histograms, hit rates | (deleted) | removed | no effect on decisions |

Constants (0.15 tok/ms, 35 s, 90 s, cap 6) are already round, so none was refitted.
Caveat: the session-cache discount removal is borderline (0.97% against a 1% rule) and cut the
p99 margin from 3.7 s to 2.4 s. If tail safety matters more than simplicity, put it back
(sub 12) or use sub 9 (HITS_CAP 3, p99 49.6 s, mean 31387).

## The final policy in plain words

1. When the cache needs room, evict idle blocks holding generated output first, oldest first, since output is never reused.
2. Otherwise evict idle prompt blocks in order of a score: the time they became idle plus 90 seconds per "tier".
3. A block earns one tier for every time it has been reused, counting at most six.
4. It earns one more tier if its session has already sent more than one request.
5. The lowest score goes first, so recently used, often-reused and multi-turn blocks stay longest.
6. To order the waiting queue, first put requests that were preempted or have waited over 35 seconds, oldest first.
7. Order everyone else by remaining prompt tokens minus 0.15 tokens per millisecond waited, smallest first.
8. This keeps short prompts moving while making sure no request waits much over 35 seconds.
