# EXPLAIN (ablator)

Start: submission 11, mean 31377 ms, p99 TTFT 53902 (limit 58344).
Final: submission 20 (= 18), mean **31006 ms**, p99 54736, worst 91476, hit 18.40%.
Baseline (vLLM LRU + FCFS, sub 0): 35774 ms, so the final policy is 13.3% better.

## Mechanisms of the starting policy (sub 11) and verdicts

| Mechanism | What it does | Lines in sub 11 | Verdict | Mean with / without (ms) |
|---|---|---|---|---|
| Output blocks evicted first | idle generated-token blocks go before any prompt block | 52-54, 81 | **kept** | 31404 / 31948 (sub 13 vs 12) |
| Hit bonus in eviction key | prompt block key = idle time + 40 s per past hit | 55-58, 82-88 | **kept** (its core: the jump LRU->hit-weighted was -5.8%, sub 1->6) | measured by the researcher only |
| Cap on hits (MAX_HITS=4) | limits the bonus to 4 hits | 14, 57 | removed | 31409 / 31404 (sub 8 vs 13) |
| Jitter on SJF key | +-32 token noise probe | 17, 39, 129 | removed | 31377 / 31409 (sub 11 vs 8) |
| Stats bookkeeping, EMA, FCFS switch | measurement only | 16, 27-45, 64-78, 91-113, 135-160 | removed (no decision effect) | 31404 / 31404 (sub 13 vs 16, bit-identical) |
| 50 s wait cap | requests waiting >50 s jump to the front in arrival order | 12, 123 | removed | 31404 / 31033 (sub 16 vs 17); p99 53676 -> 55738, worst 66.9 -> 97.5 s |
| Session-resident credit | SJF key subtracts the session's cached blocks x 16 | 27, 47-49, 71-72, 127 | removed | 31033 / 31006 (sub 17 vs 18); p99 55738 -> 54736 |
| Preempted first | preempted requests go to the front in arrival order | 123 | **kept** | 31006 / 32829 (sub 18 vs 19); without it p99 63478, over the limit |
| SJF + aging admission | rest sorted by prompt tokens - 0.2 tokens/ms x wait | 15, 128-133 | **kept** (not re-ablated: with the cap gone, aging is the only guard against starving long prompts) | researcher: FCFS 33322 (sub 6); no aging +1.55 s p99 (sub 7 vs 8) |

Constants: 40 s and 0.2 are already round; no submissions were left to test other values.
Caveat: removing the cap cost tail margin (p99 margin 4.6 s -> 3.6 s; worst TTFT 91 s vs 67 s).
If the new traffic is heavier, the cap is the first thing to put back (it cost ~1% mean here).

## Final policy in plain words

1. When the cache needs room, evict idle blocks that hold generated tokens first, since they are never reused.
2. Then evict idle prompt blocks in order of a score: the time the block went idle plus 40 seconds for every past cache hit it served, lowest score first.
3. So a block that was never reused leaves in least-recently-used order, while each reuse buys it 40 more seconds.
4. Before each pass, put requests that were preempted first, in arrival order.
5. Sort all other waiting requests by prompt length in tokens minus 0.2 times the milliseconds they have waited, smallest first.
6. This serves short prompts first, but every 5 seconds of waiting counts as 1,000 tokens shorter, so long prompts are not starved.
7. Return that order and let the server admit from the front until something does not fit.
