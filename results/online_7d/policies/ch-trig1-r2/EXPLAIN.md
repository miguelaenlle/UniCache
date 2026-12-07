# EXPLAIN (ablator)

Starting point: submission 10, mean latency 60174 ms, p99 TTFT 488 s (limit 535 s), 107 lines.
Final: submission 16 (policy.py), mean latency 60520 ms (+0.58%), p99 TTFT 488 s, 41 lines.
Sub 10's code is kept in `reports/sub10_policy.py.bak`.

## Mechanisms in submission 10 (line numbers refer to sub 10's policy.py)

| # | Mechanism | What it does | Lines |
|---|-----------|--------------|-------|
| M1 | Output-first eviction | Idle generated-token blocks (never reused) are evicted before any prompt block | 18, 37, 40, 44, 54 |
| M2 | LRU prompt eviction | Idle prompt blocks are evicted oldest-idle first | 19, 37, 41, 45, 54-59 |
| M3 | SJF admission | Waiting requests sorted by estimated uncached prompt tokens, smallest first | 81-82, 87-90 |
| M4 | Session cache credit | The SJF key subtracts the session's cached prompt blocks x16 (needs a per-session block count) | 20, 32-34, 46-50, 85-86 |
| M5 | Age guard | Requests waiting > AGE_MS = 460 s go first, oldest first | 7, 83-84 |
| M6 | Arrival tie-break | Equal keys ordered by first_seen | 87 |
| M7 | Measurement | stats(), _measure, counters, FIFO flag; no effect on decisions | 8, 11-12, 21-29, 62-73, 76-79, 88, 91-93, 96-107 |

## Ablation results (mean latency with / without; limit on p99 TTFT 535 s)

| # | Verdict | With | Without | Submission |
|---|---------|------|---------|------------|
| M4 session credit | removed | 60174 | 60173 (p99 488 s) | 11 |
| M7 measurement | removed | 60173 | 60173 (identical) | 12 |
| M1 output-first eviction | kept | 60173 | 64578 (+7.3%, hit 67.6 -> 65.6%) | 13 |
| M5 age guard | kept | 60173 | 48984 but p99 936 s, OVER the limit | 14 |
| M6 arrival tie-break | removed (stable sort instead) | 60173 | 60173 (identical) | 15 |
| AGE_MS 460 s -> 450 s | rounded | 60173 | 60520 (+0.58%, p99 unchanged) | 16 |
| M3 SJF admission | kept, not re-run | 62648 (sub 7, guard 380 s) | 65819 (sub 6, FIFO + M1) | earlier |
| M2 LRU on prompt blocks | kept, not ablated | it is the base order that M1 extends | n/a | n/a |

Notes:
- M4 changed the mean by 1 ms. Probably the credit almost never changes the order, but this
  was not measured directly.
- The guard (M5) is the price of the tail limit. Pure SJF would cut the mean by 19% but
  starves long prompts during bursts (worst 1399 s). p99 is about AGE_MS + 40 s, so AGE_MS
  is the one fitted knob: 450 s leaves 9% margin on this trace and might not on other traffic.
- 450 s costs 0.35 s of mean against 460 s with no p99 gain. It was kept only because the
  rule asks for round constants within 1%.

## The final policy, in plain words

1. Keep two lists of idle cache blocks, each in the order the blocks became idle: blocks holding generated tokens, and blocks holding prompt tokens.
2. When a block is reused or evicted, take it off its list.
3. When the cache needs room, evict generated-token blocks first, oldest-idle first, because they are never reused.
4. Only when none of those remain, evict prompt blocks, oldest-idle first (plain LRU).
5. Before each forward pass, split the waiting requests into those that have waited more than 450 seconds and the rest.
6. Put the requests that have waited over 450 s first, in arrival order, so no request starves.
7. After them, put the rest by prompt length, shortest first, with ties kept in arrival order.
8. Nothing else is needed: per-session cache credit, learned output lengths and request protection were all measured and gave nothing.
