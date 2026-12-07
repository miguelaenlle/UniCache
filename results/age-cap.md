# A waiting-time cap enforced outside the policy: Bailian thinking, 0.16x (simulator, held-out)

Cell: eviction and scheduling, mean latency with the p99 limit; the selected policies of the single-agent runs,
unchanged except for the cap: a request that has waited longer than the cap is admitted first, oldest first.
LRU with first come, first served: goodput 60.3%, mean latency 96.1 s, p99 first-token time
214.2 s, longest first-token time 234.5 s. The caps were scanned on held-out, not chosen on tune.
Mean ± sample SD over the n policies.

| Cap on waiting time | n | Goodput gain | Mean latency | p99 first-token time against LRU's | Longest first-token time against LRU's | Policies within 1.10x of LRU's p99 |
|---|---:|---:|---:|---:|---:|---:|
| none (as tuned) | 6 | +11.3 ± 5.2 pp | -14 ± 5% | 1.63 ± 0.22x | 3.43 ± 1.07x | 0 of 6 |
| 30 s | 6 | +3.5 ± 1.6 pp | -3 ± 1% | 0.99 ± 0.02x | 1.01 ± 0.03x | 6 of 6 |
| 60 s | 6 | +3.7 ± 2.1 pp | -1 ± 2% | 1.04 ± 0.02x | 1.09 ± 0.03x | 6 of 6 |
| 120 s | 6 | +5.1 ± 2.7 pp | -1 ± 2% | 1.07 ± 0.05x | 1.19 ± 0.06x | 4 of 6 |
| 240 s | 6 | +7.9 ± 5.1 pp | -8 ± 6% | 1.19 ± 0.04x | 1.27 ± 0.07x | 0 of 6 |
