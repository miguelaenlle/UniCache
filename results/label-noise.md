# Session-label noise: the same policy, the same held-out window, session ids renamed

Simulator. Each selected policy is replayed with the original session ids and under 3 relabelings.
"Range within a policy": largest minus smallest goodput over those replays, averaged over the cell's 3 policies
(largest single range in brackets). "SD across repeats": sample SD of goodput over the 3 policies with the
original ids, the spread the result tables report. LRU does not look at session ids; its range should be 0.

| Trace, load | Cell | Policies | Range within a policy, goodput pp | SD across repeats, pp | Range within a policy, mean latency % | Policies whose range exceeds 1 pp |
|---|---|---:|---:|---:|---:|---:|
| T#2, 1.0x | LRU | 1 | 0.00 | | 0.0 | |
| T#2, 1.0x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.7 | 0.0 (max 0.0) | 0 of 3 |
| T#2, 1.0x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 5.7 | 0.0 (max 0.0) | 0 of 3 |
| T#1, 0.6x | LRU | 1 | 0.00 | | 0.0 | |
| T#1, 0.6x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 4.6 | 0.0 (max 0.0) | 0 of 3 |
| T#1, 0.6x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 1.9 | 0.0 (max 0.0) | 0 of 3 |
| T#3, 1.365x | LRU | 1 | 0.00 | | 0.0 | |
| T#3, 1.365x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.2 | 0.0 (max 0.0) | 0 of 3 |
| T#3, 1.365x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 4.8 | 0.0 (max 0.0) | 0 of 3 |
| T#7 (multi-turn only), 0.6x | LRU | 1 | 0.00 | | 0.0 | |
| T#7 (multi-turn only), 0.6x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.8 | 0.0 (max 0.0) | 0 of 3 |
| T#7 (multi-turn only), 0.6x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 8.7 | 0.0 (max 0.0) | 0 of 3 |
| FreeInference (coding agents), 3.0x | LRU | 1 | 0.00 | | 0.0 | |
| FreeInference (coding agents), 3.0x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.7 | 0.0 (max 0.0) | 0 of 3 |
| FreeInference (coding agents), 3.0x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 1.2 | 0.0 (max 0.0) | 0 of 3 |
| Chutes (chat), 11.0x | LRU | 1 | 0.00 | | 0.0 | |
| Chutes (chat), 11.0x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.6 | 0.0 (max 0.0) | 0 of 3 |
| Chutes (chat), 11.0x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 0.2 | 0.0 (max 0.0) | 0 of 3 |
| Bailian coder, 0.13x | LRU | 1 | 0.00 | | 0.0 | |
| Bailian coder, 0.13x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 1.2 | 0.0 (max 0.0) | 0 of 3 |
| Bailian coder, 0.13x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 5.9 | 0.0 (max 0.0) | 0 of 3 |
| Bailian thinking, 0.16x | LRU | 1 | 0.00 | | 0.0 | |
| Bailian thinking, 0.16x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.5 | 0.0 (max 0.0) | 0 of 3 |
| Bailian thinking, 0.16x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 5.7 | 0.0 (max 0.0) | 0 of 3 |
| Mooncake toolagent, 0.22x | LRU | 1 | 0.00 | | 0.0 | |
| Mooncake toolagent, 0.22x | Eviction only, goodput-scored | 3 | 0.00 (max 0.00) | 0.3 | 0.0 (max 0.0) | 0 of 3 |
| Mooncake toolagent, 0.22x | Both, latency with p99 limit | 3 | 0.00 (max 0.00) | 0.7 | 0.0 (max 0.0) | 0 of 3 |
