# Which lever matters: eviction only, scheduling only, or both (simulator, held-out)

Single agents, 30 submissions and 60 minutes, all scored on mean latency with the p99 limit (p99 first-token
time at most 1.10 times LRU's on the tune window). Each cell: goodput gain over LRU with first come first
served, mean latency change, p99 first-token time against LRU's; mean ± sample SD over n identical runs.
Verdicts compare mean latency (the score): one arm is better if the difference is at least two standard
errors and its mean held-out p99 is within 1.10 times LRU's; the number is the difference in points of LRU's
mean latency (negative: the first-named arm is faster) ± one standard error.

| Trace, load | Eviction only | Scheduling only | Both | Scheduling only against eviction only | Both against eviction only | Both against scheduling only |
|---|---|---|---|---|---|---|
| T#2, 1.0x | +15.5 ± 0.9 pp, -26 ± 1%, 0.57 ± 0.01x (n = 3) | +18.6 ± 9.8 pp, -12 ± 16%, 1.14 ± 0.42x (n = 6) | +19.4 ± 4.9 pp, -25 ± 4%, 0.85 ± 0.37x (n = 6) | eviction better (+14.1 ± 6.7) | level (+0.4 ± 1.8 points of LRU's latency) | level (-13.8 ± 6.9 points of LRU's latency) |
| T#1, 0.6x | +8.6 ± 0.4 pp, -26 ± 3%, 0.57 ± 0.09x (n = 3) | +2.3 ± 1.2 pp, -18 ± 6%, 0.88 ± 0.06x (n = 6) | +10.9 ± 5.5 pp, -34 ± 7%, 0.52 ± 0.12x (n = 6) | eviction better (+7.6 ± 3.2) | both better (-8.1 ± 3.5) | both better (-15.8 ± 4.0) |
| T#3, 1.365x | +2.8 ± 0.9 pp, -8 ± 2%, 0.92 ± 0.02x (n = 3) | +29.7 ± 2.0 pp, -13 ± 11%, 0.88 ± 0.17x (n = 6) | +15.3 ± 7.2 pp, -12 ± 2%, 1.01 ± 0.18x (n = 6) | level (-5.2 ± 4.8 points of LRU's latency) | both better (-3.8 ± 1.2) | level (+1.5 ± 4.8 points of LRU's latency) |
| T#7 (multi-turn only), 0.6x | +1.9 ± 1.9 pp, -10 ± 3%, 0.71 ± 0.09x (n = 3) | +1.3 ± 4.0 pp, -6 ± 10%, 0.90 ± 0.04x (n = 3) | +4.8 ± 5.7 pp, -23 ± 6%, 0.46 ± 0.10x (n = 6) | level (+3.7 ± 6.1 points of LRU's latency) | both better (-12.5 ± 3.1) | both better (-16.3 ± 6.3) |
| FreeInference (coding agents), 3.0x | +0.9 ± 0.4 pp, -3 ± 1%, 0.96 ± 0.01x (n = 3) | +5.5 ± 2.6 pp, -13 ± 10%, 0.82 ± 0.23x (n = 3) | +12.3 ± 13.4 pp, -23 ± 21%, 0.82 ± 0.30x (n = 6) | level (-10.2 ± 5.9 points of LRU's latency) | both better (-20.2 ± 8.6) | level (-10.0 ± 10.4 points of LRU's latency) |
| Chutes (chat), 11.0x | +2.5 ± 1.0 pp, -3 ± 2%, 0.96 ± 0.15x (n = 3) | +10.1 ± 1.1 pp, -5 ± 1%, 0.69 ± 0.05x (n = 3) | +8.8 ± 3.8 pp, -8 ± 2%, 0.68 ± 0.03x (n = 6) | level (-1.6 ± 1.5 points of LRU's latency) | both better (-4.4 ± 1.5) | both better (-2.8 ± 1.0) |
| Bailian coder, 0.13x | +8.3 ± 0.5 pp, -9 ± 0%, 0.89 ± 0.03x (n = 3) | +12.3 ± 3.0 pp, -6 ± 2%, 0.97 ± 0.01x (n = 3) | +17.9 ± 4.1 pp, -13 ± 3%, 0.90 ± 0.04x (n = 6) | eviction better (+3.7 ± 1.4) | both better (-3.6 ± 1.3) | both better (-7.2 ± 1.9) |
| Bailian thinking, 0.16x | +0.9 ± 0.2 pp, -2 ± 0%, 0.98 ± 0.01x (n = 3) | +1.5 ± 4.6 pp, +4 ± 7%, 1.49 ± 0.21x (n = 3) | +11.3 ± 5.2 pp, -14 ± 5%, 1.63 ± 0.22x (n = 6) | level (+5.7 ± 4.1 points of LRU's latency) | level (both faster, -12.4 ± 1.9, but its tail is over the limit) | level (both faster, -18.1 ± 4.5, but its tail is over the limit) |
| Mooncake toolagent, 0.22x | +1.2 ± 0.2 pp, -5 ± 1%, 0.91 ± 0.01x (n = 3) | +6.1 ± 4.5 pp, -11 ± 1%, 0.70 ± 0.32x (n = 3) | +5.5 ± 2.0 pp, -12 ± 4%, 0.74 ± 0.21x (n = 6) | scheduling better (-6.1 ± 0.8) | both better (-7.2 ± 1.7) | level (-1.1 ± 1.8 points of LRU's latency) |

Verdict counts over the nine traces. Scheduling only against eviction only: eviction better: 3, level: 5, scheduling better: 1. Both against eviction only: level: 2, both better: 7. Both against scheduling only: level: 5, both better: 4.
