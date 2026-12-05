# Online serving on the whole Chutes trace (simulator), 8.0x, 13,000 blocks

131 days of real chat traffic in 19 weekly windows; one arrival-rate multiplier for every week, for tuning and for
serving. The policy for week k+1 is tuned by one agent (eviction and scheduling, mean latency with the p99
limit, 20 minutes) on the 3,000 consecutive requests of week k, before its day 6, with the most prompt tokens
per second. It is scored on all of week k+1, replayed on its own from an empty cache.
Totals are over the weeks every repeat of every arm covers, weighted by requests; mean ± sample SD over repeats.
The p99 limit applies on the tuning slice only, relative to the default there. On the slices of weeks 0, 1 and 2
the default is collapsed (p99 first-token time 5,693 s, 502 s and 1,273 s), so the limit constrains nothing for the
policies that serve weeks 1 to 3, the tuned-once policy included; the last column checks the tail on the weeks served.

Weeks in the totals: 1 to 18 (18 weeks, 374,623 requests).

| Arm | n | Goodput | Gain over default | Mean latency | Change | Weeks better than default by 1 pp or more | Weeks worse by 1 pp or more | Weeks with p99 first-token time over 1.10x the default's |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Default throughout (LRU, first come first served) | 1 | 80.2% | | 89.9 s | | | | |
| Tuned once on week 0, kept for weeks 1 to 18 | 3 | 84.0 ± 1.3% | +3.8 ± 1.3 pp | 52.3 ± 1.1 s | -42 ± 1% | 5.7 ± 2.3 | 3.7 ± 6.4 | 3.3 ± 2.3 |
| Re-tuned every week, from the default | 3 | 83.2 ± 0.3% | +3.0 ± 0.3 pp | 68.8 ± 13.8 s | -23 ± 15% | 6.7 ± 0.6 | 0.0 ± 0.0 | 2.0 ± 1.0 |
| Re-tuned every week, from the previous policy and notes | 3 | 83.1 ± 0.4% | +2.9 ± 0.4 pp | 70.7 ± 16.4 s | -21 ± 18% | 6.3 ± 1.5 | 0.7 ± 1.2 | 1.3 ± 0.6 |

## By week: goodput gain over the default, pp (mean over repeats; default goodput and requests in the first rows)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Requests | 29,874 | 43,223 | 39,548 | 49,049 | 28,454 | 28,558 | 20,749 | 19,180 | 20,797 | 21,417 | 13,751 | 17,766 | 12,075 | 12,885 | 9,470 | 3,812 | 1,642 | 2,373 |
| Default goodput, % | 73.3 | 42.2 | 79.5 | 90.6 | 71.0 | 81.3 | 81.5 | 89.0 | 92.2 | 89.7 | 93.9 | 95.3 | 93.2 | 91.2 | 90.6 | 93.4 | 90.7 | 94.4 |
| Tuned once on week 0, kept for weeks 1 to 18 | +9.6 | +22.7 | +1.7 | +0.7 | +1.1 | +3.5 | +0.6 | -0.7 | -0.4 | +0.0 | -1.1 | -0.6 | -0.7 | -0.9 | -1.1 | -0.8 | -0.5 | -0.3 |
| Re-tuned every week, from the default | +9.6 | +10.8 | +2.0 | +1.0 | +1.7 | +3.6 | +1.7 | +0.5 | +0.6 | +0.5 | +0.1 | +0.3 | +0.3 | +0.5 | +0.6 | +0.4 | +0.3 | +0.1 |
| Re-tuned every week, from the previous policy and notes | +9.6 | +9.8 | +2.5 | +0.3 | +1.8 | +4.6 | +1.1 | -0.8 | +0.5 | +1.0 | +0.2 | +0.3 | +0.3 | +0.6 | +0.7 | +0.4 | +0.3 | +0.1 |

## By week: mean latency change against the default, % (mean over repeats)

| | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Tuned once on week 0, kept for weeks 1 to 18 | -37 | -45 | -1 | -1 | -60 | -2 | -3 | +1 | +1 | +0 | +2 | +2 | +1 | +1 | +2 | +1 | +0 | +0 |
| Re-tuned every week, from the default | -37 | -25 | -2 | -1 | -2 | -3 | -4 | -1 | -1 | -1 | -0 | -0 | -0 | -1 | -0 | -0 | -0 | -0 |
| Re-tuned every week, from the previous policy and notes | -37 | -22 | -1 | -1 | -27 | -3 | -4 | +1 | -0 | -2 | -0 | -0 | -0 | -1 | -1 | -0 | -0 | -0 |
