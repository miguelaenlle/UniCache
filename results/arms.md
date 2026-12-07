# Experiment 1: what the agent may edit, and which score it optimises

Simulator, held-out window, whole replay. Each cell: identical repeats of one single-agent run (30 submissions,
60 minutes), policy selected by its own tune score. Gains are against LRU eviction with first come, first served
admission; mean ± sample SD over runs. Worst class: the largest goodput loss in any prompt-length or turn class.

## T#1 held-out, 13,000 blocks, 0.5x

LRU with first come, first served: goodput 81.8%, mean latency 1,729 ms, p99 first-token time 2.1 s, worst 2.8 s. Output first: +1.2 pp goodput, -3% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +2.8 ± 1.9 pp | -8.5 ± 3.4% | 1.3 ± 0.2 s | 2.0 ± 0.4 s | +0.3 ± 1.1 pp | +1.1 ± 1.0 pp | 26.3 ± 1.9 |
| Eviction only | goodput | yes | 3 | +3.4 ± 0.3 pp | -9.1 ± 1.5% | 1.2 ± 0.1 s | 1.8 ± 0.2 s | +1.6 ± 0.0 pp | +1.9 ± 0.3 pp | 24.7 ± 1.5 |
| Eviction only | latency | no | 3 | +1.5 ± 0.8 pp | -5.4 ± 1.5% | 1.3 ± 0.1 s | 2.1 ± 0.3 s | -0.3 ± 0.5 pp | -0.1 ± 1.5 pp | 23.3 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +2.5 ± 0.4 pp | -7.6 ± 1.4% | 1.3 ± 0.2 s | 2.0 ± 0.2 s | +0.7 ± 0.6 pp | +1.7 ± 0.5 pp | 25.0 ± 3.0 |
| Scheduling only | goodput | no | 3 | +15.1 ± 1.1 pp | +726.1 ± 640.4% | 420.4 ± 603.3 s | 1072.7 ± 337.1 s | -4.5 ± 6.4 pp | +9.2 ± 4.3 pp | 23.3 ± 4.0 |
| Scheduling only | latency | no | 3 | -0.3 ± 0.2 pp | -1.1 ± 1.8% | 1.6 ± 0.3 s | 14.6 ± 5.2 s | -1.6 ± 0.9 pp | +0.1 ± 0.1 pp | 25.7 ± 3.2 |
| Scheduling only | latency_guard | no | 6 | -0.4 ± 0.6 pp | -0.8 ± 1.2% | 1.8 ± 0.3 s | 6.3 ± 1.3 s | -2.0 ± 1.1 pp | +0.1 ± 0.1 pp | 22.2 ± 2.9 |
| Both | goodput | no | 3 | +13.6 ± 1.2 pp | +171.4 ± 306.4% | 195.6 ± 334.9 s | 340.9 ± 558.9 s | +0.7 ± 2.5 pp | +4.5 ± 4.8 pp | 28.0 ± 2.6 |
| Both | latency | no | 3 | +2.6 ± 0.7 pp | -8.8 ± 2.1% | 1.2 ± 0.2 s | 5.8 ± 1.9 s | +0.5 ± 0.9 pp | +1.7 ± 0.2 pp | 25.3 ± 1.2 |
| Both | latency | yes | 3 | +3.3 ± 1.4 pp | -8.5 ± 1.5% | 1.6 ± 0.5 s | 7.0 ± 2.4 s | +0.3 ± 0.7 pp | +1.9 ± 0.3 pp | 25.7 ± 2.5 |
| Both | latency_guard | no | 6 | +2.6 ± 1.3 pp | -8.0 ± 3.1% | 1.4 ± 0.2 s | 4.0 ± 1.8 s | +0.2 ± 1.0 pp | +1.4 ± 0.7 pp | 24.7 ± 2.2 |

## T#1 held-out, 13,000 blocks, 0.6x

LRU with first come, first served: goodput 55.1%, mean latency 3,674 ms, p99 first-token time 10.1 s, worst 12.2 s. Output first: +2.4 pp goodput, -5% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +8.5 ± 3.8 pp | -28.0 ± 6.5% | 5.6 ± 0.9 s | 6.8 ± 1.8 s | +1.3 ± 1.1 pp | +3.9 ± 0.7 pp | 26.3 ± 1.9 |
| Eviction only | goodput | yes | 3 | +9.8 ± 0.7 pp | -26.5 ± 1.8% | 6.3 ± 1.1 s | 8.3 ± 1.7 s | +2.2 ± 0.6 pp | +4.4 ± 0.5 pp | 24.7 ± 1.5 |
| Eviction only | latency | no | 3 | +6.6 ± 1.6 pp | -21.6 ± 7.7% | 7.0 ± 2.3 s | 8.4 ± 2.4 s | +1.2 ± 0.8 pp | +2.6 ± 0.7 pp | 23.3 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +8.6 ± 0.4 pp | -25.8 ± 3.3% | 5.7 ± 0.9 s | 7.9 ± 2.3 s | +1.5 ± 0.4 pp | +4.2 ± 0.2 pp | 25.0 ± 3.0 |
| Scheduling only | goodput | no | 3 | +41.5 ± 1.1 pp | +521.1 ± 547.8% | 924.5 ± 545.4 s | 1208.7 ± 530.3 s | +5.5 ± 8.9 pp | +17.9 ± 5.2 pp | 23.3 ± 4.0 |
| Scheduling only | latency | no | 3 | +9.4 ± 4.4 pp | -23.0 ± 4.2% | 16.9 ± 5.2 s | 41.7 ± 20.1 s | +0.2 ± 2.2 pp | +4.1 ± 0.8 pp | 25.7 ± 3.2 |
| Scheduling only | latency_guard | no | 6 | +2.3 ± 1.2 pp | -18.2 ± 6.5% | 8.9 ± 0.7 s | 13.0 ± 4.2 s | -3.1 ± 2.0 pp | +3.1 ± 1.1 pp | 22.2 ± 2.9 |
| Both | goodput | no | 3 | +34.3 ± 6.5 pp | +121.9 ± 262.4% | 302.2 ± 471.6 s | 454.5 ± 654.9 s | +7.1 ± 2.3 pp | +10.0 ± 9.4 pp | 28.0 ± 2.6 |
| Both | latency | no | 3 | +8.7 ± 1.4 pp | -32.0 ± 2.0% | 6.5 ± 1.8 s | 12.7 ± 5.9 s | +1.7 ± 1.3 pp | +5.1 ± 0.1 pp | 25.3 ± 1.2 |
| Both | latency | yes | 3 | +11.3 ± 6.5 pp | -33.3 ± 6.1% | 6.7 ± 1.3 s | 10.7 ± 4.6 s | +1.4 ± 1.2 pp | +5.6 ± 1.1 pp | 25.7 ± 2.5 |
| Both | latency_guard | no | 6 | +10.9 ± 5.5 pp | -34.0 ± 7.3% | 5.2 ± 1.2 s | 6.6 ± 2.0 s | +1.4 ± 1.0 pp | +5.1 ± 0.6 pp | 24.7 ± 2.2 |

## T#2 held-out, 8,000 blocks, 1.0x

LRU with first come, first served: goodput 61.7%, mean latency 5,347 ms, p99 first-token time 9.8 s, worst 10.3 s. Output first: +7.5 pp goodput, -14% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +16.0 ± 0.7 pp | -26.1 ± 0.8% | 5.6 ± 0.2 s | 6.1 ± 0.2 s | +0.7 ± 0.1 pp | +5.6 ± 3.1 pp | 23.7 ± 1.5 |
| Eviction only | goodput | yes | 3 | +16.2 ± 0.6 pp | -26.5 ± 0.4% | 5.5 ± 0.1 s | 6.0 ± 0.2 s | +0.9 ± 0.2 pp | +7.5 ± 0.4 pp | 18.7 ± 5.0 |
| Eviction only | latency | no | 3 | +16.1 ± 0.7 pp | -26.5 ± 0.6% | 5.5 ± 0.0 s | 6.0 ± 0.1 s | +0.7 ± 0.2 pp | +7.4 ± 0.4 pp | 26.3 ± 2.1 |
| Eviction only | latency_guard | no | 3 | +15.5 ± 0.9 pp | -25.8 ± 0.8% | 5.5 ± 0.1 s | 6.1 ± 0.2 s | +0.6 ± 0.2 pp | +6.5 ± 1.1 pp | 23.0 ± 1.7 |
| Scheduling only | goodput | no | 3 | +36.3 ± 0.6 pp | -1.9 ± 14.8% | 95.9 ± 108.7 s | 250.9 ± 58.9 s | +1.0 ± 0.2 pp | +3.6 ± 1.9 pp | 17.3 ± 4.0 |
| Scheduling only | latency | no | 3 | +30.6 ± 1.9 pp | -11.6 ± 3.9% | 48.1 ± 18.9 s | 170.9 ± 21.3 s | +0.9 ± 0.2 pp | +1.5 ± 1.5 pp | 22.7 ± 4.0 |
| Scheduling only | latency_guard | no | 6 | +18.6 ± 9.8 pp | -11.7 ± 16.3% | 11.2 ± 4.2 s | 12.2 ± 3.4 s | -1.0 ± 3.1 pp | +0.9 ± 0.5 pp | 25.3 ± 2.4 |
| Both | goodput | no | 3 | +36.7 ± 0.4 pp | +11.0 ± 36.5% | 176.1 ± 109.5 s | 315.6 ± 284.9 s | +0.5 ± 0.3 pp | +7.2 ± 0.2 pp | 23.3 ± 4.5 |
| Both | latency | no | 3 | +29.7 ± 3.9 pp | -22.4 ± 2.5% | 24.0 ± 8.5 s | 132.6 ± 80.2 s | +0.8 ± 0.0 pp | +6.3 ± 1.7 pp | 27.3 ± 2.1 |
| Both | latency | yes | 3 | +32.9 ± 4.3 pp | -36.3 ± 13.0% | 12.1 ± 9.3 s | 38.3 ± 43.0 s | +0.6 ± 0.3 pp | +3.5 ± 7.0 pp | 27.0 ± 2.0 |
| Both | latency_guard | no | 6 | +19.4 ± 4.9 pp | -25.5 ± 4.3% | 8.4 ± 3.6 s | 15.1 ± 17.1 s | +0.8 ± 0.3 pp | +6.6 ± 2.1 pp | 26.8 ± 1.2 |
| Both | session | no | 3 | +23.6 ± 8.5 pp | +60.3 ± 72.9% | 106.8 ± 85.0 s | 226.7 ± 75.8 s | -4.9 ± 9.8 pp | +7.2 ± 0.6 pp | 24.3 ± 1.5 |

## T#3 held-out, 13,000 blocks, 1.365x

LRU with first come, first served: goodput 33.9%, mean latency 10,102 ms, p99 first-token time 15.9 s, worst 16.3 s. Output first: +3.1 pp goodput, -8% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +3.3 ± 0.7 pp | -8.9 ± 0.9% | 14.3 ± 0.2 s | 15.2 ± 0.2 s | +0.0 ± 0.0 pp | +6.1 ± 0.6 pp | 23.0 ± 3.0 |
| Eviction only | goodput | yes | 3 | +3.0 ± 1.0 pp | -7.9 ± 1.6% | 14.5 ± 0.3 s | 15.5 ± 0.3 s | +0.0 ± 0.0 pp | +5.2 ± 2.0 pp | 20.3 ± 3.1 |
| Eviction only | latency | no | 3 | +3.2 ± 0.3 pp | -8.4 ± 0.2% | 14.4 ± 0.1 s | 15.3 ± 0.2 s | +0.0 ± 0.0 pp | +6.1 ± 1.0 pp | 22.7 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +2.8 ± 0.9 pp | -7.9 ± 1.5% | 14.5 ± 0.3 s | 15.4 ± 0.4 s | +0.0 ± 0.0 pp | +4.9 ± 1.7 pp | 24.7 ± 3.2 |
| Scheduling only | goodput | no | 3 | +61.9 ± 0.2 pp | +58.7 ± 81.4% | 342.9 ± 264.5 s | 437.5 ± 319.8 s | +3.8 ± 0.0 pp | +1.4 ± 0.4 pp | 22.0 ± 2.6 |
| Scheduling only | latency | no | 3 | +45.8 ± 11.7 pp | -25.0 ± 8.9% | 57.1 ± 44.0 s | 94.1 ± 74.3 s | +2.2 ± 1.5 pp | +0.6 ± 1.0 pp | 23.0 ± 3.6 |
| Scheduling only | latency_guard | no | 6 | +29.7 ± 2.0 pp | -13.1 ± 11.5% | 13.9 ± 2.7 s | 14.8 ± 1.9 s | +2.2 ± 0.8 pp | +0.3 ± 0.3 pp | 22.8 ± 3.5 |
| Both | goodput | no | 3 | +62.1 ± 1.0 pp | +69.4 ± 71.9% | 431.3 ± 243.1 s | 555.5 ± 302.7 s | +3.8 ± 0.0 pp | +5.3 ± 0.7 pp | 20.0 ± 3.0 |
| Both | latency | no | 3 | +47.5 ± 5.3 pp | -23.8 ± 1.2% | 64.4 ± 7.3 s | 98.8 ± 65.8 s | +2.5 ± 0.5 pp | +6.9 ± 0.7 pp | 26.7 ± 1.5 |
| Both | latency | yes | 3 | +33.7 ± 27.0 pp | -18.7 ± 9.1% | 51.6 ± 32.4 s | 118.2 ± 89.2 s | +1.6 ± 2.0 pp | +7.5 ± 0.8 pp | 23.0 ± 5.0 |
| Both | latency_guard | no | 6 | +15.3 ± 7.2 pp | -11.6 ± 1.9% | 16.0 ± 2.8 s | 19.5 ± 8.7 s | +1.0 ± 0.6 pp | +6.0 ± 0.9 pp | 24.5 ± 2.9 |
| Both | latency_guard2 | no | 3 | +29.7 ± 12.8 pp | -24.0 ± 15.5% | 13.5 ± 0.5 s | 18.8 ± 8.1 s | +1.6 ± 0.5 pp | +6.6 ± 0.9 pp | 25.7 ± 3.5 |
| Both | session | no | 3 | +50.6 ± 1.2 pp | +16.6 ± 15.3% | 163.0 ± 31.8 s | 225.1 ± 13.9 s | +3.8 ± 0.0 pp | +8.6 ± 0.4 pp | 21.7 ± 1.2 |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.5x

LRU with first come, first served: goodput 82.1%, mean latency 1,324 ms, p99 first-token time 1.2 s, worst 2.2 s. Output first: +0.7 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.7 ± 0.9 pp | -3.3 ± 2.5% | 1.2 ± 0.1 s | 2.1 ± 0.4 s | -0.2 ± 0.6 pp | +0.8 ± 0.7 pp | 24.5 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +1.8 ± 0.8 pp | -2.3 ± 1.5% | 1.3 ± 0.1 s | 2.1 ± 0.3 s | -0.5 ± 1.0 pp | +1.1 ± 0.6 pp | 25.7 ± 1.5 |
| Scheduling only | latency_guard | no | 3 | +0.6 ± 0.7 pp | -0.7 ± 1.5% | 1.3 ± 0.1 s | 3.0 ± 1.1 s | -1.1 ± 0.6 pp | -0.1 ± 0.0 pp | 22.7 ± 4.7 |
| Both | latency | no | 3 | +3.0 ± 5.2 pp | -4.0 ± 6.6% | 1.3 ± 0.3 s | 4.5 ± 2.4 s | -1.0 ± 2.3 pp | +0.3 ± 1.2 pp | 26.7 ± 1.2 |
| Both | latency_guard | no | 6 | +2.2 ± 2.6 pp | -4.6 ± 3.5% | 1.2 ± 0.3 s | 3.0 ± 0.7 s | -0.3 ± 0.8 pp | +0.9 ± 0.6 pp | 25.0 ± 3.1 |
| Both | latency_guard2 | no | 3 | +1.6 ± 1.4 pp | -4.2 ± 1.7% | 1.0 ± 0.1 s | 3.7 ± 1.2 s | -0.0 ± 0.6 pp | +0.9 ± 0.3 pp | 24.7 ± 2.3 |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

LRU with first come, first served: goodput 67.6%, mean latency 2,252 ms, p99 first-token time 5.8 s, worst 6.9 s. Output first: -1.2 pp goodput, +1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.2 ± 1.0 pp | -8.9 ± 3.2% | 4.0 ± 0.8 s | 5.0 ± 0.7 s | -0.5 ± 0.3 pp | +1.0 ± 0.7 pp | 24.5 ± 1.5 |
| Eviction only | latency_guard | no | 3 | +1.9 ± 1.9 pp | -10.1 ± 3.3% | 4.1 ± 0.5 s | 5.6 ± 0.8 s | -0.8 ± 1.2 pp | +1.7 ± 0.5 pp | 25.7 ± 1.5 |
| Scheduling only | latency_guard | no | 3 | +1.3 ± 4.0 pp | -6.4 ± 10.0% | 5.2 ± 0.2 s | 6.7 ± 0.2 s | -1.3 ± 1.0 pp | +0.3 ± 0.5 pp | 22.7 ± 4.7 |
| Both | latency | no | 3 | +7.4 ± 10.2 pp | -21.1 ± 11.4% | 3.2 ± 0.6 s | 14.3 ± 13.0 s | -0.9 ± 0.7 pp | +2.2 ± 1.4 pp | 26.7 ± 1.2 |
| Both | latency_guard | no | 6 | +4.8 ± 5.7 pp | -22.7 ± 6.1% | 2.7 ± 0.6 s | 5.9 ± 2.8 s | -0.6 ± 1.0 pp | +2.7 ± 0.8 pp | 25.0 ± 3.1 |
| Both | latency_guard2 | no | 3 | +1.9 ± 2.1 pp | -19.6 ± 2.4% | 2.6 ± 0.6 s | 9.8 ± 6.5 s | -0.4 ± 0.2 pp | +2.3 ± 0.4 pp | 24.7 ± 2.3 |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

LRU with first come, first served: goodput 52.2%, mean latency 19,800 ms, p99 first-token time 42.7 s, worst 49.8 s. Output first: +0.7 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.0 ± 0.8 pp | -2.2 ± 1.3% | 41.0 ± 0.8 s | 44.5 ± 1.5 s | -1.5 ± 1.5 pp | +0.9 ± 0.5 pp | 25.0 ± 1.8 |
| Eviction only | latency_guard | no | 3 | +0.9 ± 0.4 pp | -2.8 ± 1.4% | 41.0 ± 0.2 s | 44.4 ± 1.3 s | -1.1 ± 1.2 pp | +1.3 ± 0.4 pp | 26.3 ± 2.5 |
| Scheduling only | latency_guard | no | 3 | +5.5 ± 2.6 pp | -12.9 ± 10.1% | 35.2 ± 9.8 s | 38.5 ± 10.4 s | -1.4 ± 2.1 pp | +5.5 ± 4.4 pp | 24.0 ± 4.4 |
| Both | latency | no | 3 | +9.4 ± 4.4 pp | -18.9 ± 5.6% | 50.7 ± 13.3 s | 79.6 ± 37.3 s | -2.3 ± 4.3 pp | +4.3 ± 1.3 pp | 26.7 ± 0.6 |
| Both | latency_guard | no | 6 | +12.3 ± 13.4 pp | -23.0 ± 21.0% | 34.9 ± 12.9 s | 38.4 ± 13.6 s | +0.1 ± 9.7 pp | +7.7 ± 12.0 pp | 26.2 ± 1.9 |
| Both | session | no | 3 | +28.3 ± 19.1 pp | +19.2 ± 140.9% | 190.5 ± 288.7 s | 314.9 ± 263.8 s | +8.0 ± 17.7 pp | +24.1 ± 12.9 pp | 27.7 ± 0.6 |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.5x

LRU with first come, first served: goodput 30.0%, mean latency 38,343 ms, p99 first-token time 77.8 s, worst 82.1 s. Output first: -0.3 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +0.2 ± 0.1 pp | -0.3 ± 0.2% | 76.0 ± 2.2 s | 78.9 ± 2.5 s | -0.5 ± 0.6 pp | +0.2 ± 0.2 pp | 25.0 ± 1.8 |
| Eviction only | latency_guard | no | 3 | +0.0 ± 0.4 pp | -0.4 ± 0.4% | 76.2 ± 2.7 s | 78.5 ± 3.1 s | -0.7 ± 0.4 pp | +0.2 ± 0.2 pp | 26.3 ± 2.5 |
| Scheduling only | latency_guard | no | 3 | +4.1 ± 1.1 pp | -7.6 ± 5.1% | 69.7 ± 0.3 s | 72.3 ± 0.3 s | -1.7 ± 0.0 pp | +3.8 ± 3.2 pp | 24.0 ± 4.4 |
| Both | latency | no | 3 | +10.7 ± 8.4 pp | -15.5 ± 11.0% | 92.0 ± 19.1 s | 130.0 ± 66.0 s | -5.5 ± 5.1 pp | +4.9 ± 3.6 pp | 26.7 ± 0.6 |
| Both | latency_guard | no | 6 | +8.0 ± 5.5 pp | -10.4 ± 7.4% | 74.2 ± 2.7 s | 78.5 ± 3.4 s | -1.2 ± 3.5 pp | +3.4 ± 3.0 pp | 26.2 ± 1.9 |
| Both | session | no | 3 | +38.1 ± 23.7 pp | +49.4 ± 192.1% | 417.8 ± 359.6 s | 591.1 ± 333.2 s | +9.4 ± 8.2 pp | +35.9 ± 16.1 pp | 27.7 ± 0.6 |

## Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

LRU with first come, first served: goodput 59.6%, mean latency 4,430 ms, p99 first-token time 5.0 s, worst 5.8 s. Output first: +1.6 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +3.9 ± 0.8 pp | -5.1 ± 1.1% | 4.6 ± 0.6 s | 5.4 ± 0.6 s | +2.7 ± 0.4 pp | +3.3 ± 0.4 pp | 19.8 ± 3.7 |
| Eviction only | latency_guard | no | 3 | +2.5 ± 1.0 pp | -3.1 ± 2.2% | 4.8 ± 0.7 s | 5.7 ± 0.5 s | +1.3 ± 1.6 pp | +2.5 ± 1.4 pp | 22.3 ± 0.6 |
| Scheduling only | latency_guard | no | 3 | +10.1 ± 1.1 pp | -4.7 ± 1.2% | 3.4 ± 0.2 s | 8.4 ± 0.5 s | -7.4 ± 3.2 pp | -0.1 ± 0.1 pp | 17.3 ± 5.8 |
| Both | latency | no | 3 | +9.7 ± 4.6 pp | -7.6 ± 2.0% | 3.3 ± 0.1 s | 7.8 ± 0.6 s | -1.7 ± 1.6 pp | +3.2 ± 0.8 pp | 26.7 ± 3.2 |
| Both | latency_guard | no | 6 | +8.8 ± 3.8 pp | -7.5 ± 1.7% | 3.4 ± 0.1 s | 8.1 ± 0.5 s | -6.4 ± 6.4 pp | +3.0 ± 0.7 pp | 23.8 ± 2.8 |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.12x

LRU with first come, first served: goodput 74.8%, mean latency 28,039 ms, p99 first-token time 27.8 s, worst 47.5 s. Output first: +2.0 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +7.7 ± 0.5 pp | -10.1 ± 0.8% | 24.9 ± 1.1 s | 44.8 ± 2.0 s | +6.0 ± 0.4 pp | +8.4 ± 0.9 pp | 26.2 ± 1.2 |
| Eviction only | latency_guard | no | 3 | +7.6 ± 0.4 pp | -9.8 ± 0.2% | 24.0 ± 1.3 s | 44.4 ± 1.6 s | +5.9 ± 0.4 pp | +8.2 ± 0.1 pp | 25.7 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +8.4 ± 1.3 pp | -3.0 ± 1.1% | 30.2 ± 1.7 s | 56.2 ± 3.5 s | +3.4 ± 1.8 pp | +0.2 ± 0.1 pp | 24.0 ± 1.7 |
| Both | latency_guard | no | 6 | +12.4 ± 1.6 pp | -11.2 ± 1.4% | 28.6 ± 3.2 s | 57.1 ± 11.1 s | +10.1 ± 1.6 pp | +8.2 ± 1.4 pp | 27.2 ± 0.8 |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

LRU with first come, first served: goodput 46.1%, mean latency 41,329 ms, p99 first-token time 77.0 s, worst 90.5 s. Output first: +0.2 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +8.6 ± 1.0 pp | -9.9 ± 0.9% | 67.4 ± 2.2 s | 81.9 ± 2.3 s | +7.0 ± 0.8 pp | +6.0 ± 0.7 pp | 26.2 ± 1.2 |
| Eviction only | latency_guard | no | 3 | +8.3 ± 0.5 pp | -9.3 ± 0.5% | 68.8 ± 2.0 s | 80.5 ± 1.4 s | +6.6 ± 0.2 pp | +5.7 ± 0.1 pp | 25.7 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +12.3 ± 3.0 pp | -5.6 ± 2.3% | 74.5 ± 1.1 s | 102.4 ± 12.0 s | +3.8 ± 3.3 pp | +0.2 ± 0.3 pp | 24.0 ± 1.7 |
| Both | latency_guard | no | 6 | +17.9 ± 4.1 pp | -12.8 ± 3.2% | 69.3 ± 2.9 s | 94.6 ± 15.2 s | +11.2 ± 2.2 pp | +5.7 ± 1.7 pp | 27.2 ± 0.8 |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.14x

LRU with first come, first served: goodput 86.8%, mean latency 63,125 ms, p99 first-token time 96.8 s, worst 132.4 s. Output first: +0.2 pp goodput, -0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +0.2 ± 0.1 pp | -0.6 ± 0.1% | 95.0 ± 0.3 s | 130.9 ± 0.8 s | -0.2 ± 0.0 pp | +3.8 ± 0.7 pp | 17.5 ± 2.8 |
| Eviction only | latency_guard | no | 3 | +0.1 ± 0.0 pp | -0.3 ± 0.1% | 96.8 ± 0.3 s | 131.2 ± 1.8 s | -0.3 ± 0.1 pp | +2.5 ± 0.3 pp | 22.3 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +1.5 ± 1.5 pp | -0.9 ± 1.4% | 110.9 ± 19.9 s | 303.6 ± 59.3 s | +0.3 ± 0.6 pp | +0.1 ± 0.2 pp | 24.7 ± 3.8 |
| Both | latency_guard | no | 6 | +3.3 ± 2.0 pp | -3.1 ± 0.8% | 108.9 ± 7.0 s | 319.2 ± 46.6 s | +0.9 ± 1.1 pp | +3.7 ± 0.9 pp | 26.7 ± 2.7 |
| Both | latency_guard2 | no | 3 | +1.0 ± 1.4 pp | -1.3 ± 0.5% | 120.1 ± 10.4 s | 344.5 ± 13.5 s | -0.5 ± 1.5 pp | +2.5 ± 0.3 pp | 25.0 ± 3.0 |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

LRU with first come, first served: goodput 60.3%, mean latency 96,083 ms, p99 first-token time 214.2 s, worst 234.5 s. Output first: +0.7 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.8 ± 0.4 pp | -3.0 ± 0.6% | 205.7 ± 1.6 s | 225.2 ± 2.6 s | +1.3 ± 0.7 pp | +3.4 ± 0.5 pp | 17.5 ± 2.8 |
| Eviction only | latency_guard | no | 3 | +0.9 ± 0.2 pp | -1.9 ± 0.3% | 209.0 ± 2.7 s | 231.4 ± 3.5 s | +0.0 ± 0.0 pp | +2.2 ± 0.2 pp | 22.3 ± 2.1 |
| Scheduling only | latency_guard | no | 3 | +1.5 ± 4.6 pp | +3.7 ± 7.1% | 320.0 ± 45.0 s | 589.3 ± 218.4 s | -2.6 ± 1.3 pp | +0.1 ± 0.2 pp | 24.7 ± 3.8 |
| Both | latency_guard | no | 6 | +11.3 ± 5.2 pp | -14.3 ± 4.6% | 348.8 ± 46.2 s | 803.8 ± 250.2 s | +3.0 ± 3.5 pp | +3.5 ± 0.8 pp | 26.7 ± 2.7 |
| Both | latency_guard2 | no | 3 | +3.4 ± 1.5 pp | -3.4 ± 4.6% | 452.0 ± 119.0 s | 710.1 ± 252.3 s | -2.4 ± 3.8 pp | +2.7 ± 0.5 pp | 25.0 ± 3.0 |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.2x

LRU with first come, first served: goodput 66.4%, mean latency 7,827 ms, p99 first-token time 14.6 s, worst 21.4 s. Output first: -0.1 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +0.8 ± 0.3 pp | -2.9 ± 0.6% | 15.1 ± 0.6 s | 20.9 ± 0.6 s | -2.2 ± 2.8 pp | +1.0 ± 0.2 pp | 24.7 ± 4.5 |
| Eviction only | latency_guard | no | 3 | +0.9 ± 0.1 pp | -3.1 ± 0.6% | 14.8 ± 0.2 s | 20.7 ± 0.6 s | -0.4 ± 1.1 pp | +1.0 ± 0.2 pp | 22.3 ± 3.2 |
| Scheduling only | latency_guard | no | 3 | +3.5 ± 3.7 pp | -5.9 ± 3.2% | 9.7 ± 6.5 s | 54.8 ± 30.0 s | +1.9 ± 4.2 pp | +0.5 ± 0.6 pp | 16.7 ± 9.9 |
| Both | latency_guard | no | 6 | +3.3 ± 0.9 pp | -6.1 ± 1.5% | 7.7 ± 3.1 s | 36.2 ± 13.1 s | +0.8 ± 1.7 pp | +0.8 ± 0.2 pp | 22.0 ± 3.8 |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

LRU with first come, first served: goodput 54.2%, mean latency 10,250 ms, p99 first-token time 22.9 s, worst 28.2 s. Output first: -0.3 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 6 | +1.0 ± 0.4 pp | -5.0 ± 0.7% | 20.8 ± 0.6 s | 28.6 ± 2.0 s | -5.4 ± 2.0 pp | +1.1 ± 0.2 pp | 24.7 ± 4.5 |
| Eviction only | latency_guard | no | 3 | +1.2 ± 0.2 pp | -5.0 ± 0.8% | 20.7 ± 0.2 s | 28.1 ± 2.5 s | -5.9 ± 2.5 pp | +1.1 ± 0.2 pp | 22.3 ± 3.2 |
| Scheduling only | latency_guard | no | 3 | +6.1 ± 4.5 pp | -11.1 ± 1.1% | 16.0 ± 7.4 s | 73.7 ± 38.4 s | -4.8 ± 4.3 pp | +0.5 ± 0.9 pp | 16.7 ± 9.9 |
| Both | latency_guard | no | 6 | +5.5 ± 2.0 pp | -12.2 ± 4.0% | 16.9 ± 4.8 s | 45.9 ± 22.5 s | -3.2 ± 4.1 pp | +1.0 ± 0.2 pp | 22.0 ± 3.8 |
