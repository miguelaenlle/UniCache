# Experiment 1: what the agent may edit, and which score it optimises

Simulator, held-out window, whole replay. Each cell: identical repeats of one single-agent run (30 submissions,
60 minutes), policy selected by its own tune score. Gains are against LRU eviction with first come, first served
admission; mean ± sample SD over runs. Worst class: the largest goodput loss in any prompt-length or turn class.

## T#1 held-out, 13,000 blocks, 0.5x

LRU with first come, first served: goodput 81.8%, mean latency 1,729 ms, p99 first-token time 2.1 s, worst 2.8 s. Output first: +1.2 pp goodput, -3% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +3.8 ± 2.3 pp | -10.5 ± 3.8% | 1.1 ± 0.1 s | 1.9 ± 0.6 s | +0.5 ± 0.9 pp | +1.2 ± 1.1 pp | 26.7 ± 1.2 |
| Eviction only | goodput | yes | 3 | +3.4 ± 0.3 pp | -9.1 ± 1.5% | 1.2 ± 0.1 s | 1.8 ± 0.2 s | +1.6 ± 0.0 pp | +1.9 ± 0.3 pp | 24.7 ± 1.5 |
| Eviction only | latency | no | 3 | +1.5 ± 0.8 pp | -5.4 ± 1.5% | 1.3 ± 0.1 s | 2.1 ± 0.3 s | -0.3 ± 0.5 pp | -0.1 ± 1.5 pp | 23.3 ± 1.5 |
| Scheduling only | goodput | no | 3 | +15.1 ± 1.1 pp | +726.1 ± 640.4% | 420.4 ± 603.3 s | 1072.7 ± 337.1 s | -4.5 ± 6.4 pp | +9.2 ± 4.3 pp | 23.3 ± 4.0 |
| Scheduling only | latency | no | 3 | -0.3 ± 0.2 pp | -1.1 ± 1.8% | 1.6 ± 0.3 s | 14.6 ± 5.2 s | -1.6 ± 0.9 pp | +0.1 ± 0.1 pp | 25.7 ± 3.2 |
| Scheduling only | latency_guard | no | 3 | -0.1 ± 0.1 pp | -1.2 ± 1.4% | 1.9 ± 0.5 s | 5.9 ± 1.6 s | -1.6 ± 1.1 pp | +0.1 ± 0.1 pp | 23.7 ± 3.5 |
| Both | goodput | no | 3 | +13.6 ± 1.2 pp | +171.4 ± 306.4% | 195.6 ± 334.9 s | 340.9 ± 558.9 s | +0.7 ± 2.5 pp | +4.5 ± 4.8 pp | 28.0 ± 2.6 |
| Both | latency | no | 3 | +2.6 ± 0.7 pp | -8.8 ± 2.1% | 1.2 ± 0.2 s | 5.8 ± 1.9 s | +0.5 ± 0.9 pp | +1.7 ± 0.2 pp | 25.3 ± 1.2 |
| Both | latency | yes | 3 | +3.3 ± 1.4 pp | -8.5 ± 1.5% | 1.6 ± 0.5 s | 7.0 ± 2.4 s | +0.3 ± 0.7 pp | +1.9 ± 0.3 pp | 25.7 ± 2.5 |
| Both | latency_guard | no | 3 | +2.1 ± 1.4 pp | -6.6 ± 2.4% | 1.4 ± 0.3 s | 3.3 ± 1.8 s | -0.3 ± 1.2 pp | +1.1 ± 0.8 pp | 24.3 ± 2.1 |

## T#1 held-out, 13,000 blocks, 0.6x

LRU with first come, first served: goodput 55.1%, mean latency 3,674 ms, p99 first-token time 10.1 s, worst 12.2 s. Output first: +2.4 pp goodput, -5% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +10.4 ± 4.6 pp | -31.4 ± 8.4% | 5.4 ± 1.3 s | 6.7 ± 2.6 s | +2.0 ± 1.2 pp | +4.2 ± 0.8 pp | 26.7 ± 1.2 |
| Eviction only | goodput | yes | 3 | +9.8 ± 0.7 pp | -26.5 ± 1.8% | 6.3 ± 1.1 s | 8.3 ± 1.7 s | +2.2 ± 0.6 pp | +4.4 ± 0.5 pp | 24.7 ± 1.5 |
| Eviction only | latency | no | 3 | +6.6 ± 1.6 pp | -21.6 ± 7.7% | 7.0 ± 2.3 s | 8.4 ± 2.4 s | +1.2 ± 0.8 pp | +2.6 ± 0.7 pp | 23.3 ± 1.5 |
| Scheduling only | goodput | no | 3 | +41.5 ± 1.1 pp | +521.1 ± 547.8% | 924.5 ± 545.4 s | 1208.7 ± 530.3 s | +5.5 ± 8.9 pp | +17.9 ± 5.2 pp | 23.3 ± 4.0 |
| Scheduling only | latency | no | 3 | +9.4 ± 4.4 pp | -23.0 ± 4.2% | 16.9 ± 5.2 s | 41.7 ± 20.1 s | +0.2 ± 2.2 pp | +4.1 ± 0.8 pp | 25.7 ± 3.2 |
| Scheduling only | latency_guard | no | 3 | +1.3 ± 0.7 pp | -15.7 ± 9.1% | 8.5 ± 0.4 s | 13.0 ± 5.1 s | -2.9 ± 1.7 pp | +2.6 ± 1.4 pp | 23.7 ± 3.5 |
| Both | goodput | no | 3 | +34.3 ± 6.5 pp | +121.9 ± 262.4% | 302.2 ± 471.6 s | 454.5 ± 654.9 s | +7.1 ± 2.3 pp | +10.0 ± 9.4 pp | 28.0 ± 2.6 |
| Both | latency | no | 3 | +8.7 ± 1.4 pp | -32.0 ± 2.0% | 6.5 ± 1.8 s | 12.7 ± 5.9 s | +1.7 ± 1.3 pp | +5.1 ± 0.1 pp | 25.3 ± 1.2 |
| Both | latency | yes | 3 | +11.3 ± 6.5 pp | -33.3 ± 6.1% | 6.7 ± 1.3 s | 10.7 ± 4.6 s | +1.4 ± 1.2 pp | +5.6 ± 1.1 pp | 25.7 ± 2.5 |
| Both | latency_guard | no | 3 | +8.2 ± 1.9 pp | -30.2 ± 2.3% | 5.9 ± 1.0 s | 6.6 ± 1.2 s | +0.7 ± 0.6 pp | +4.8 ± 0.5 pp | 24.3 ± 2.1 |

## T#2 held-out, 8,000 blocks, 1.0x

LRU with first come, first served: goodput 61.7%, mean latency 5,347 ms, p99 first-token time 9.8 s, worst 10.3 s. Output first: +7.5 pp goodput, -14% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +16.3 ± 0.7 pp | -26.6 ± 0.6% | 5.6 ± 0.3 s | 6.1 ± 0.3 s | +0.7 ± 0.2 pp | +6.8 ± 2.4 pp | 24.7 ± 1.2 |
| Eviction only | goodput | yes | 3 | +16.2 ± 0.6 pp | -26.5 ± 0.4% | 5.5 ± 0.1 s | 6.0 ± 0.2 s | +0.9 ± 0.2 pp | +7.5 ± 0.4 pp | 18.7 ± 5.0 |
| Eviction only | latency | no | 3 | +16.1 ± 0.7 pp | -26.5 ± 0.6% | 5.5 ± 0.0 s | 6.0 ± 0.1 s | +0.7 ± 0.2 pp | +7.4 ± 0.4 pp | 26.3 ± 2.1 |
| Scheduling only | goodput | no | 3 | +36.3 ± 0.6 pp | -1.9 ± 14.8% | 95.9 ± 108.7 s | 250.9 ± 58.9 s | +1.0 ± 0.2 pp | +3.6 ± 1.9 pp | 17.3 ± 4.0 |
| Scheduling only | latency | no | 3 | +30.6 ± 1.9 pp | -11.6 ± 3.9% | 48.1 ± 18.9 s | 170.9 ± 21.3 s | +0.9 ± 0.2 pp | +1.5 ± 1.5 pp | 22.7 ± 4.0 |
| Scheduling only | latency_guard | no | 3 | +18.3 ± 3.9 pp | -8.7 ± 11.0% | 12.0 ± 2.5 s | 12.7 ± 2.7 s | +0.5 ± 0.3 pp | +1.3 ± 0.3 pp | 24.7 ± 3.5 |
| Both | goodput | no | 3 | +36.7 ± 0.4 pp | +11.0 ± 36.5% | 176.1 ± 109.5 s | 315.6 ± 284.9 s | +0.5 ± 0.3 pp | +7.2 ± 0.2 pp | 23.3 ± 4.5 |
| Both | latency | no | 3 | +29.7 ± 3.9 pp | -22.4 ± 2.5% | 24.0 ± 8.5 s | 132.6 ± 80.2 s | +0.8 ± 0.0 pp | +6.3 ± 1.7 pp | 27.3 ± 2.1 |
| Both | latency | yes | 3 | +32.9 ± 4.3 pp | -36.3 ± 13.0% | 12.1 ± 9.3 s | 38.3 ± 43.0 s | +0.6 ± 0.3 pp | +3.5 ± 7.0 pp | 27.0 ± 2.0 |
| Both | latency_guard | no | 3 | +22.2 ± 5.7 pp | -28.0 ± 3.5% | 8.0 ± 2.5 s | 8.4 ± 2.5 s | +0.9 ± 0.2 pp | +6.0 ± 3.2 pp | 27.3 ± 0.6 |
| Both | session | no | 3 | +23.6 ± 8.5 pp | +60.3 ± 72.9% | 106.8 ± 85.0 s | 226.7 ± 75.8 s | -4.9 ± 9.8 pp | +7.2 ± 0.6 pp | 24.3 ± 1.5 |

## T#3 held-out, 13,000 blocks, 1.365x

LRU with first come, first served: goodput 33.9%, mean latency 10,102 ms, p99 first-token time 15.9 s, worst 16.3 s. Output first: +3.1 pp goodput, -8% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +2.7 ± 0.2 pp | -8.2 ± 0.1% | 14.3 ± 0.1 s | 15.3 ± 0.1 s | +0.0 ± 0.0 pp | +5.9 ± 0.1 pp | 22.0 ± 3.6 |
| Eviction only | goodput | yes | 3 | +3.0 ± 1.0 pp | -7.9 ± 1.6% | 14.5 ± 0.3 s | 15.5 ± 0.3 s | +0.0 ± 0.0 pp | +5.2 ± 2.0 pp | 20.3 ± 3.1 |
| Eviction only | latency | no | 3 | +3.2 ± 0.3 pp | -8.4 ± 0.2% | 14.4 ± 0.1 s | 15.3 ± 0.2 s | +0.0 ± 0.0 pp | +6.1 ± 1.0 pp | 22.7 ± 1.5 |
| Scheduling only | goodput | no | 3 | +61.9 ± 0.2 pp | +58.7 ± 81.4% | 342.9 ± 264.5 s | 437.5 ± 319.8 s | +3.8 ± 0.0 pp | +1.4 ± 0.4 pp | 22.0 ± 2.6 |
| Scheduling only | latency | no | 3 | +45.8 ± 11.7 pp | -25.0 ± 8.9% | 57.1 ± 44.0 s | 94.1 ± 74.3 s | +2.2 ± 1.5 pp | +0.6 ± 1.0 pp | 23.0 ± 3.6 |
| Scheduling only | latency_guard | no | 3 | +30.9 ± 1.4 pp | -17.7 ± 16.0% | 13.2 ± 4.0 s | 14.4 ± 2.8 s | +2.5 ± 1.1 pp | +0.5 ± 0.3 pp | 23.7 ± 3.2 |
| Both | goodput | no | 3 | +62.1 ± 1.0 pp | +69.4 ± 71.9% | 431.3 ± 243.1 s | 555.5 ± 302.7 s | +3.8 ± 0.0 pp | +5.3 ± 0.7 pp | 20.0 ± 3.0 |
| Both | latency | no | 3 | +47.5 ± 5.3 pp | -23.8 ± 1.2% | 64.4 ± 7.3 s | 98.8 ± 65.8 s | +2.5 ± 0.5 pp | +6.9 ± 0.7 pp | 26.7 ± 1.5 |
| Both | latency | yes | 3 | +33.7 ± 27.0 pp | -18.7 ± 9.1% | 51.6 ± 32.4 s | 118.2 ± 89.2 s | +1.6 ± 2.0 pp | +7.5 ± 0.8 pp | 23.0 ± 5.0 |
| Both | latency_guard | no | 3 | +9.6 ± 4.8 pp | -10.7 ± 2.4% | 16.5 ± 4.0 s | 22.0 ± 12.6 s | +0.6 ± 0.5 pp | +5.8 ± 1.3 pp | 23.0 ± 2.6 |
| Both | session | no | 3 | +50.6 ± 1.2 pp | +16.6 ± 15.3% | 163.0 ± 31.8 s | 225.1 ± 13.9 s | +3.8 ± 0.0 pp | +8.6 ± 0.4 pp | 21.7 ± 1.2 |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.5x

LRU with first come, first served: goodput 82.1%, mean latency 1,324 ms, p99 first-token time 1.2 s, worst 2.2 s. Output first: +0.7 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +1.3 ± 1.2 pp | -2.3 ± 3.4% | 1.2 ± 0.1 s | 2.1 ± 0.4 s | -0.7 ± 0.3 pp | +0.7 ± 0.8 pp | 24.7 ± 1.2 |
| Both | latency | no | 3 | +3.0 ± 5.2 pp | -4.0 ± 6.6% | 1.3 ± 0.3 s | 4.5 ± 2.4 s | -1.0 ± 2.3 pp | +0.3 ± 1.2 pp | 26.7 ± 1.2 |
| Both | latency_guard | no | 3 | +2.7 ± 4.0 pp | -5.4 ± 5.3% | 1.3 ± 0.4 s | 2.9 ± 0.3 s | -0.5 ± 1.1 pp | +0.7 ± 0.9 pp | 27.3 ± 1.5 |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

LRU with first come, first served: goodput 67.6%, mean latency 2,252 ms, p99 first-token time 5.8 s, worst 6.9 s. Output first: -1.2 pp goodput, +1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +0.6 ± 0.8 pp | -6.5 ± 1.7% | 4.5 ± 0.4 s | 5.4 ± 0.2 s | -0.6 ± 0.4 pp | +0.6 ± 0.7 pp | 24.7 ± 1.2 |
| Both | latency | no | 3 | +7.4 ± 10.2 pp | -21.1 ± 11.4% | 3.2 ± 0.6 s | 14.3 ± 13.0 s | -0.9 ± 0.7 pp | +2.2 ± 1.4 pp | 26.7 ± 1.2 |
| Both | latency_guard | no | 3 | +5.9 ± 8.7 pp | -24.4 ± 8.9% | 2.9 ± 0.7 s | 5.2 ± 1.5 s | -1.3 ± 1.2 pp | +2.6 ± 1.3 pp | 27.3 ± 1.5 |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

LRU with first come, first served: goodput 52.2%, mean latency 19,800 ms, p99 first-token time 42.7 s, worst 49.8 s. Output first: +0.7 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +1.0 ± 0.7 pp | -1.9 ± 0.7% | 40.8 ± 0.6 s | 44.6 ± 2.1 s | -1.3 ± 0.5 pp | +0.9 ± 0.3 pp | 24.7 ± 1.5 |
| Both | latency | no | 3 | +9.4 ± 4.4 pp | -18.9 ± 5.6% | 50.7 ± 13.3 s | 79.6 ± 37.3 s | -2.3 ± 4.3 pp | +4.3 ± 1.3 pp | 26.7 ± 0.6 |
| Both | latency_guard | no | 3 | +4.5 ± 1.2 pp | -11.2 ± 3.2% | 39.7 ± 3.5 s | 42.8 ± 3.6 s | -4.3 ± 4.5 pp | +3.0 ± 0.8 pp | 25.3 ± 2.1 |
| Both | session | no | 3 | +28.3 ± 19.1 pp | +19.2 ± 140.9% | 190.5 ± 288.7 s | 314.9 ± 263.8 s | +8.0 ± 17.7 pp | +24.1 ± 12.9 pp | 27.7 ± 0.6 |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.5x

LRU with first come, first served: goodput 30.0%, mean latency 38,343 ms, p99 first-token time 77.8 s, worst 82.1 s. Output first: -0.3 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +0.2 ± 0.2 pp | -0.3 ± 0.3% | 76.7 ± 2.4 s | 79.3 ± 3.0 s | -0.3 ± 0.5 pp | +0.2 ± 0.3 pp | 24.7 ± 1.5 |
| Both | latency | no | 3 | +10.7 ± 8.4 pp | -15.5 ± 11.0% | 92.0 ± 19.1 s | 130.0 ± 66.0 s | -5.5 ± 5.1 pp | +4.9 ± 3.6 pp | 26.7 ± 0.6 |
| Both | latency_guard | no | 3 | +3.7 ± 2.7 pp | -4.7 ± 2.0% | 73.6 ± 3.6 s | 77.6 ± 4.2 s | -2.8 ± 2.6 pp | +2.1 ± 0.2 pp | 25.3 ± 2.1 |
| Both | session | no | 3 | +38.1 ± 23.7 pp | +49.4 ± 192.1% | 417.8 ± 359.6 s | 591.1 ± 333.2 s | +9.4 ± 8.2 pp | +35.9 ± 16.1 pp | 27.7 ± 0.6 |

## Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

LRU with first come, first served: goodput 59.6%, mean latency 4,430 ms, p99 first-token time 5.0 s, worst 5.8 s. Output first: +1.6 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +3.9 ± 0.6 pp | -4.7 ± 1.5% | 4.7 ± 0.8 s | 5.6 ± 0.8 s | +2.5 ± 0.5 pp | +3.2 ± 0.6 pp | 20.0 ± 5.0 |
| Both | latency | no | 3 | +9.7 ± 4.6 pp | -7.6 ± 2.0% | 3.3 ± 0.1 s | 7.8 ± 0.6 s | -1.7 ± 1.6 pp | +3.2 ± 0.8 pp | 26.7 ± 3.2 |
| Both | latency_guard | no | 3 | +7.1 ± 0.2 pp | -6.5 ± 1.1% | 3.4 ± 0.1 s | 8.5 ± 0.5 s | -6.3 ± 8.3 pp | +2.6 ± 0.6 pp | 24.3 ± 1.5 |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.12x

LRU with first come, first served: goodput 74.8%, mean latency 28,039 ms, p99 first-token time 27.8 s, worst 47.5 s. Output first: +2.0 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +7.9 ± 0.3 pp | -10.5 ± 0.8% | 24.4 ± 0.9 s | 43.5 ± 2.1 s | +6.2 ± 0.3 pp | +8.7 ± 1.1 pp | 26.7 ± 1.5 |
| Both | latency_guard | no | 3 | +12.1 ± 2.1 pp | -11.8 ± 0.4% | 27.8 ± 3.9 s | 57.9 ± 12.9 s | +9.8 ± 2.0 pp | +8.9 ± 0.9 pp | 27.7 ± 0.6 |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

LRU with first come, first served: goodput 46.1%, mean latency 41,329 ms, p99 first-token time 77.0 s, worst 90.5 s. Output first: +0.2 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +8.6 ± 1.2 pp | -9.9 ± 0.7% | 68.5 ± 2.4 s | 82.7 ± 3.2 s | +7.1 ± 1.0 pp | +6.1 ± 0.7 pp | 26.7 ± 1.5 |
| Both | latency_guard | no | 3 | +18.0 ± 5.9 pp | -14.1 ± 3.8% | 66.8 ± 0.8 s | 85.9 ± 11.0 s | +11.8 ± 2.8 pp | +7.0 ± 1.5 pp | 27.7 ± 0.6 |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.14x

LRU with first come, first served: goodput 86.8%, mean latency 63,125 ms, p99 first-token time 96.8 s, worst 132.4 s. Output first: +0.2 pp goodput, -0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +0.3 ± 0.1 pp | -0.7 ± 0.1% | 95.0 ± 0.5 s | 131.1 ± 1.2 s | -0.2 ± 0.0 pp | +4.0 ± 0.3 pp | 18.3 ± 4.0 |
| Both | latency_guard | no | 3 | +3.9 ± 1.8 pp | -3.1 ± 1.1% | 105.8 ± 8.6 s | 320.9 ± 30.9 s | +1.6 ± 0.2 pp | +3.7 ± 0.1 pp | 26.3 ± 3.8 |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

LRU with first come, first served: goodput 60.3%, mean latency 96,083 ms, p99 first-token time 214.2 s, worst 234.5 s. Output first: +0.7 pp goodput, -2% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +1.6 ± 0.5 pp | -2.7 ± 0.7% | 206.6 ± 1.3 s | 226.3 ± 3.4 s | +1.0 ± 0.9 pp | +3.5 ± 0.4 pp | 18.3 ± 4.0 |
| Both | latency_guard | no | 3 | +12.6 ± 5.7 pp | -13.7 ± 6.2% | 340.8 ± 37.2 s | 771.4 ± 132.0 s | +4.3 ± 0.8 pp | +3.4 ± 0.3 pp | 26.3 ± 3.8 |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.2x

LRU with first come, first served: goodput 66.4%, mean latency 7,827 ms, p99 first-token time 14.6 s, worst 21.4 s. Output first: -0.1 pp goodput, +0% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +0.8 ± 0.3 pp | -2.7 ± 0.7% | 15.2 ± 0.7 s | 21.0 ± 0.7 s | -0.5 ± 0.9 pp | +0.9 ± 0.2 pp | 22.0 ± 5.3 |
| Both | latency_guard | no | 3 | +3.7 ± 0.1 pp | -6.6 ± 0.2% | 6.5 ± 0.9 s | 39.7 ± 15.8 s | +1.1 ± 0.9 pp | +0.8 ± 0.1 pp | 21.7 ± 4.9 |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

LRU with first come, first served: goodput 54.2%, mean latency 10,250 ms, p99 first-token time 22.9 s, worst 28.2 s. Output first: -0.3 pp goodput, -1% latency.

| Agent edits | Scored on | Data pack | n | Goodput gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio gain | Submissions used |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Eviction only | goodput | no | 3 | +1.1 ± 0.3 pp | -4.8 ± 0.7% | 20.7 ± 0.7 s | 27.4 ± 0.7 s | -4.3 ± 1.9 pp | +1.1 ± 0.2 pp | 22.0 ± 5.3 |
| Both | latency_guard | no | 3 | +6.3 ± 0.7 pp | -13.9 ± 0.7% | 15.9 ± 5.9 s | 51.4 ± 31.8 s | -2.7 ± 6.1 pp | +1.0 ± 0.2 pp | 21.7 ± 4.9 |
