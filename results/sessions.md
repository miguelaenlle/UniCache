# Session-level times (simulator, held-out windows)

Server time of a session: the sum of its requests' latencies (arrival to last token). Completion time: first
arrival to the last token of the last turn, think time included (a turn is sent a fixed think time after the
previous answer ends, in every trace). Changes are against LRU with first come, first served. "2x slower": share of sessions
whose server time is at least twice LRU's and at least 2 s longer; "2x faster" is the reverse. Agents: mean ± SD
over identical repeats.

## T#2 held-out, 8,000 blocks, 1.0x

LRU with first come, first served: 1,556 sessions (221 with more than one request), goodput 61.7%, server time per session mean 14.3 s, p95 52.3 s, p99 103.2 s; completion time mean 65.1 s, p95 450.2 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +7.5 pp | -14% | -11% | -24% | -15% | 0.0% | 1.9% | -3% | -3% |
| UniCache port | 1 | +15.0 pp | -25% | -19% | -38% | -27% | 0.0% | 10.1% | -6% | -5% |
| Shortest prompt first | 1 | +29.5 pp | -8% | -18% | +67% | +1% | 2.4% | 22.8% | -2% | +2% |
| Least attained service (Autellix-style) | 1 | +28.9 pp | -18% | -25% | +39% | +0% | 0.8% | 24.5% | -4% | +5% |
| Returning sessions first | 1 | +11.9 pp | +49% | -16% | -42% | -31% | 42.2% | 3.1% | +11% | -5% |
| Continuum-style, cost weight 1 | 1 | +14.2 pp | +21% | -24% | -47% | -35% | 25.4% | 3.5% | +5% | -6% |
| Agent, eviction only, goodput-scored | 6 | +16.0 ± 0.7 pp | -26 ± 1% | -21 ± 1% | -40 ± 1% | -28 ± 1% | 0.0 ± 0.0% | 10.3 ± 1.2% | -6 ± 0% | -5 ± 0% |
| Agent, both, goodput-scored | 3 | +36.7 ± 0.4 pp | +11 ± 37% | -25 ± 5% | +169 ± 227% | -7 ± 38% | 3.3 ± 0.5% | 25.9 ± 4.8% | +2 ± 8% | +4 ± 15% |
| Agent, both, latency-scored | 3 | +29.7 ± 3.9 pp | -22 ± 3% | -23 ± 4% | -7 ± 13% | -17 ± 5% | 1.5 ± 0.5% | 20.7 ± 5.5% | -5 ± 1% | -3 ± 0% |
| Agent, both, latency with p99 limit | 6 | +19.4 ± 4.9 pp | -25 ± 4% | -21 ± 4% | -38 ± 9% | -27 ± 3% | 0.4 ± 1.0% | 14.0 ± 7.0% | -6 ± 1% | -5 ± 0% |
| Agent, both, scored on multi-turn session time | 3 | +23.6 ± 8.5 pp | +60 ± 73% | +69 ± 100% | +33 ± 93% | -45 ± 1% | 25.4 ± 23.7% | 11.0 ± 7.5% | +13 ± 16% | -6 ± 0% |

## T#1 held-out, 13,000 blocks, 0.6x

LRU with first come, first served: 1,200 sessions (401 with more than one request), goodput 55.1%, server time per session mean 34.3 s, p95 144.6 s, p99 186.9 s; completion time mean 256.4 s, p95 1247.9 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +2.4 pp | -5% | -3% | -8% | -5% | 0.0% | 0.0% | -1% | -0% |
| UniCache port | 1 | +9.2 pp | -21% | -23% | -23% | -23% | 0.0% | 0.2% | -3% | -2% |
| Shortest prompt first | 1 | -1.1 pp | +5% | +4% | +72% | +7% | 3.2% | 5.9% | +1% | -0% |
| Least attained service (Autellix-style) | 1 | +1.1 pp | +2% | +3% | +77% | +5% | 2.4% | 6.8% | +0% | -0% |
| Returning sessions first | 1 | +10.0 pp | -11% | -24% | +10% | -26% | 10.5% | 7.8% | -1% | -5% |
| Continuum-style, cost weight 1 | 1 | +8.3 pp | -9% | -19% | +26% | -24% | 9.4% | 6.5% | -1% | -5% |
| Agent, eviction only, goodput-scored | 6 | +8.5 ± 3.8 pp | -28 ± 7% | -34 ± 8% | -34 ± 8% | -31 ± 7% | 0.0 ± 0.0% | 2.2 ± 4.6% | -4 ± 1% | -3 ± 1% |
| Agent, both, goodput-scored | 3 | +34.3 ± 6.5 pp | +122 ± 262% | +175 ± 349% | +185 ± 313% | +101 ± 227% | 7.4 ± 11.5% | 19.1 ± 5.5% | +16 ± 35% | +11 ± 24% |
| Agent, both, latency-scored | 3 | +8.7 ± 1.4 pp | -32 ± 2% | -40 ± 2% | -38 ± 2% | -36 ± 2% | 0.2 ± 0.1% | 4.6 ± 1.6% | -4 ± 0% | -4 ± 0% |
| Agent, both, latency with p99 limit | 6 | +10.9 ± 5.5 pp | -34 ± 7% | -41 ± 6% | -40 ± 6% | -38 ± 7% | 0.1 ± 0.1% | 6.0 ± 8.1% | -5 ± 1% | -4 ± 1% |

## T#3 held-out, 13,000 blocks, 1.365x

LRU with first come, first served: 1,506 sessions (165 with more than one request), goodput 33.9%, server time per session mean 13.8 s, p95 45.5 s, p99 61.9 s; completion time mean 38.8 s, p95 221.7 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +3.1 pp | -8% | -5% | -9% | -7% | 0.0% | 0.5% | -3% | -2% |
| UniCache port | 1 | +3.0 pp | -8% | -6% | -7% | -7% | 0.0% | 0.5% | -3% | -2% |
| Shortest prompt first | 1 | +52.5 pp | +0% | +33% | +147% | -11% | 7.6% | 37.8% | +0% | +4% |
| Least attained service (Autellix-style) | 1 | +53.3 pp | -18% | +0% | +119% | +42% | 2.4% | 39.0% | -6% | +11% |
| Returning sessions first | 1 | +10.8 pp | +9% | -24% | -22% | -29% | 2.5% | 1.9% | +3% | -8% |
| Continuum-style, cost weight 1 | 1 | +11.5 pp | +2% | -28% | -23% | -31% | 0.1% | 1.9% | +1% | -8% |
| Agent, eviction only, goodput-scored | 6 | +3.3 ± 0.7 pp | -9 ± 1% | -6 ± 1% | -8 ± 1% | -8 ± 1% | 0.0 ± 0.0% | 0.6 ± 0.3% | -3 ± 0% | -2 ± 0% |
| Agent, both, goodput-scored | 3 | +62.1 ± 1.0 pp | +69 ± 72% | +101 ± 199% | +655 ± 429% | +82 ± 98% | 4.5 ± 0.6% | 40.8 ± 3.4% | +25 ± 26% | +63 ± 54% |
| Agent, both, latency-scored | 3 | +47.5 ± 5.3 pp | -24 ± 1% | -2 ± 16% | +65 ± 23% | +17 ± 4% | 1.9 ± 0.3% | 38.5 ± 2.6% | -8 ± 0% | +7 ± 1% |
| Agent, both, latency with p99 limit | 6 | +15.3 ± 7.2 pp | -12 ± 2% | -7 ± 3% | +0 ± 7% | -7 ± 2% | 0.1 ± 0.1% | 8.6 ± 6.9% | -4 ± 1% | -2 ± 1% |
| Agent, both, latency with p99 limit at two loads | 3 | +29.7 ± 12.8 pp | -24 ± 16% | -11 ± 20% | -4 ± 18% | -10 ± 20% | 0.0 ± 0.0% | 20.7 ± 17.4% | -9 ± 6% | -2 ± 5% |
| Agent, both, scored on multi-turn session time | 3 | +50.6 ± 1.2 pp | +17 ± 15% | +75 ± 51% | +186 ± 51% | -44 ± 1% | 10.4 ± 2.2% | 36.3 ± 0.9% | +6 ± 5% | -5 ± 5% |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

LRU with first come, first served: 475 sessions (401 with more than one request), goodput 67.6%, server time per session mean 49.6 s, p95 112.6 s, p99 145.1 s; completion time mean 610.9 s, p95 1585.2 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | -1.2 pp | +1% | +3% | -4% | +1% | 0.0% | 0.0% | +0% | +0% |
| UniCache port | 1 | +1.4 pp | -8% | -8% | -10% | -8% | 0.0% | 0.0% | -1% | -1% |
| Shortest prompt first | 1 | -2.7 pp | -5% | +0% | -2% | -5% | 0.0% | 0.0% | -0% | +0% |
| Least attained service (Autellix-style) | 1 | -3.0 pp | -3% | +2% | +9% | -3% | 0.2% | 0.0% | -0% | -0% |
| Returning sessions first | 1 | +1.2 pp | -11% | -9% | -10% | -12% | 0.0% | 0.2% | -1% | -0% |
| Continuum-style, cost weight 1 | 1 | -1.5 pp | -5% | +3% | +8% | -5% | 0.8% | 0.0% | -0% | +2% |
| Agent, eviction only, goodput-scored | 6 | +1.2 ± 1.0 pp | -9 ± 3% | -9 ± 4% | -11 ± 5% | -9 ± 3% | 0.0 ± 0.0% | 0.0 ± 0.0% | -1 ± 0% | -1 ± 0% |
| Agent, both, latency-scored | 3 | +7.4 ± 10.2 pp | -21 ± 11% | -22 ± 12% | -25 ± 15% | -21 ± 12% | 0.0 ± 0.0% | 1.7 ± 2.7% | -2 ± 1% | -2 ± 1% |
| Agent, both, latency with p99 limit | 6 | +4.8 ± 5.7 pp | -23 ± 6% | -25 ± 5% | -25 ± 8% | -23 ± 6% | 0.0 ± 0.0% | 0.8 ± 1.2% | -2 ± 0% | -2 ± 1% |
| Agent, both, latency with p99 limit at two loads | 3 | +1.9 ± 2.1 pp | -20 ± 2% | -21 ± 2% | -23 ± 4% | -20 ± 2% | 0.0 ± 0.0% | 0.3 ± 0.2% | -2 ± 0% | -1 ± 0% |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

LRU with first come, first served: 801 sessions (97 with more than one request), goodput 52.2%, server time per session mean 47.0 s, p95 351.4 s, p99 593.0 s; completion time mean 50.1 s, p95 366.2 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +0.7 pp | -2% | -2% | -4% | -2% | 0.6% | 0.9% | -2% | -4% |
| UniCache port | 1 | -12.5 pp | +43% | +48% | +30% | +39% | 19.7% | 0.1% | +40% | +45% |
| Shortest prompt first | 1 | +10.3 pp | -9% | -6% | +16% | +1% | 1.5% | 36.1% | -8% | -4% |
| Least attained service (Autellix-style) | 1 | +10.1 pp | -13% | -14% | +15% | +6% | 0.6% | 35.8% | -12% | -13% |
| Returning sessions first | 1 | +6.5 pp | +52% | -26% | -29% | -22% | 32.5% | 1.2% | +49% | -24% |
| Continuum-style, cost weight 1 | 1 | +6.8 pp | +36% | -31% | -33% | -26% | 30.5% | 3.0% | +34% | -29% |
| Agent, eviction only, goodput-scored | 6 | +1.0 ± 0.8 pp | -2 ± 1% | -6 ± 4% | -4 ± 2% | -2 ± 1% | 0.5 ± 0.3% | 1.3 ± 0.5% | -2 ± 1% | -5 ± 3% |
| Agent, both, latency-scored | 3 | +9.4 ± 4.4 pp | -19 ± 6% | -17 ± 5% | -9 ± 2% | -9 ± 1% | 0.2 ± 0.4% | 27.3 ± 14.4% | -18 ± 5% | -16 ± 4% |
| Agent, both, latency with p99 limit | 6 | +12.3 ± 13.4 pp | -23 ± 21% | -21 ± 21% | -18 ± 26% | -15 ± 21% | 0.1 ± 0.2% | 26.1 ± 15.4% | -22 ± 20% | -21 ± 19% |
| Agent, both, scored on multi-turn session time | 3 | +28.3 ± 19.1 pp | +19 ± 141% | -27 ± 59% | -49 ± 35% | -47 ± 18% | 12.5 ± 17.7% | 29.8 ± 23.0% | +18 ± 132% | -27 ± 55% |

## Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

LRU with first come, first served: 2,285 sessions (6 with more than one request), goodput 59.6%, server time per session mean 4.5 s, p95 16.5 s, p99 40.1 s; completion time mean 4.9 s, p95 16.5 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +1.6 pp | -1% | +0% | -0% | -0% | 0.0% | 0.0% | -1% | +0% |
| UniCache port | 1 | -2.9 pp | +9% | +8% | +14% | +5% | 3.5% | 0.0% | +8% | +8% |
| Shortest prompt first | 1 | +6.8 pp | -4% | -0% | -1% | +0% | 1.5% | 3.7% | -4% | -0% |
| Least attained service (Autellix-style) | 1 | +2.8 pp | -0% | -0% | +0% | +0% | 0.0% | 0.0% | -0% | -0% |
| Returning sessions first | 1 | +2.1 pp | -1% | +3% | -2% | -0% | 0.0% | 0.0% | -1% | +3% |
| Continuum-style, cost weight 1 | 1 | +1.2 pp | -0% | +0% | +0% | -0% | 0.0% | 0.0% | -0% | +0% |
| Agent, eviction only, goodput-scored | 6 | +3.9 ± 0.8 pp | -5 ± 1% | -2 ± 1% | -8 ± 3% | -3 ± 0% | 0.0 ± 0.0% | 0.0 ± 0.0% | -5 ± 1% | -2 ± 1% |
| Agent, both, latency-scored | 3 | +9.7 ± 4.6 pp | -8 ± 2% | -2 ± 2% | -4 ± 2% | -2 ± 1% | 0.1 ± 0.1% | 2.6 ± 1.1% | -7 ± 2% | -2 ± 2% |
| Agent, both, latency with p99 limit | 6 | +8.8 ± 3.8 pp | -8 ± 2% | -1 ± 1% | -6 ± 3% | -2 ± 1% | 0.3 ± 0.3% | 2.9 ± 1.1% | -7 ± 2% | -1 ± 1% |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

LRU with first come, first served: 4,470 sessions (1,431 with more than one request), goodput 46.1%, server time per session mean 70.5 s, p95 225.3 s, p99 393.1 s; completion time mean 702.9 s, p95 4330.0 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +0.2 pp | +0% | +1% | +2% | +0% | 0.2% | 0.1% | +0% | +0% |
| UniCache port | 1 | -2.3 pp | +2% | +1% | -0% | +2% | 0.3% | 0.0% | +0% | +0% |
| Shortest prompt first | 1 | +23.0 pp | -8% | +3% | +21% | -4% | 3.2% | 17.1% | -1% | +0% |
| Least attained service (Autellix-style) | 1 | +13.8 pp | +15% | +19% | +122% | +48% | 3.6% | 16.4% | +2% | +3% |
| Returning sessions first | 1 | +8.7 pp | +1% | -12% | -2% | -14% | 3.5% | 2.8% | +0% | -0% |
| Continuum-style, cost weight 1 | 1 | +10.4 pp | +1% | -12% | -5% | -16% | 3.7% | 2.7% | +0% | -0% |
| Agent, eviction only, goodput-scored | 6 | +8.6 ± 1.0 pp | -10 ± 1% | -9 ± 1% | -6 ± 1% | -10 ± 1% | 0.1 ± 0.0% | 2.6 ± 0.5% | -1 ± 0% | -0 ± 0% |
| Agent, both, latency with p99 limit | 6 | +17.9 ± 4.1 pp | -13 ± 3% | -9 ± 3% | -2 ± 4% | -12 ± 3% | 0.5 ± 0.2% | 8.9 ± 3.7% | -1 ± 0% | -0 ± 0% |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

LRU with first come, first served: 4,871 sessions (133 with more than one request), goodput 60.3%, server time per session mean 101.8 s, p95 302.4 s, p99 624.3 s; completion time mean 166.0 s, p95 386.0 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | +0.7 pp | -2% | -1% | -2% | -2% | 0.1% | 0.0% | -1% | -1% |
| UniCache port | 1 | +0.4 pp | -1% | -0% | -0% | -1% | 0.1% | 0.0% | -1% | -1% |
| Shortest prompt first | 1 | +19.0 pp | -5% | +23% | +36% | +50% | 3.2% | 14.4% | -3% | +27% |
| Least attained service (Autellix-style) | 1 | +3.6 pp | +22% | +65% | +116% | +184% | 5.3% | 13.4% | +13% | +66% |
| Returning sessions first | 1 | -0.3 pp | +2% | +1% | -1% | -20% | 0.0% | 0.1% | +1% | +2% |
| Continuum-style, cost weight 1 | 1 | +0.5 pp | +1% | +1% | -1% | -21% | 0.1% | 0.2% | +1% | +2% |
| Agent, eviction only, goodput-scored | 6 | +1.8 ± 0.4 pp | -3 ± 1% | -1 ± 0% | -2 ± 1% | -4 ± 1% | 0.1 ± 0.0% | 0.1 ± 0.0% | -2 ± 0% | -2 ± 1% |
| Agent, both, latency with p99 limit | 6 | +11.3 ± 5.2 pp | -14 ± 5% | +7 ± 6% | +9 ± 6% | -5 ± 8% | 1.5 ± 0.6% | 13.1 ± 3.8% | -9 ± 3% | +8 ± 3% |
| Agent, both, latency with p99 limit at two loads | 3 | +3.4 ± 1.5 pp | -3 ± 5% | +28 ± 20% | +23 ± 13% | -1 ± 3% | 4.1 ± 1.7% | 11.1 ± 2.0% | -2 ± 3% | +26 ± 16% |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

LRU with first come, first served: 7,093 sessions (635 with more than one request), goodput 54.2%, server time per session mean 11.7 s, p95 45.8 s, p99 94.5 s; completion time mean 119.1 s, p95 701.7 s.

| Policy | n | Goodput gain | Server time, mean | Server time, p95 | Server time, p99 | Multi-turn sessions, mean | 2x slower | 2x faster | Completion time, mean | Completion time, p95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Output first | 1 | -0.3 pp | -1% | -1% | -1% | -0% | 0.8% | 0.6% | -0% | -0% |
| UniCache port | 1 | -2.3 pp | +4% | +3% | +2% | +3% | 1.9% | 1.5% | +0% | +0% |
| Shortest prompt first | 1 | +4.9 pp | -10% | -1% | +2% | -3% | 2.5% | 13.0% | -1% | -1% |
| Least attained service (Autellix-style) | 1 | +1.5 pp | -3% | +2% | +10% | +9% | 3.2% | 9.8% | -0% | -0% |
| Returning sessions first | 1 | +0.2 pp | +2% | +1% | -6% | -5% | 2.1% | 1.5% | +0% | +0% |
| Continuum-style, cost weight 1 | 1 | +0.9 pp | +1% | +1% | -7% | -5% | 2.1% | 1.7% | +0% | +0% |
| Agent, eviction only, goodput-scored | 6 | +1.0 ± 0.4 pp | -5 ± 1% | -4 ± 0% | -6 ± 2% | -4 ± 0% | 1.7 ± 0.1% | 2.6 ± 0.4% | -0 ± 0% | -1 ± 0% |
| Agent, both, latency with p99 limit | 6 | +5.5 ± 2.0 pp | -12 ± 4% | -5 ± 1% | -8 ± 2% | -7 ± 2% | 1.6 ± 0.1% | 10.6 ± 3.8% | -1 ± 0% | -1 ± 1% |

