# Simulator sweep: gain over LRU by load, cache size and policy

Tuned simulator (timing v4), after the fix that drops requests vLLM rejects. Goodput = share of requests
with first token within 2 s and mean gap between tokens within 50 ms. Gains are goodput points over LRU
at the same load. Agent columns are the round-a agents (written for 13,000 blocks, on the simulator
before the fix). OPT evicts by future use recorded from the LRU run; it maximizes hits, not goodput.
Mean latency = mean time from sending a request to its last token.

## T#1 held-out window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.45x | 87.2% | +1.6 (task_aware) | +1.9 | -0.4 | +11.8 | 72.3% | +2.0 pp | +15.2 pp | -6% | -26% |
| 0.5x | 81.8% | +1.3 (task_aware) | +2.2 | +0.6 | +16.2 | 71.6% | +2.0 pp | +15.8 pp | -8% | -33% |
| 0.55x | 69.6% | +4.5 (task_aware) | +7.1 | +1.7 | +27.4 | 70.2% | +2.7 pp | +16.8 pp | -17% | -44% |
| 0.6x | 55.1% | +4.4 (task_aware) | +9.7 | +3.5 | +37.3 | 66.2% | +4.6 pp | +19.3 pp | -27% | -60% |

## T#1 tune window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.3x | 78.0% | -0.3 (task_aware) | +1.6 | +3.0 | +17.1 | 46.8% | +2.4 pp | +26.2 pp | -10% | -39% |
| 0.35x | 64.5% | +1.3 (output_first) | +4.4 | +4.6 | +27.2 | 43.9% | +2.8 pp | +26.8 pp | -12% | -52% |
| 0.4x | 47.1% | +3.5 (lfu) | +6.5 | +8.9 | +32.4 | 36.0% | +7.0 pp | +25.6 pp | -32% | -64% |
| 0.45x | 40.4% | +1.7 (lfu) | +1.5 | +4.1 | +18.9 | 32.2% | +5.9 pp | +17.5 pp | -26% | -48% |
| 0.5x | 38.2% | +0.4 (task_aware) | +1.5 | +0.8 | +11.3 | 30.7% | +2.8 pp | +14.0 pp | -7% | -39% |

## T#1 tune window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.35x | 87.2% | +0.5 (task_aware) | +2.1 | +1.8 | +11.2 | 67.5% | +1.9 pp | +17.8 pp | -6% | -26% |
| 0.4x | 81.7% | +1.5 (output_first) | +2.0 | +0.8 | +16.0 | 67.0% | +1.6 pp | +18.2 pp | -7% | -34% |
| 0.45x | 71.0% | +2.5 (output_first) | +4.8 | +3.6 | +26.3 | 64.9% | +2.5 pp | +19.8 pp | -15% | -48% |
| 0.5x | 54.3% | +3.5 (task_aware) | +10.4 | +8.5 | +39.9 | 61.9% | +2.9 pp | +20.9 pp | -17% | -62% |
| 0.55x | 42.3% | +1.6 (task_aware) | +4.8 | +5.0 | +35.1 | 46.1% | +14.4 pp | +27.7 pp | -50% | -74% |
| 0.6x | 39.5% | +1.1 (task_aware) | +3.4 | +2.7 | +17.4 | 42.2% | +6.2 pp | +24.8 pp | -19% | -64% |
| 0.65x | 35.7% | -0.2 (task_aware) | +2.3 | +2.7 | +8.6 | 39.9% | +12.0 pp | +19.9 pp | -36% | -54% |

## T#2 held-out window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9x | 97.7% | +1.9 (task_aware) | +2.1 | +2.2 | +2.2 | 70.6% | +7.0 pp | +11.6 pp | -12% | -18% |
| 1x | 61.7% | +11.5 (lfu) | +14.7 | +17.6 | +28.0 | 69.5% | +8.0 pp | +12.5 pp | -28% | -39% |
| 1.075x | 52.7% | +5.2 (task_aware) | +5.4 | +8.6 | +14.8 | 68.0% | +9.1 pp | +13.9 pp | -31% | -44% |
| 1.15x | 49.0% | +1.4 (task_aware) | +0.6 | +2.1 | +4.6 | 68.3% | +9.3 pp | +13.8 pp | -25% | -38% |

## T#2 held-out window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.9x | 99.7% | +0.2 (task_aware) | +0.2 | +0.2 | +0.2 | 77.4% | +3.3 pp | +6.8 pp | -5% | -10% |
| 1x | 77.1% | +3.2 (task_aware) | +3.3 | +3.1 | +13.6 | 77.5% | +3.3 pp | +6.8 pp | -7% | -20% |
| 1.075x | 59.5% | +2.6 (lfu) | +2.9 | +3.0 | +10.9 | 77.7% | +2.9 pp | +6.6 pp | -10% | -24% |
| 1.15x | 51.0% | +2.7 (task_aware) | +2.7 | +2.0 | +6.1 | 77.7% | +3.3 pp | +6.6 pp | -9% | -24% |

## T#2 tune window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8x | 97.1% | +1.5 (task_aware) | +2.0 | +2.7 | +2.8 | 73.3% | +6.3 pp | +9.8 pp | -10% | -13% |
| 0.9x | 90.0% | +5.9 (lfu) | +6.2 | +7.0 | +8.2 | 72.9% | +6.7 pp | +10.2 pp | -17% | -23% |
| 1x | 69.0% | +8.1 (lfu) | +9.0 | +12.7 | +20.6 | 70.8% | +8.8 pp | +11.9 pp | -33% | -40% |
| 1.075x | 50.7% | +12.2 (lfu) | +11.6 | +13.3 | +16.6 | 70.0% | +9.3 pp | +12.5 pp | -35% | -42% |
| 1.15x | 37.9% | +0.8 (task_aware) | -2.4 | +3.2 | +7.8 | 70.2% | +8.5 pp | +12.3 pp | -27% | -38% |
| 1.25x | 40.9% | -0.1 (lecar) | -1.1 | -1.1 | -1.9 | 71.7% | +4.8 pp | +11.7 pp | -15% | -28% |

## T#2 tune window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.8x | 99.1% | +0.8 (output_first) | +0.8 | +0.7 | +0.8 | 79.1% | +2.8 pp | +6.0 pp | -3% | -8% |
| 0.9x | 96.5% | +1.0 (task_aware) | +0.9 | +1.2 | +2.6 | 79.0% | +2.8 pp | +6.1 pp | -5% | -11% |
| 1x | 78.1% | +9.1 (task_aware) | +7.2 | +8.6 | +16.4 | 79.0% | +2.8 pp | +6.0 pp | -10% | -23% |
| 1.075x | 64.6% | +1.5 (task_aware) | +1.8 | +1.7 | +6.2 | 78.9% | +3.1 pp | +6.2 pp | -11% | -23% |
| 1.15x | 41.2% | +3.3 (lfu) | +3.5 | +3.5 | +6.6 | 78.9% | +3.3 pp | +6.2 pp | -9% | -24% |
| 1.25x | 39.9% | -0.1 (lecar) | -0.6 | -0.7 | +3.3 | 79.1% | +3.2 pp | +6.2 pp | -6% | -22% |

## T#3 held-out window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.15x | 97.1% | +1.8 (output_first) | +1.8 | +1.8 | +2.6 | 25.9% | +4.3 pp | +17.6 pp | -3% | -8% |
| 1.25x | 76.0% | +3.3 (task_aware) | +3.3 | +3.3 | +8.0 | 25.6% | +4.8 pp | +17.9 pp | -6% | -15% |
| 1.365x | 33.9% | +3.3 (task_aware) | +3.1 | +3.1 | +15.1 | 25.5% | +5.0 pp | +18.0 pp | -8% | -24% |
| 1.45x | 24.3% | +0.0 (lfu) | +0.0 | +0.0 | +8.0 | 25.5% | +4.6 pp | +18.0 pp | -6% | -23% |

## T#3 tune window, 8,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 98.3% | +0.5 (lecar) | +0.4 | +0.4 | +1.7 | 21.6% | +2.9 pp | +19.9 pp | -1% | -6% |
| 1.15x | 89.1% | +0.0 (output_first) | +0.0 | +0.0 | +5.6 | 21.6% | +2.9 pp | +19.9 pp | -1% | -9% |
| 1.25x | 81.7% | +0.3 (task_aware) | +0.0 | +0.0 | +7.2 | 21.7% | +2.7 pp | +19.8 pp | -1% | -15% |
| 1.365x | 56.5% | +4.8 (output_first) | +4.8 | +4.8 | +17.9 | 21.1% | +3.1 pp | +20.4 pp | -5% | -25% |

## T#3 tune window, 13,000 blocks

| Load | LRU goodput | Best hand-written | Agent single | Agent multi | OPT | Hit ratio: LRU | best agent | OPT | Mean latency: best agent | OPT |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1x | 98.5% | +1.2 (task_aware) | +1.2 | +1.2 | +1.5 | 26.1% | +4.5 pp | +16.7 pp | -2% | -5% |
| 1.15x | 89.0% | +1.2 (task_aware) | +1.2 | +1.2 | +5.6 | 26.1% | +4.4 pp | +16.7 pp | -2% | -8% |
| 1.25x | 81.9% | +2.3 (task_aware) | +2.3 | +2.3 | +7.0 | 26.0% | +4.6 pp | +16.8 pp | -4% | -14% |
| 1.365x | 63.7% | +5.9 (task_aware) | +5.0 | +5.0 | +10.8 | 26.0% | +4.6 pp | +16.9 pp | -6% | -20% |
| 1.45x | 36.3% | +2.8 (task_aware) | +2.4 | +2.4 | +15.5 | 25.9% | +4.8 pp | +17.0 pp | -7% | -24% |
| 1.55x | 19.1% | +1.3 (task_aware) | +1.3 | +1.3 | +1.7 | 26.1% | +4.6 pp | +16.8 pp | -7% | -21% |
| 1.65x | 17.5% | +0.2 (task_aware) | +0.2 | — | +0.5 | 25.8% | +4.6 pp | +17.0 pp | -6% | -16% |
