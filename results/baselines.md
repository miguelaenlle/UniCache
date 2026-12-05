# Experiment 3: hand-written baselines on the agent's interface

Simulator, held-out window, whole replay. Gains are against LRU eviction with first come, first served admission.
Worst class: the largest goodput loss in any prompt-length or turn class. The UniCache and Continuum rows are our
re-implementations from the published algorithms, not the authors' code.

## T#1 held-out, 13,000 blocks, 0.5x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 81.8% | +0.0 pp | 1,729 ms (+0%) | 2.1 s | 2.8 s | +0.0 pp | 71.6% |
| FIFO | 69.7% | -12.2 pp | 2,247 ms (+30%) | 3.8 s | 4.7 s | -15.7 pp | 62.6% |
| LFU | 60.1% | -21.8 pp | 3,227 ms (+87%) | 3.7 s | 5.0 s | -39.7 pp | 41.2% |
| LeCaR | 81.6% | -0.3 pp | 1,682 ms (-3%) | 2.2 s | 2.6 s | -0.9 pp | 72.2% |
| Output first | 83.0% | +1.2 pp | 1,679 ms (-3%) | 1.8 s | 3.0 s | -0.7 pp | 72.5% |
| Task-aware (ours, uses task labels) | 83.2% | +1.3 pp | 1,653 ms (-4%) | 1.5 s | 2.0 s | +0.0 pp | 72.4% |
| UniCache, ported (uses task labels) | 85.0% | +3.1 pp | 1,586 ms (-8%) | 1.3 s | 1.9 s | -0.1 pp | 73.8% |
| UniCache, ported, plus output first | 85.2% | +3.4 pp | 1,580 ms (-9%) | 1.4 s | 2.3 s | +0.9 pp | 74.0% |
| OPT (offline oracle, maximizes cache hits) | 98.1% | +16.2 pp | 1,163 ms (-33%) | 0.5 s | 0.8 s | +2.1 pp | 87.4% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 79.7% | -2.1 pp | 1,785 ms (+3%) | 1.6 s | 24.7 s | -3.8 pp | 71.2% |
| Shortest prompt first, aged 500 tokens/s | 80.7% | -1.1 pp | 1,750 ms (+1%) | 2.8 s | 7.3 s | -2.4 pp | 71.5% |
| Returning sessions first | 81.3% | -0.6 pp | 1,716 ms (-1%) | 1.6 s | 8.5 s | -3.2 pp | 71.6% |
| Least attained service per session (Autellix-style, no preemption) | 80.4% | -1.5 pp | 1,743 ms (+1%) | 1.6 s | 27.8 s | -3.6 pp | 71.3% |
| Oracle: shortest output first (true output lengths) | 82.0% | +0.1 pp | 1,706 ms (-1%) | 1.4 s | 20.9 s | -1.3 pp | 71.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 82.8% | +1.0 pp | 1,659 ms (-4%) | 1.6 s | 5.6 s | -2.2 pp | 72.6% |
| Output first + oracle shortest output first | 82.7% | +0.9 pp | 1,657 ms (-4%) | 1.4 s | 18.8 s | -0.3 pp | 72.6% |
| Continuum-style, as published (cost weight 1) | 80.1% | -1.8 pp | 1,812 ms (+5%) | 2.7 s | 9.5 s | -4.4 pp | 70.4% |
| Continuum-style, cost weight chosen on the tune window (0.03) | 80.3% | -1.5 pp | 1,786 ms (+3%) | 2.3 s | 8.9 s | -4.3 pp | 70.7% |

## T#1 held-out, 13,000 blocks, 0.6x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 55.1% | +0.0 pp | 3,674 ms (+0%) | 10.1 s | 12.2 s | +0.0 pp | 66.2% |
| FIFO | 44.1% | -11.0 pp | 4,975 ms (+35%) | 11.8 s | 13.3 s | -16.4 pp | 57.9% |
| LFU | 44.2% | -10.9 pp | 5,553 ms (+51%) | 8.8 s | 10.5 s | -21.7 pp | 40.6% |
| LeCaR | 56.6% | +1.5 pp | 3,428 ms (-7%) | 9.7 s | 11.2 s | -0.6 pp | 67.0% |
| Output first | 57.5% | +2.4 pp | 3,507 ms (-5%) | 10.2 s | 12.5 s | -0.3 pp | 67.1% |
| Task-aware (ours, uses task labels) | 59.6% | +4.4 pp | 3,086 ms (-16%) | 6.9 s | 9.3 s | +0.4 pp | 68.4% |
| UniCache, ported (uses task labels) | 64.4% | +9.2 pp | 2,896 ms (-21%) | 8.0 s | 9.9 s | +1.2 pp | 70.0% |
| UniCache, ported, plus output first | 64.0% | +8.8 pp | 2,908 ms (-21%) | 8.0 s | 10.4 s | +1.6 pp | 69.8% |
| OPT (offline oracle, maximizes cache hits) | 92.4% | +37.3 pp | 1,475 ms (-60%) | 2.9 s | 3.6 s | +9.9 pp | 85.5% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 54.0% | -1.1 pp | 3,863 ms (+5%) | 25.6 s | 177.7 s | -15.4 pp | 64.9% |
| Shortest prompt first, aged 500 tokens/s | 50.0% | -5.1 pp | 5,443 ms (+48%) | 14.2 s | 20.4 s | -12.5 pp | 58.3% |
| Returning sessions first | 65.2% | +10.0 pp | 3,273 ms (-11%) | 29.4 s | 116.0 s | -5.9 pp | 70.6% |
| Least attained service per session (Autellix-style, no preemption) | 56.3% | +1.1 pp | 3,759 ms (+2%) | 22.5 s | 245.3 s | -12.0 pp | 65.0% |
| Oracle: shortest output first (true output lengths) | 57.1% | +2.0 pp | 3,782 ms (+3%) | 27.8 s | 217.2 s | -3.0 pp | 67.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 65.6% | +10.4 pp | 3,083 ms (-16%) | 25.4 s | 108.3 s | -5.0 pp | 71.4% |
| Output first + oracle shortest output first | 57.6% | +2.5 pp | 3,745 ms (+2%) | 26.8 s | 217.8 s | -3.4 pp | 68.0% |
| Continuum-style, as published (cost weight 1) | 63.4% | +8.3 pp | 3,353 ms (-9%) | 27.6 s | 121.3 s | -5.3 pp | 70.1% |
| Continuum-style, cost weight chosen on the tune window (0.03) | 61.6% | +6.5 pp | 3,768 ms (+3%) | 28.1 s | 352.5 s | -5.2 pp | 69.6% |

## T#2 held-out, 8,000 blocks, 1.0x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 61.7% | +0.0 pp | 5,347 ms (+0%) | 9.8 s | 10.3 s | +0.0 pp | 69.5% |
| FIFO | 57.3% | -4.4 pp | 6,016 ms (+13%) | 11.7 s | 12.3 s | -7.2 pp | 61.7% |
| LFU | 73.2% | +11.5 pp | 4,245 ms (-21%) | 5.9 s | 6.5 s | +0.0 pp | 61.8% |
| LeCaR | 67.5% | +5.8 pp | 4,647 ms (-13%) | 7.7 s | 8.0 s | +0.0 pp | 72.1% |
| Output first | 69.2% | +7.5 pp | 4,609 ms (-14%) | 8.0 s | 8.7 s | +0.5 pp | 72.7% |
| Task-aware (ours, uses task labels) | 72.3% | +10.6 pp | 4,253 ms (-20%) | 6.7 s | 7.1 s | +0.5 pp | 74.5% |
| UniCache, ported (uses task labels) | 76.7% | +15.0 pp | 3,996 ms (-25%) | 5.8 s | 6.4 s | +0.8 pp | 76.9% |
| UniCache, ported, plus output first | 75.8% | +14.1 pp | 4,033 ms (-25%) | 5.9 s | 6.6 s | +0.8 pp | 77.0% |
| OPT (offline oracle, maximizes cache hits) | 89.7% | +28.0 pp | 3,287 ms (-39%) | 3.0 s | 3.4 s | +1.1 pp | 82.0% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 91.2% | +29.5 pp | 4,909 ms (-8%) | 39.5 s | 217.1 s | +0.8 pp | 69.6% |
| Shortest prompt first, aged 500 tokens/s | 63.0% | +1.3 pp | 5,398 ms (+1%) | 11.1 s | 13.9 s | -3.0 pp | 69.3% |
| Returning sessions first | 73.6% | +11.9 pp | 7,984 ms (+49%) | 30.6 s | 34.0 s | -18.1 pp | 69.4% |
| Least attained service per session (Autellix-style, no preemption) | 90.6% | +28.9 pp | 4,405 ms (-18%) | 26.5 s | 183.9 s | +1.1 pp | 69.4% |
| Oracle: shortest output first (true output lengths) | 89.9% | +28.2 pp | 5,071 ms (-5%) | 29.9 s | 236.3 s | +1.1 pp | 69.5% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 74.8% | +13.1 pp | 6,880 ms (+29%) | 24.6 s | 27.1 s | -17.3 pp | 71.9% |
| Output first + oracle shortest output first | 92.1% | +30.4 pp | 4,444 ms (-17%) | 17.6 s | 219.5 s | +0.0 pp | 72.0% |
| Continuum-style, as published (cost weight 1) | 75.9% | +14.2 pp | 6,487 ms (+21%) | 22.7 s | 25.0 s | -14.7 pp | 71.7% |
| Continuum-style, cost weight chosen on the tune window (0.01) | 73.7% | +12.0 pp | 7,410 ms (+39%) | 28.7 s | 31.4 s | -18.2 pp | 70.3% |

## T#3 held-out, 13,000 blocks, 1.365x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 33.9% | +0.0 pp | 10,102 ms (+0%) | 15.9 s | 16.3 s | +0.0 pp | 25.5% |
| FIFO | 32.7% | -1.2 pp | 10,389 ms (+3%) | 16.4 s | 16.8 s | -1.8 pp | 22.9% |
| LFU | 34.5% | +0.6 pp | 9,994 ms (-1%) | 15.9 s | 16.3 s | +0.0 pp | 26.5% |
| LeCaR | 34.2% | +0.2 pp | 10,075 ms (-0%) | 15.8 s | 16.3 s | +0.0 pp | 25.6% |
| Output first | 37.0% | +3.1 pp | 9,249 ms (-8%) | 14.3 s | 15.2 s | +0.0 pp | 30.4% |
| Task-aware (ours, uses task labels) | 37.2% | +3.3 pp | 9,242 ms (-9%) | 14.3 s | 15.2 s | +0.0 pp | 30.9% |
| UniCache, ported (uses task labels) | 36.9% | +3.0 pp | 9,255 ms (-8%) | 14.5 s | 15.5 s | +0.0 pp | 26.1% |
| UniCache, ported, plus output first | 37.2% | +3.3 pp | 9,201 ms (-9%) | 14.5 s | 15.5 s | +0.0 pp | 26.8% |
| OPT (offline oracle, maximizes cache hits) | 49.0% | +15.1 pp | 7,724 ms (-24%) | 11.8 s | 12.5 s | +1.9 pp | 43.5% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 86.5% | +52.5 pp | 10,139 ms (+0%) | 132.9 s | 220.2 s | +1.9 pp | 25.0% |
| Shortest prompt first, aged 500 tokens/s | 35.5% | +1.6 pp | 10,169 ms (+1%) | 16.3 s | 22.2 s | -2.6 pp | 25.4% |
| Returning sessions first | 44.7% | +10.8 pp | 11,014 ms (+9%) | 22.1 s | 23.5 s | -4.2 pp | 25.9% |
| Least attained service per session (Autellix-style, no preemption) | 87.2% | +53.3 pp | 8,332 ms (-18%) | 87.2 s | 198.3 s | +3.8 pp | 24.9% |
| Oracle: shortest output first (true output lengths) | 86.8% | +52.9 pp | 7,163 ms (-29%) | 63.0 s | 194.9 s | +2.9 pp | 25.6% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 47.0% | +13.1 pp | 10,079 ms (-0%) | 20.4 s | 21.9 s | -1.2 pp | 30.2% |
| Output first + oracle shortest output first | 87.6% | +53.7 pp | 6,877 ms (-32%) | 54.5 s | 132.6 s | +1.9 pp | 30.0% |
| Continuum-style, as published (cost weight 1) | 45.4% | +11.5 pp | 10,267 ms (+2%) | 20.7 s | 22.2 s | -3.3 pp | 30.0% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 45.4% | +11.5 pp | 10,267 ms (+2%) | 20.7 s | 22.2 s | -3.3 pp | 30.0% |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.5x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 82.1% | +0.0 pp | 1,324 ms (+0%) | 1.2 s | 2.2 s | +0.0 pp | 74.0% |
| FIFO | 72.4% | -9.6 pp | 1,694 ms (+28%) | 1.7 s | 2.7 s | -12.8 pp | 65.6% |
| LFU | 57.9% | -24.1 pp | 3,023 ms (+128%) | 3.8 s | 5.2 s | -40.2 pp | 40.7% |
| LeCaR | 82.5% | +0.5 pp | 1,329 ms (+0%) | 1.2 s | 2.4 s | -0.0 pp | 74.0% |
| Output first | 82.7% | +0.7 pp | 1,308 ms (-1%) | 1.3 s | 2.2 s | -0.6 pp | 74.3% |
| Task-aware (ours, uses task labels) | 81.7% | -0.4 pp | 1,348 ms (+2%) | 1.4 s | 2.6 s | -1.4 pp | 74.0% |
| UniCache, ported (uses task labels) | 84.5% | +2.5 pp | 1,263 ms (-5%) | 1.2 s | 2.1 s | -0.1 pp | 75.5% |
| UniCache, ported, plus output first | 84.0% | +1.9 pp | 1,266 ms (-4%) | 1.1 s | 2.0 s | +0.1 pp | 75.6% |
| OPT (offline oracle, maximizes cache hits) | 98.8% | +16.7 pp | 867 ms (-34%) | 0.4 s | 0.9 s | +0.8 pp | 88.8% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 80.9% | -1.1 pp | 1,337 ms (+1%) | 1.1 s | 7.7 s | -1.8 pp | 73.7% |
| Shortest prompt first, aged 500 tokens/s | 81.2% | -0.8 pp | 1,347 ms (+2%) | 1.2 s | 3.9 s | -1.5 pp | 73.9% |
| Returning sessions first | 81.9% | -0.2 pp | 1,366 ms (+3%) | 1.2 s | 5.8 s | -1.3 pp | 73.8% |
| Least attained service per session (Autellix-style, no preemption) | 81.3% | -0.7 pp | 1,369 ms (+3%) | 1.3 s | 3.6 s | -1.3 pp | 73.5% |
| Oracle: shortest output first (true output lengths) | 81.2% | -0.8 pp | 1,338 ms (+1%) | 1.3 s | 4.2 s | -2.2 pp | 73.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 82.8% | +0.8 pp | 1,305 ms (-1%) | 1.3 s | 6.6 s | -0.7 pp | 74.5% |
| Output first + oracle shortest output first | 83.0% | +0.9 pp | 1,314 ms (-1%) | 1.3 s | 6.8 s | -1.0 pp | 74.6% |
| Continuum-style, as published (cost weight 1) | 82.0% | -0.1 pp | 1,355 ms (+2%) | 1.3 s | 3.5 s | -1.7 pp | 73.0% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 82.0% | -0.1 pp | 1,355 ms (+2%) | 1.3 s | 3.5 s | -1.7 pp | 73.0% |

## T#7 held-out (ALFRED and ShareGPT only), 13,000 blocks, 0.6x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 67.6% | +0.0 pp | 2,252 ms (+0%) | 5.8 s | 6.9 s | +0.0 pp | 70.8% |
| FIFO | 51.3% | -16.2 pp | 3,920 ms (+74%) | 9.7 s | 11.1 s | -20.3 pp | 59.6% |
| LFU | 48.7% | -18.8 pp | 4,613 ms (+105%) | 7.8 s | 9.0 s | -27.0 pp | 41.3% |
| LeCaR | 64.3% | -3.2 pp | 2,448 ms (+9%) | 6.4 s | 8.3 s | -4.6 pp | 70.0% |
| Output first | 66.4% | -1.2 pp | 2,266 ms (+1%) | 5.6 s | 7.1 s | -1.6 pp | 71.1% |
| Task-aware (ours, uses task labels) | 64.6% | -3.0 pp | 2,625 ms (+17%) | 7.0 s | 8.7 s | -5.4 pp | 68.9% |
| UniCache, ported (uses task labels) | 69.0% | +1.4 pp | 2,071 ms (-8%) | 4.5 s | 5.4 s | +0.0 pp | 72.4% |
| UniCache, ported, plus output first | 70.6% | +3.0 pp | 1,934 ms (-14%) | 4.1 s | 5.2 s | -0.4 pp | 73.0% |
| OPT (offline oracle, maximizes cache hits) | 95.6% | +28.1 pp | 980 ms (-56%) | 0.6 s | 1.1 s | +0.0 pp | 87.7% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 64.9% | -2.7 pp | 2,149 ms (-5%) | 3.9 s | 49.7 s | -4.4 pp | 70.8% |
| Shortest prompt first, aged 500 tokens/s | 60.1% | -7.4 pp | 3,610 ms (+60%) | 10.8 s | 15.8 s | -14.3 pp | 64.4% |
| Returning sessions first | 68.8% | +1.2 pp | 1,995 ms (-11%) | 5.2 s | 56.8 s | -0.3 pp | 72.4% |
| Least attained service per session (Autellix-style, no preemption) | 64.6% | -3.0 pp | 2,187 ms (-3%) | 4.0 s | 69.9 s | -4.3 pp | 70.6% |
| Oracle: shortest output first (true output lengths) | 66.8% | -0.7 pp | 2,133 ms (-5%) | 5.8 s | 52.4 s | -1.9 pp | 71.3% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 69.4% | +1.8 pp | 2,028 ms (-10%) | 5.1 s | 55.0 s | -0.4 pp | 72.5% |
| Output first + oracle shortest output first | 67.2% | -0.4 pp | 2,065 ms (-8%) | 4.7 s | 65.6 s | -1.0 pp | 72.0% |
| Continuum-style, as published (cost weight 1) | 66.1% | -1.5 pp | 2,143 ms (-5%) | 6.3 s | 83.0 s | -4.0 pp | 71.5% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 66.1% | -1.5 pp | 2,143 ms (-5%) | 6.3 s | 83.0 s | -4.0 pp | 71.5% |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.0x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 52.2% | +0.0 pp | 19,800 ms (+0%) | 42.7 s | 49.8 s | +0.0 pp | 52.5% |
| FIFO | 28.0% | -24.2 pp | 37,256 ms (+88%) | 71.9 s | 76.8 s | -28.0 pp | 29.2% |
| LFU | 38.2% | -14.0 pp | 28,930 ms (+46%) | 65.8 s | 69.5 s | -16.5 pp | 39.3% |
| LeCaR | 53.8% | +1.7 pp | 19,100 ms (-4%) | 39.9 s | 43.2 s | +0.8 pp | 53.7% |
| Output first | 52.8% | +0.7 pp | 19,413 ms (-2%) | 42.1 s | 44.5 s | -0.8 pp | 53.4% |
| Task-aware (ours, uses task labels) | 52.6% | +0.4 pp | 20,130 ms (+2%) | 41.5 s | 44.5 s | -0.8 pp | 52.0% |
| UniCache, ported (uses task labels) | 39.6% | -12.5 pp | 28,237 ms (+43%) | 62.5 s | 67.6 s | -14.9 pp | 40.8% |
| UniCache, ported, plus output first | 39.6% | -12.5 pp | 28,237 ms (+43%) | 62.5 s | 67.6 s | -14.9 pp | 40.8% |
| OPT (offline oracle, maximizes cache hits) | 86.4% | +34.3 pp | 8,009 ms (-60%) | 11.1 s | 16.1 s | +16.9 pp | 79.9% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 62.5% | +10.3 pp | 18,106 ms (-9%) | 160.4 s | 620.8 s | -15.3 pp | 53.0% |
| Shortest prompt first, aged 500 tokens/s | 58.1% | +6.0 pp | 16,804 ms (-15%) | 45.7 s | 68.7 s | -5.1 pp | 51.8% |
| Returning sessions first | 58.7% | +6.5 pp | 30,170 ms (+52%) | 202.9 s | 229.0 s | -3.4 pp | 62.4% |
| Least attained service per session (Autellix-style, no preemption) | 62.3% | +10.1 pp | 17,212 ms (-13%) | 107.0 s | 695.9 s | -3.3 pp | 54.6% |
| Oracle: shortest output first (true output lengths) | 61.8% | +9.7 pp | 16,969 ms (-14%) | 66.9 s | 647.1 s | -30.5 pp | 53.0% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 58.6% | +6.4 pp | 26,912 ms (+36%) | 187.2 s | 201.7 s | -5.1 pp | 61.6% |
| Output first + oracle shortest output first | 61.6% | +9.4 pp | 17,212 ms (-13%) | 106.2 s | 633.0 s | -28.8 pp | 53.1% |
| Continuum-style, as published (cost weight 1) | 59.0% | +6.8 pp | 26,918 ms (+36%) | 172.2 s | 182.9 s | -8.5 pp | 62.1% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 59.0% | +6.8 pp | 26,918 ms (+36%) | 172.2 s | 182.9 s | -8.5 pp | 62.1% |

## FreeInference held-out (coding agents, next hour), 13,000 blocks, 3.5x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 30.0% | +0.0 pp | 38,343 ms (+0%) | 77.8 s | 82.1 s | +0.0 pp | 34.0% |
| FIFO | 25.3% | -4.6 pp | 44,083 ms (+15%) | 84.9 s | 86.6 s | -20.3 pp | 25.9% |
| LFU | 29.0% | -1.0 pp | 40,056 ms (+4%) | 77.3 s | 80.0 s | -6.8 pp | 31.6% |
| LeCaR | 29.9% | -0.1 pp | 37,957 ms (-1%) | 74.3 s | 78.7 s | -2.4 pp | 34.2% |
| Output first | 29.7% | -0.3 pp | 38,408 ms (+0%) | 74.8 s | 77.9 s | -0.6 pp | 33.8% |
| Task-aware (ours, uses task labels) | 29.8% | -0.2 pp | 40,238 ms (+5%) | 79.6 s | 83.4 s | -0.3 pp | 33.9% |
| UniCache, ported (uses task labels) | 28.8% | -1.2 pp | 39,972 ms (+4%) | 77.0 s | 79.6 s | -8.5 pp | 31.9% |
| UniCache, ported, plus output first | 28.8% | -1.2 pp | 39,972 ms (+4%) | 77.0 s | 79.6 s | -8.5 pp | 31.9% |
| OPT (offline oracle, maximizes cache hits) | 30.9% | +0.9 pp | 37,083 ms (-3%) | 75.2 s | 79.4 s | +0.0 pp | 35.5% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 50.0% | +20.0 pp | 34,020 ms (-11%) | 634.5 s | 1270.0 s | -22.0 pp | 38.2% |
| Shortest prompt first, aged 500 tokens/s | 36.6% | +6.6 pp | 33,931 ms (-12%) | 81.2 s | 97.7 s | -3.4 pp | 35.2% |
| Returning sessions first | 37.7% | +7.8 pp | 86,336 ms (+125%) | 468.5 s | 488.4 s | -11.9 pp | 46.4% |
| Least attained service per session (Autellix-style, no preemption) | 48.1% | +18.1 pp | 30,980 ms (-19%) | 346.1 s | 966.0 s | -0.3 pp | 37.7% |
| Oracle: shortest output first (true output lengths) | 46.5% | +16.5 pp | 29,929 ms (-22%) | 717.0 s | 1105.9 s | -44.1 pp | 39.4% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 36.9% | +6.9 pp | 82,722 ms (+116%) | 441.6 s | 457.2 s | -10.2 pp | 46.2% |
| Output first + oracle shortest output first | 46.9% | +16.9 pp | 29,604 ms (-23%) | 708.0 s | 1069.8 s | -39.0 pp | 39.6% |
| Continuum-style, as published (cost weight 1) | 38.6% | +8.7 pp | 78,071 ms (+104%) | 433.8 s | 453.9 s | -3.4 pp | 48.1% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 38.6% | +8.7 pp | 78,071 ms (+104%) | 433.8 s | 453.9 s | -3.4 pp | 48.1% |

## Chutes held-out (chat, next 90 minutes), 13,000 blocks, 11.0x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 59.6% | +0.0 pp | 4,430 ms (+0%) | 5.0 s | 5.8 s | +0.0 pp | 51.8% |
| FIFO | 59.2% | -0.4 pp | 4,657 ms (+5%) | 5.9 s | 6.9 s | -3.0 pp | 48.1% |
| LFU | 61.9% | +2.3 pp | 4,425 ms (-0%) | 4.4 s | 5.0 s | +2.1 pp | 52.3% |
| LeCaR | 62.3% | +2.7 pp | 4,328 ms (-2%) | 4.6 s | 5.4 s | +1.0 pp | 52.5% |
| Output first | 61.3% | +1.6 pp | 4,399 ms (-1%) | 4.5 s | 5.3 s | +0.0 pp | 52.2% |
| Task-aware (ours, uses task labels) | 58.3% | -1.3 pp | 4,452 ms (+0%) | 3.8 s | 5.5 s | -1.4 pp | 50.7% |
| UniCache, ported (uses task labels) | 56.7% | -2.9 pp | 4,818 ms (+9%) | 6.1 s | 6.8 s | -6.4 pp | 48.1% |
| UniCache, ported, plus output first | 56.7% | -2.9 pp | 4,818 ms (+9%) | 6.1 s | 6.8 s | -6.4 pp | 48.1% |
| OPT (offline oracle, maximizes cache hits) | 66.7% | +7.1 pp | 4,004 ms (-10%) | 3.4 s | 4.7 s | +5.5 pp | 58.3% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 66.5% | +6.8 pp | 4,257 ms (-4%) | 3.6 s | 8.1 s | -11.7 pp | 51.7% |
| Shortest prompt first, aged 500 tokens/s | 69.0% | +9.4 pp | 4,267 ms (-4%) | 3.3 s | 8.1 s | -10.6 pp | 51.6% |
| Returning sessions first | 61.7% | +2.1 pp | 4,381 ms (-1%) | 4.6 s | 5.4 s | +0.5 pp | 52.2% |
| Least attained service per session (Autellix-style, no preemption) | 62.5% | +2.8 pp | 4,409 ms (-0%) | 5.4 s | 6.2 s | +0.5 pp | 51.7% |
| Oracle: shortest output first (true output lengths) | 59.0% | -0.6 pp | 4,268 ms (-4%) | 3.5 s | 7.5 s | -1.0 pp | 51.7% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 63.2% | +3.6 pp | 4,364 ms (-1%) | 4.6 s | 5.4 s | +0.5 pp | 52.6% |
| Output first + oracle shortest output first | 58.9% | -0.8 pp | 4,265 ms (-4%) | 3.5 s | 7.6 s | -1.0 pp | 51.9% |
| Continuum-style, as published (cost weight 1) | 60.9% | +1.2 pp | 4,415 ms (-0%) | 4.5 s | 5.3 s | +0.5 pp | 52.3% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 60.9% | +1.2 pp | 4,415 ms (-0%) | 4.5 s | 5.3 s | +0.5 pp | 52.3% |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.12x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 74.8% | +0.0 pp | 28,039 ms (+0%) | 27.8 s | 47.5 s | +0.0 pp | 16.8% |
| FIFO | 71.8% | -3.0 pp | 29,223 ms (+4%) | 37.3 s | 48.6 s | -4.1 pp | 16.0% |
| LFU | 79.8% | +5.1 pp | 26,206 ms (-7%) | 22.1 s | 41.1 s | +3.4 pp | 21.7% |
| LeCaR | 75.5% | +0.7 pp | 27,721 ms (-1%) | 25.4 s | 44.8 s | +0.2 pp | 17.2% |
| Output first | 76.7% | +2.0 pp | 27,431 ms (-2%) | 24.6 s | 43.8 s | +0.9 pp | 18.3% |
| Task-aware (ours, uses task labels) | 71.4% | -3.4 pp | 29,401 ms (+5%) | 40.0 s | 52.2 s | -4.8 pp | 18.1% |
| UniCache, ported (uses task labels) | 72.6% | -2.2 pp | 29,026 ms (+4%) | 28.2 s | 44.2 s | -2.9 pp | 12.6% |
| UniCache, ported, plus output first | 72.6% | -2.2 pp | 29,026 ms (+4%) | 28.2 s | 44.2 s | -2.9 pp | 12.6% |
| OPT (offline oracle, maximizes cache hits) | 81.2% | +6.4 pp | 25,355 ms (-10%) | 23.6 s | 41.1 s | +4.8 pp | 26.2% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 85.0% | +10.2 pp | 27,354 ms (-2%) | 37.1 s | 207.6 s | +5.8 pp | 17.2% |
| Shortest prompt first, aged 500 tokens/s | 81.9% | +7.1 pp | 27,401 ms (-2%) | 29.2 s | 55.9 s | +2.9 pp | 17.1% |
| Returning sessions first | 78.9% | +4.1 pp | 28,041 ms (+0%) | 37.8 s | 69.5 s | -0.3 pp | 16.8% |
| Least attained service per session (Autellix-style, no preemption) | 81.3% | +6.5 pp | 28,486 ms (+2%) | 47.0 s | 475.1 s | +2.5 pp | 17.1% |
| Oracle: shortest output first (true output lengths) | 81.0% | +6.2 pp | 27,490 ms (-2%) | 23.5 s | 203.8 s | +4.0 pp | 16.5% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 80.0% | +5.2 pp | 27,549 ms (-2%) | 39.3 s | 73.0 s | +0.9 pp | 18.2% |
| Output first + oracle shortest output first | 80.8% | +6.0 pp | 27,119 ms (-3%) | 25.5 s | 171.7 s | +4.3 pp | 18.1% |
| Continuum-style, as published (cost weight 1) | 80.0% | +5.2 pp | 27,502 ms (-2%) | 39.9 s | 70.9 s | +1.0 pp | 18.5% |
| Continuum-style, cost weight chosen on the tune window (0.1) | 80.1% | +5.3 pp | 27,416 ms (-2%) | 38.5 s | 71.0 s | +1.2 pp | 18.9% |

## Bailian coder held-out (coding assistant, next 20 minutes), 13,000 blocks, 0.13x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 46.1% | +0.0 pp | 41,329 ms (+0%) | 77.0 s | 90.5 s | +0.0 pp | 13.0% |
| FIFO | 37.1% | -9.0 pp | 47,270 ms (+14%) | 92.5 s | 106.4 s | -10.6 pp | 11.8% |
| LFU | 50.5% | +4.4 pp | 39,165 ms (-5%) | 72.5 s | 82.7 s | +3.4 pp | 15.9% |
| LeCaR | 45.4% | -0.7 pp | 41,703 ms (+1%) | 80.1 s | 93.8 s | -2.0 pp | 12.8% |
| Output first | 46.2% | +0.2 pp | 41,505 ms (+0%) | 79.0 s | 94.8 s | -0.7 pp | 13.5% |
| Task-aware (ours, uses task labels) | 33.3% | -12.8 pp | 58,640 ms (+42%) | 118.6 s | 131.8 s | -14.9 pp | 13.0% |
| UniCache, ported (uses task labels) | 43.8% | -2.3 pp | 42,059 ms (+2%) | 76.1 s | 89.4 s | -2.6 pp | 11.3% |
| UniCache, ported, plus output first | 43.8% | -2.3 pp | 42,059 ms (+2%) | 76.1 s | 89.4 s | -2.6 pp | 11.3% |
| OPT (offline oracle, maximizes cache hits) | 53.3% | +7.2 pp | 38,419 ms (-7%) | 71.1 s | 85.2 s | +6.0 pp | 19.0% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 69.1% | +23.0 pp | 37,897 ms (-8%) | 202.4 s | 640.2 s | +9.7 pp | 14.0% |
| Shortest prompt first, aged 500 tokens/s | 52.3% | +6.2 pp | 40,991 ms (-1%) | 74.8 s | 98.7 s | +0.2 pp | 12.9% |
| Returning sessions first | 54.7% | +8.7 pp | 41,856 ms (+1%) | 109.3 s | 137.7 s | -1.0 pp | 13.3% |
| Least attained service per session (Autellix-style, no preemption) | 59.8% | +13.8 pp | 47,716 ms (+15%) | 332.8 s | 3097.3 s | +4.9 pp | 14.2% |
| Oracle: shortest output first (true output lengths) | 57.8% | +11.8 pp | 36,899 ms (-11%) | 119.4 s | 568.1 s | +7.1 pp | 12.6% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 55.9% | +9.9 pp | 42,130 ms (+2%) | 118.1 s | 149.0 s | +0.3 pp | 13.9% |
| Output first + oracle shortest output first | 58.5% | +12.4 pp | 36,108 ms (-13%) | 102.3 s | 792.3 s | +7.9 pp | 13.1% |
| Continuum-style, as published (cost weight 1) | 56.4% | +10.4 pp | 41,571 ms (+1%) | 109.9 s | 137.5 s | +0.8 pp | 14.2% |
| Continuum-style, cost weight chosen on the tune window (0.1) | 56.5% | +10.4 pp | 41,354 ms (+0%) | 110.8 s | 139.7 s | +0.3 pp | 14.4% |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.14x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 86.8% | +0.0 pp | 63,125 ms (+0%) | 96.8 s | 132.4 s | +0.0 pp | 22.7% |
| FIFO | 86.4% | -0.4 pp | 63,796 ms (+1%) | 99.8 s | 136.1 s | -0.5 pp | 20.7% |
| LFU | 86.8% | +0.0 pp | 62,907 ms (-0%) | 97.0 s | 131.0 s | -0.4 pp | 25.1% |
| LeCaR | 86.8% | +0.0 pp | 63,125 ms (+0%) | 96.8 s | 132.4 s | +0.0 pp | 22.7% |
| Output first | 86.9% | +0.2 pp | 62,978 ms (-0%) | 97.4 s | 133.3 s | -0.1 pp | 24.8% |
| Task-aware (ours, uses task labels) | 85.8% | -0.9 pp | 64,263 ms (+2%) | 103.1 s | 143.8 s | -1.4 pp | 24.9% |
| UniCache, ported (uses task labels) | 86.5% | -0.3 pp | 63,119 ms (-0%) | 96.2 s | 133.2 s | -0.6 pp | 20.9% |
| UniCache, ported, plus output first | 86.5% | -0.3 pp | 63,119 ms (-0%) | 96.2 s | 133.2 s | -0.6 pp | 20.9% |
| OPT (offline oracle, maximizes cache hits) | 87.4% | +0.6 pp | 62,503 ms (-1%) | 94.3 s | 128.8 s | +0.0 pp | 29.1% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 91.3% | +4.5 pp | 62,087 ms (-2%) | 104.6 s | 910.1 s | +0.5 pp | 23.1% |
| Shortest prompt first, aged 500 tokens/s | 87.5% | +0.7 pp | 63,431 ms (+0%) | 100.1 s | 194.9 s | -0.2 pp | 22.8% |
| Returning sessions first | 86.6% | -0.2 pp | 63,196 ms (+0%) | 99.4 s | 140.9 s | -0.4 pp | 22.8% |
| Least attained service per session (Autellix-style, no preemption) | 87.4% | +0.6 pp | 64,262 ms (+2%) | 37.7 s | 672.2 s | -0.9 pp | 22.5% |
| Oracle: shortest output first (true output lengths) | 89.4% | +2.7 pp | 61,037 ms (-3%) | 78.5 s | 185.1 s | +1.5 pp | 22.6% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 86.9% | +0.2 pp | 62,989 ms (-0%) | 100.5 s | 142.8 s | -0.1 pp | 24.8% |
| Output first + oracle shortest output first | 89.5% | +2.8 pp | 60,818 ms (-4%) | 73.9 s | 178.5 s | +1.3 pp | 24.6% |
| Continuum-style, as published (cost weight 1) | 87.0% | +0.2 pp | 63,024 ms (-0%) | 101.1 s | 142.3 s | -0.1 pp | 24.7% |
| Continuum-style, cost weight chosen on the tune window (0.3) | 87.0% | +0.2 pp | 63,024 ms (-0%) | 101.1 s | 142.3 s | -0.1 pp | 24.7% |

## Bailian thinking held-out (reasoning chat, second hour), 13,000 blocks, 0.16x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 60.3% | +0.0 pp | 96,083 ms (+0%) | 214.2 s | 234.5 s | +0.0 pp | 22.0% |
| FIFO | 55.2% | -5.1 pp | 113,373 ms (+18%) | 249.9 s | 345.9 s | -6.6 pp | 20.6% |
| LFU | 60.9% | +0.6 pp | 94,614 ms (-2%) | 205.3 s | 228.9 s | +0.0 pp | 23.5% |
| LeCaR | 59.9% | -0.4 pp | 96,450 ms (+0%) | 214.3 s | 234.8 s | -1.1 pp | 22.0% |
| Output first | 60.9% | +0.7 pp | 94,405 ms (-2%) | 210.3 s | 233.4 s | +0.0 pp | 23.7% |
| Task-aware (ours, uses task labels) | 54.4% | -5.9 pp | 122,539 ms (+28%) | 260.8 s | 311.0 s | -8.6 pp | 23.6% |
| UniCache, ported (uses task labels) | 60.7% | +0.4 pp | 95,071 ms (-1%) | 207.1 s | 227.2 s | -3.3 pp | 20.2% |
| UniCache, ported, plus output first | 60.7% | +0.4 pp | 95,071 ms (-1%) | 207.1 s | 227.2 s | -3.3 pp | 20.2% |
| OPT (offline oracle, maximizes cache hits) | 63.2% | +3.0 pp | 91,679 ms (-5%) | 200.6 s | 225.7 s | +2.2 pp | 26.8% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 79.2% | +19.0 pp | 91,309 ms (-5%) | 700.5 s | 2527.6 s | -6.7 pp | 22.4% |
| Shortest prompt first, aged 500 tokens/s | 62.5% | +2.2 pp | 96,935 ms (+1%) | 224.4 s | 291.4 s | -6.7 pp | 22.0% |
| Returning sessions first | 60.0% | -0.3 pp | 98,420 ms (+2%) | 229.0 s | 255.3 s | -1.2 pp | 21.8% |
| Least attained service per session (Autellix-style, no preemption) | 63.9% | +3.6 pp | 117,184 ms (+22%) | 47.9 s | 6664.3 s | -3.1 pp | 21.6% |
| Oracle: shortest output first (true output lengths) | 68.9% | +8.7 pp | 81,175 ms (-16%) | 308.1 s | 995.0 s | -3.3 pp | 21.8% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 60.9% | +0.7 pp | 96,850 ms (+1%) | 225.5 s | 252.1 s | +0.0 pp | 23.6% |
| Output first + oracle shortest output first | 67.9% | +7.6 pp | 82,111 ms (-15%) | 328.2 s | 998.5 s | +0.0 pp | 23.6% |
| Continuum-style, as published (cost weight 1) | 60.8% | +0.5 pp | 97,160 ms (+1%) | 227.4 s | 252.1 s | -0.0 pp | 23.5% |
| Continuum-style, cost weight chosen on the tune window (0.3) | 60.8% | +0.5 pp | 97,160 ms (+1%) | 227.4 s | 252.1 s | -0.0 pp | 23.5% |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.2x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 66.4% | +0.0 pp | 7,827 ms (+0%) | 14.6 s | 21.4 s | +0.0 pp | 42.1% |
| FIFO | 64.4% | -2.0 pp | 8,105 ms (+4%) | 17.0 s | 22.9 s | -6.5 pp | 40.6% |
| LFU | 67.1% | +0.7 pp | 7,595 ms (-3%) | 14.1 s | 19.8 s | -3.2 pp | 42.9% |
| LeCaR | 66.5% | +0.1 pp | 7,825 ms (-0%) | 14.8 s | 21.8 s | -3.2 pp | 42.1% |
| Output first | 66.2% | -0.1 pp | 7,835 ms (+0%) | 14.6 s | 21.5 s | -0.3 pp | 42.1% |
| Task-aware (ours, uses task labels) | 65.9% | -0.5 pp | 7,978 ms (+2%) | 15.9 s | 26.1 s | -0.7 pp | 42.1% |
| UniCache, ported (uses task labels) | 62.9% | -3.5 pp | 8,223 ms (+5%) | 16.6 s | 24.2 s | -4.8 pp | 40.4% |
| UniCache, ported, plus output first | 62.9% | -3.5 pp | 8,223 ms (+5%) | 16.6 s | 24.2 s | -4.8 pp | 40.4% |
| OPT (offline oracle, maximizes cache hits) | 68.9% | +2.5 pp | 7,393 ms (-6%) | 14.3 s | 24.7 s | +0.0 pp | 44.3% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 68.8% | +2.4 pp | 7,508 ms (-4%) | 5.6 s | 78.9 s | -1.6 pp | 42.0% |
| Shortest prompt first, aged 500 tokens/s | 68.6% | +2.2 pp | 7,533 ms (-4%) | 6.5 s | 44.8 s | +0.0 pp | 42.1% |
| Returning sessions first | 66.5% | +0.1 pp | 7,890 ms (+1%) | 18.1 s | 27.2 s | -0.3 pp | 42.2% |
| Least attained service per session (Autellix-style, no preemption) | 66.3% | -0.1 pp | 7,787 ms (-1%) | 9.8 s | 91.4 s | -9.7 pp | 42.1% |
| Oracle: shortest output first (true output lengths) | 68.5% | +2.2 pp | 7,647 ms (-2%) | 8.7 s | 83.6 s | +0.8 pp | 42.1% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 66.7% | +0.3 pp | 7,827 ms (+0%) | 16.0 s | 26.2 s | -0.1 pp | 42.4% |
| Output first + oracle shortest output first | 68.6% | +2.2 pp | 7,655 ms (-2%) | 8.9 s | 82.1 s | -3.2 pp | 42.2% |
| Continuum-style, as published (cost weight 1) | 66.5% | +0.1 pp | 7,870 ms (+1%) | 17.8 s | 27.5 s | -0.2 pp | 42.3% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 66.5% | +0.1 pp | 7,870 ms (+1%) | 17.8 s | 27.5 s | -0.2 pp | 42.3% |

## Mooncake toolagent held-out (tool agents, next 20 minutes), 13,000 blocks, 0.22x

| Policy | Goodput | Gain | Mean latency | p99 first-token time | Worst first-token time | Worst class | Hit ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Eviction (admission: first come, first served)** | | | | | | | |
| LRU (vLLM default) | 54.2% | +0.0 pp | 10,250 ms (+0%) | 22.9 s | 28.2 s | +0.0 pp | 41.1% |
| FIFO | 50.3% | -4.0 pp | 10,868 ms (+6%) | 22.5 s | 29.8 s | -6.5 pp | 39.4% |
| LFU | 55.2% | +0.9 pp | 9,883 ms (-4%) | 22.8 s | 27.5 s | -4.8 pp | 42.0% |
| LeCaR | 53.8% | -0.5 pp | 10,321 ms (+1%) | 22.5 s | 28.7 s | -9.7 pp | 41.0% |
| Output first | 53.9% | -0.3 pp | 10,188 ms (-1%) | 23.1 s | 29.3 s | -3.2 pp | 41.3% |
| Task-aware (ours, uses task labels) | 54.2% | -0.0 pp | 10,690 ms (+4%) | 26.2 s | 30.2 s | -9.7 pp | 41.1% |
| UniCache, ported (uses task labels) | 51.9% | -2.3 pp | 10,629 ms (+4%) | 24.1 s | 31.0 s | -3.3 pp | 39.9% |
| UniCache, ported, plus output first | 51.9% | -2.3 pp | 10,629 ms (+4%) | 24.1 s | 31.0 s | -3.3 pp | 39.9% |
| OPT (offline oracle, maximizes cache hits) | 56.1% | +1.9 pp | 9,588 ms (-6%) | 21.3 s | 30.5 s | -6.5 pp | 43.0% |
| **Scheduling order (eviction: LRU)** | | | | | | | |
| Shortest prompt first | 59.1% | +4.9 pp | 9,275 ms (-10%) | 13.2 s | 138.6 s | -8.1 pp | 40.9% |
| Shortest prompt first, aged 500 tokens/s | 59.1% | +4.9 pp | 9,260 ms (-10%) | 19.7 s | 55.3 s | -6.5 pp | 41.0% |
| Returning sessions first | 54.5% | +0.2 pp | 10,431 ms (+2%) | 31.0 s | 40.6 s | -8.1 pp | 41.3% |
| Least attained service per session (Autellix-style, no preemption) | 55.8% | +1.5 pp | 9,911 ms (-3%) | 16.7 s | 181.3 s | -3.2 pp | 40.7% |
| Oracle: shortest output first (true output lengths) | 60.3% | +6.1 pp | 9,291 ms (-9%) | 22.2 s | 155.8 s | -6.5 pp | 41.2% |
| **Joint** | | | | | | | |
| Output first + returning sessions first | 55.1% | +0.9 pp | 10,374 ms (+1%) | 31.7 s | 40.7 s | +0.0 pp | 41.4% |
| Output first + oracle shortest output first | 58.7% | +4.5 pp | 9,568 ms (-7%) | 25.7 s | 145.8 s | -3.2 pp | 40.8% |
| Continuum-style, as published (cost weight 1) | 55.1% | +0.9 pp | 10,373 ms (+1%) | 31.7 s | 40.7 s | +0.0 pp | 41.4% |
| Continuum-style, cost weight chosen on the tune window (1.0) | 55.1% | +0.9 pp | 10,373 ms (+1%) | 31.7 s | 40.7 s | +0.0 pp | 41.4% |
