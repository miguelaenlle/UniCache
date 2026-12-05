# Scheduling order x eviction policy (simulator, whole replay)

Gains are against first come, first served with LRU eviction in the same configuration.
Long prompts: 2,000 tokens and over.

## T#2 held-out, 8,000 blocks, 1.0x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 61.7% | +0.0 pp | 2,249 ms (+0%) | 5,347 ms (+0%) | 9.8 s | 10.3 s | 86.0% (1,100) | 69.5% |
| LRU | Shortest prompt first | 91.2% | +29.5 pp | 1,851 ms (-18%) | 4,909 ms (-8%) | 39.5 s | 217.1 s | 94.7% (1,100) | 69.6% |
| LRU | Shortest prompt first, aged 500 tokens/s | 63.0% | +1.3 pp | 2,312 ms (+3%) | 5,398 ms (+1%) | 11.1 s | 13.9 s | 86.8% (1,100) | 69.3% |
| LRU | Returning sessions first | 73.6% | +11.9 pp | 4,727 ms (+110%) | 7,984 ms (+49%) | 30.6 s | 34.0 s | 95.1% (1,100) | 69.4% |
| LRU | Least attained service per session first | 90.6% | +28.9 pp | 1,387 ms (-38%) | 4,405 ms (-18%) | 26.5 s | 183.9 s | 95.0% (1,100) | 69.4% |
| LRU | Oracle: shortest output first (true output lengths) | 89.9% | +28.2 pp | 1,820 ms (-19%) | 5,071 ms (-5%) | 29.9 s | 236.3 s | 96.9% (1,100) | 69.5% |
| Agent (agent_t2_multi_a) | First come, first served (vLLM default) | 79.3% | +17.6 pp | 996 ms (-56%) | 3,860 ms (-28%) | 5.2 s | 5.7 s | 94.0% (1,100) | 77.5% |
| Agent (agent_t2_multi_a) | Shortest prompt first | 93.2% | +31.5 pp | 871 ms (-61%) | 3,723 ms (-30%) | 15.0 s | 94.3 s | 95.8% (1,100) | 76.8% |
| Agent (agent_t2_multi_a) | Shortest prompt first, aged 500 tokens/s | 79.6% | +17.9 pp | 961 ms (-57%) | 3,809 ms (-29%) | 6.5 s | 10.7 s | 92.8% (1,100) | 77.5% |
| Agent (agent_t2_multi_a) | Returning sessions first | 81.3% | +19.6 pp | 1,662 ms (-26%) | 4,614 ms (-14%) | 14.1 s | 15.2 s | 99.1% (1,100) | 77.5% |
| Agent (agent_t2_multi_a) | Least attained service per session first | 94.0% | +32.3 pp | 750 ms (-67%) | 3,570 ms (-33%) | 14.7 s | 60.8 s | 97.1% (1,100) | 77.2% |
| Agent (agent_t2_multi_a) | Oracle: shortest output first (true output lengths) | 95.4% | +33.7 pp | 777 ms (-65%) | 3,726 ms (-30%) | 11.6 s | 132.2 s | 99.4% (1,100) | 77.4% |

## T#1 held-out, 13,000 blocks, 0.6x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 55.1% | +0.0 pp | 1,445 ms (+0%) | 3,674 ms (+0%) | 10.1 s | 12.2 s | 54.6% (4,887) | 66.2% |
| LRU | Shortest prompt first | 54.0% | -1.1 pp | 1,387 ms (-4%) | 3,863 ms (+5%) | 25.6 s | 177.7 s | 44.3% (4,887) | 64.9% |
| LRU | Shortest prompt first, aged 500 tokens/s | 50.0% | -5.1 pp | 2,658 ms (+84%) | 5,443 ms (+48%) | 14.2 s | 20.4 s | 45.7% (4,887) | 58.3% |
| LRU | Returning sessions first | 65.2% | +10.0 pp | 1,301 ms (-10%) | 3,273 ms (-11%) | 29.4 s | 116.0 s | 64.1% (4,887) | 70.6% |
| LRU | Least attained service per session first | 56.3% | +1.1 pp | 1,320 ms (-9%) | 3,759 ms (+2%) | 22.5 s | 245.3 s | 46.9% (4,887) | 65.0% |
| LRU | Oracle: shortest output first (true output lengths) | 57.1% | +2.0 pp | 1,481 ms (+3%) | 3,782 ms (+3%) | 27.8 s | 217.2 s | 52.5% (4,887) | 67.7% |
| Agent (agent_t1_single_b) | First come, first served (vLLM default) | 65.2% | +10.1 pp | 660 ms (-54%) | 2,512 ms (-32%) | 5.2 s | 6.3 s | 62.1% (4,887) | 71.2% |
| Agent (agent_t1_single_b) | Shortest prompt first | 64.8% | +9.7 pp | 751 ms (-48%) | 2,759 ms (-25%) | 11.6 s | 132.2 s | 56.0% (4,887) | 69.5% |
| Agent (agent_t1_single_b) | Shortest prompt first, aged 500 tokens/s | 64.5% | +9.4 pp | 657 ms (-55%) | 2,567 ms (-30%) | 5.9 s | 10.3 s | 60.0% (4,887) | 70.4% |
| Agent (agent_t1_single_b) | Returning sessions first | 69.1% | +14.0 pp | 627 ms (-57%) | 2,485 ms (-32%) | 11.4 s | 47.3 s | 64.7% (4,887) | 71.9% |
| Agent (agent_t1_single_b) | Least attained service per session first | 65.6% | +10.5 pp | 674 ms (-53%) | 2,661 ms (-28%) | 10.9 s | 116.2 s | 58.3% (4,887) | 69.8% |
| Agent (agent_t1_single_b) | Oracle: shortest output first (true output lengths) | 66.5% | +11.4 pp | 556 ms (-62%) | 2,504 ms (-32%) | 7.0 s | 101.1 s | 61.7% (4,887) | 71.2% |

## T#3 held-out, 13,000 blocks, 1.365x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 33.9% | +0.0 pp | 5,223 ms (+0%) | 10,102 ms (+0%) | 15.9 s | 16.3 s | 35.3% (17) | 25.5% |
| LRU | Shortest prompt first | 86.5% | +52.5 pp | 5,210 ms (-0%) | 10,139 ms (+0%) | 132.9 s | 220.2 s | 17.6% (17) | 25.0% |
| LRU | Shortest prompt first, aged 500 tokens/s | 35.5% | +1.6 pp | 5,285 ms (+1%) | 10,169 ms (+1%) | 16.3 s | 22.2 s | 23.5% (17) | 25.4% |
| LRU | Returning sessions first | 44.7% | +10.8 pp | 6,119 ms (+17%) | 11,014 ms (+9%) | 22.1 s | 23.5 s | 29.4% (17) | 25.9% |
| LRU | Least attained service per session first | 87.2% | +53.3 pp | 3,454 ms (-34%) | 8,332 ms (-18%) | 87.2 s | 198.3 s | 94.1% (17) | 24.9% |
| LRU | Oracle: shortest output first (true output lengths) | 86.8% | +52.9 pp | 2,261 ms (-57%) | 7,163 ms (-29%) | 63.0 s | 194.9 s | 94.1% (17) | 25.6% |
| Agent (agent_t3_single_b) | First come, first served (vLLM default) | 35.6% | +1.7 pp | 4,701 ms (-10%) | 9,540 ms (-6%) | 14.7 s | 15.6 s | 35.3% (17) | 28.7% |
| Agent (agent_t3_single_b) | Shortest prompt first | 85.8% | +51.9 pp | 4,586 ms (-12%) | 9,472 ms (-6%) | 117.5 s | 218.8 s | 23.5% (17) | 28.3% |
| Agent (agent_t3_single_b) | Shortest prompt first, aged 500 tokens/s | 38.2% | +4.3 pp | 4,620 ms (-12%) | 9,460 ms (-6%) | 14.6 s | 20.4 s | 29.4% (17) | 28.5% |
| Agent (agent_t3_single_b) | Returning sessions first | 45.0% | +11.1 pp | 5,633 ms (+8%) | 10,499 ms (+4%) | 21.1 s | 22.6 s | 29.4% (17) | 28.8% |
| Agent (agent_t3_single_b) | Least attained service per session first | 85.5% | +51.6 pp | 3,280 ms (-37%) | 8,138 ms (-19%) | 85.1 s | 188.2 s | 94.1% (17) | 27.4% |
| Agent (agent_t3_single_b) | Oracle: shortest output first (true output lengths) | 86.9% | +53.0 pp | 2,047 ms (-61%) | 6,892 ms (-32%) | 54.3 s | 131.8 s | 88.2% (17) | 28.9% |

## T#3 tune, 13,000 blocks, 1.365x

| Eviction | Scheduling order | Goodput | Gain | Mean first-token time | Mean latency | p99 first-token time | Worst first-token time | Long prompts: goodput | Hit ratio |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| LRU | First come, first served (vLLM default) | 63.7% | +0.0 pp | 3,069 ms (+0%) | 7,814 ms (+0%) | 14.4 s | 15.1 s | 55.6% (9) | 26.0% |
| LRU | Shortest prompt first | 87.7% | +24.0 pp | 3,201 ms (+4%) | 7,979 ms (+2%) | 83.7 s | 154.7 s | 33.3% (9) | 25.7% |
| LRU | Shortest prompt first, aged 500 tokens/s | 61.6% | -2.1 pp | 3,202 ms (+4%) | 7,960 ms (+2%) | 15.1 s | 18.0 s | 33.3% (9) | 26.0% |
| LRU | Returning sessions first | 65.4% | +1.7 pp | 3,423 ms (+12%) | 8,176 ms (+5%) | 20.7 s | 21.6 s | 55.6% (9) | 26.3% |
| LRU | Least attained service per session first | 88.3% | +24.6 pp | 2,176 ms (-29%) | 6,878 ms (-12%) | 62.5 s | 104.4 s | 77.8% (9) | 26.1% |
| LRU | Oracle: shortest output first (true output lengths) | 91.4% | +27.7 pp | 1,458 ms (-53%) | 6,212 ms (-20%) | 32.8 s | 108.9 s | 88.9% (9) | 26.3% |
| Agent (agent_t3_single_b) | First come, first served (vLLM default) | 70.0% | +6.3 pp | 2,579 ms (-16%) | 7,250 ms (-7%) | 12.5 s | 13.2 s | 66.7% (9) | 30.1% |
| Agent (agent_t3_single_b) | Shortest prompt first | 89.0% | +25.3 pp | 2,666 ms (-13%) | 7,378 ms (-6%) | 72.6 s | 127.0 s | 33.3% (9) | 29.8% |
| Agent (agent_t3_single_b) | Shortest prompt first, aged 500 tokens/s | 65.8% | +2.2 pp | 2,675 ms (-13%) | 7,355 ms (-6%) | 13.3 s | 15.8 s | 33.3% (9) | 30.0% |
| Agent (agent_t3_single_b) | Returning sessions first | 70.8% | +7.1 pp | 2,924 ms (-5%) | 7,620 ms (-2%) | 18.7 s | 19.5 s | 55.6% (9) | 30.2% |
| Agent (agent_t3_single_b) | Least attained service per session first | 89.1% | +25.4 pp | 1,951 ms (-36%) | 6,611 ms (-15%) | 54.6 s | 103.1 s | 88.9% (9) | 29.7% |
| Agent (agent_t3_single_b) | Oracle: shortest output first (true output lengths) | 92.2% | +28.5 pp | 1,285 ms (-58%) | 5,980 ms (-23%) | 26.9 s | 94.4 s | 88.9% (9) | 30.2% |
