# Who pays for the goodput gain? GPU runs, policy against the LRU run of the same job

Requests completed in every run of the job. Goodput = first token within 2 s and mean token gap within 50 ms.

## Gain over LRU under different objectives

| Job and policy | Goodput (2 s) pp | Goodput with a 1 s target, pp | with a 4 s target, pp | Token-weighted goodput, pp | Mean first-token time | Mean latency |
|---|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | +19.5 | +13.4 | +23.7 | +17.6 | -58% | -30% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | +19.6 | +14.2 | +25.9 | +17.6 | -60% | -32% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | +10.5 | +2.6 | +19.4 | +7.6 | -45% | -21% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | +13.1 | +18.0 | +7.9 | +13.0 | -63% | -22% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | +15.1 | +15.2 | +12.9 | +17.8 | -51% | -23% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | +9.6 | +13.0 | +8.6 | +10.9 | -44% | -20% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | +24.0 | +21.5 | +13.6 | +30.6 | -76% | -35% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | +6.5 | +6.8 | +4.6 | +5.7 | -14% | -7% |

## First-token time distribution (LRU → policy, ms) and requests that change side

| Job and policy | p50 | p90 | p99 | p99 latency | Gained the target | Lost the target | First token over 1 s sooner | over 1 s later |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | 1,260 → 200 | 8,585 → 4,091 | 10,570 → 5,943 | 27,075 → 21,338 | 19.8% | 0.3% | 41.7% | 0.0% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | 1,260 → 189 | 8,585 → 3,807 | 10,570 → 5,611 | 27,075 → 20,759 | 19.9% | 0.3% | 42.2% | 0.0% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | 1,447 → 887 | 8,412 → 4,748 | 10,713 → 6,396 | 26,764 → 23,153 | 12.1% | 1.6% | 40.8% | 2.6% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 158 → 137 | 3,056 → 1,190 | 8,411 → 4,142 | 21,974 → 19,208 | 13.4% | 0.3% | 21.4% | 0.1% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | 209 → 157 | 4,351 → 1,842 | 7,783 → 4,335 | 23,288 → 20,622 | 18.9% | 3.9% | 22.5% | 0.6% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | 194 → 155 | 3,948 → 2,015 | 7,270 → 4,663 | 23,381 → 20,788 | 14.0% | 4.4% | 19.5% | 0.6% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 152 → 140 | 4,177 → 887 | 6,862 → 1,905 | 22,788 → 18,058 | 24.5% | 0.5% | 29.6% | 0.0% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | 2,402 → 1,894 | 14,670 → 13,505 | 18,330 → 16,954 | 29,656 → 28,003 | 6.5% | 0.0% | 29.3% | 0.0% |

## By task

| Job and policy | Task | Requests | Goodput LRU → policy | Change, pp | Mean first-token time | Mean latency |
|---|---|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | AgentBank_alfred | 1,671 | 62.4% → 76.5% | +14.1 | -53% | -46% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | AgentBank_apps | 434 | 44.2% → 73.0% | +28.8 | -64% | -23% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | Codeparrot | 402 | 42.5% → 71.9% | +29.4 | -64% | -32% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | ShareGPT | 662 | 45.8% → 65.6% | +19.8 | -56% | -23% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | mashqa | 420 | 47.1% → 68.8% | +21.7 | -61% | -39% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | AgentBank_alfred | 1,671 | 62.4% → 76.5% | +14.1 | -55% | -47% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | AgentBank_apps | 434 | 44.2% → 73.7% | +29.5 | -65% | -24% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | Codeparrot | 402 | 42.5% → 71.1% | +28.6 | -66% | -34% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | ShareGPT | 662 | 45.8% → 66.2% | +20.4 | -58% | -24% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | mashqa | 420 | 47.1% → 68.3% | +21.2 | -62% | -41% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | AgentBank_alfred | 1,674 | 62.7% → 68.6% | +5.9 | -39% | -33% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | AgentBank_apps | 434 | 45.4% → 61.8% | +16.4 | -49% | -14% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | Codeparrot | 402 | 44.0% → 60.7% | +16.7 | -50% | -22% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | ShareGPT | 663 | 45.4% → 58.5% | +13.1 | -45% | -16% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | mashqa | 419 | 48.2% → 60.9% | +12.6 | -47% | -29% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | AgentBank_alfred | 1,655 | 85.4% → 96.2% | +10.8 | -59% | -41% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | AgentBank_apps | 421 | 76.7% → 95.2% | +18.5 | -68% | -16% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | Codeparrot | 402 | 80.3% → 93.8% | +13.4 | -66% | -21% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | ShareGPT | 632 | 79.0% → 93.7% | +14.7 | -65% | -17% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | mashqa | 442 | 81.0% → 95.0% | +14.0 | -64% | -28% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | AgentBank_alfred | 3,740 | 62.7% → 78.9% | +16.2 | -51% | -37% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | AgentBank_apps | 251 | 84.9% → 93.2% | +8.4 | -51% | -11% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | Codeparrot | 217 | 86.2% → 93.1% | +6.9 | -48% | -13% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | ShareGPT | 486 | 75.5% → 92.4% | +16.9 | -54% | -14% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | mashqa | 256 | 82.4% → 91.4% | +9.0 | -49% | -19% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | AgentBank_alfred | 3,837 | 65.7% → 75.6% | +9.8 | -44% | -31% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | AgentBank_apps | 251 | 86.1% → 91.2% | +5.2 | -46% | -10% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | Codeparrot | 217 | 87.1% → 91.2% | +4.1 | -44% | -12% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | ShareGPT | 492 | 74.4% → 89.4% | +15.0 | -48% | -11% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | mashqa | 256 | 86.3% → 91.4% | +5.1 | -42% | -16% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | AgentBank_alfred | 3,494 | 69.2% → 94.7% | +25.4 | -77% | -57% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | AgentBank_apps | 247 | 84.2% → 100.0% | +15.8 | -70% | -13% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | Codeparrot | 222 | 83.3% → 100.0% | +16.7 | -72% | -17% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | ShareGPT | 391 | 74.2% → 96.9% | +22.8 | -74% | -18% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | mashqa | 265 | 78.9% → 98.9% | +20.0 | -75% | -27% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | AgentBank_apps | 422 | 43.1% → 50.5% | +7.3 | -14% | -7% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | Codeparrot | 401 | 39.4% → 48.4% | +9.0 | -14% | -9% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | ShareGPT | 679 | 51.4% → 56.7% | +5.3 | -13% | -6% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | mashqa | 442 | 41.0% → 46.4% | +5.4 | -14% | -10% |

## By prompt length (tokens)

| Job and policy | Prompt tokens | Requests | Goodput LRU → policy | Change, pp | Mean first-token time | Mean latency |
|---|---|---:|---:|---:|---:|---:|
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | under 500 | 1,195 | 55.9% → 74.6% | +18.7 | -58% | -25% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | 500 to 2,000 | 1,721 | 42.5% → 66.0% | +23.5 | -57% | -32% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_multi_a | 2,000 to 8,000 | 673 | 75.2% → 86.0% | +10.8 | -60% | -48% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | under 500 | 1,195 | 55.9% → 75.3% | +19.4 | -60% | -27% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | 500 to 2,000 | 1,721 | 42.5% → 65.7% | +23.2 | -59% | -34% |
| T#2 held-out, 8,000 blocks, 1.0x: agent_t2_single_b | 2,000 to 8,000 | 673 | 75.2% → 85.9% | +10.7 | -61% | -49% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | under 500 | 1,195 | 56.5% → 67.9% | +11.4 | -47% | -18% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | 500 to 2,000 | 1,722 | 43.0% → 57.1% | +14.2 | -46% | -23% |
| T#2 held-out, 8,000 blocks, 1.0x: lfu | 2,000 to 8,000 | 675 | 75.9% → 75.3% | -0.6 | -31% | -21% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | under 500 | 1,133 | 82.5% → 95.6% | +13.1 | -64% | -18% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 500 to 2,000 | 1,740 | 81.7% → 94.8% | +13.2 | -63% | -22% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 2,000 to 8,000 | 678 | 82.7% → 95.7% | +13.0 | -63% | -43% |
| T#2 tune, 8,000 blocks, 0.9x: agent_t2_multi_a | 8,000 and over | 1 | 0.0% → 0.0% | +0.0 | -1% | -2% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | under 500 | 1,736 | 76.5% → 88.3% | +11.8 | -53% | -20% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | 500 to 2,000 | 2,816 | 65.0% → 80.9% | +16.0 | -50% | -25% |
| T#1 held-out, 13,000 blocks, 0.6x: agent_t1_single_b | 2,000 to 8,000 | 398 | 41.7% → 64.8% | +23.1 | -48% | -34% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | under 500 | 1,742 | 78.6% → 86.5% | +7.9 | -46% | -17% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | 500 to 2,000 | 2,879 | 67.8% → 77.8% | +10.1 | -44% | -21% |
| T#1 held-out, 13,000 blocks, 0.6x: task_aware | 2,000 to 8,000 | 432 | 44.9% → 58.6% | +13.7 | -41% | -28% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | under 500 | 1,764 | 83.2% → 98.0% | +14.9 | -71% | -23% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 500 to 2,000 | 2,571 | 67.2% → 94.7% | +27.5 | -77% | -40% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 2,000 to 8,000 | 283 | 41.0% → 89.4% | +48.4 | -81% | -61% |
| T#1 tune, 13,000 blocks, 0.5x: agent_t1_single_b | 8,000 and over | 1 | 0.0% → 0.0% | +0.0 | -1% | -4% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | under 500 | 914 | 43.4% → 51.3% | +7.9 | -13% | -7% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | 500 to 2,000 | 1,022 | 45.9% → 51.3% | +5.4 | -14% | -8% |
| T#3 tune, 13,000 blocks, 1.365x: agent_t3_single_a | 2,000 to 8,000 | 8 | 50.0% → 50.0% | +0.0 | -11% | -5% |
