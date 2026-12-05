# Timing-model versions against the GPU, at the nominal arrival rate

LRU levels (first LRU run of each job in the simulator; mean of the job's LRU runs on the GPU).

| Window | Job | Node | Goodput GPU | v4 | v6p3 | Mean first-token ms GPU | v4 | v6p3 | Mean latency s GPU | v4 | v6p3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| t1.heldout.w240, 13,000 blocks, 0.6x | 3723909 | gh143 | 67.1% | 65.2% | 60.1% | 1207 | 1374 | 1648 | 3.4 | 3.6 | 4.0 |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3722997 | gh152 | 50.0% | 55.8% | 51.2% | 4084 | 2585 | 2997 | 7.7 | 6.0 | 6.5 |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723269 | gh068 | 53.1% | 55.8% | 51.2% | 3009 | 2584 | 2995 | 6.5 | 6.0 | 6.5 |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723474 | gh072 | 53.6% | 55.8% | 51.2% | 2963 | 2584 | 2996 | 6.4 | 6.0 | 6.5 |
| t2.train.w420, 8,000 blocks, 0.9x | 3722403 | gh152 | 78.8% | 89.2% | 82.3% | 1261 | 723 | 1038 | 4.4 | 3.7 | 4.1 |
| t2.train.w420, 8,000 blocks, 0.9x | 3723683 | gh008 | 82.1% | 88.4% | 80.8% | 1074 | 775 | 1117 | 4.3 | 3.9 | 4.4 |
| t2.train.w420, 13,000 blocks, 1x | 3721000 | gh018 | 69.7% | 76.4% | 72.5% | 1709 | 1214 | 1464 | 4.8 | 4.2 | 4.5 |
| t2.train.w420, 13,000 blocks, 1x | 3721830 | gh065 | 78.6% | 76.5% | 72.6% | 1126 | 1209 | 1458 | 4.1 | 4.2 | 4.5 |
| t2.train.w420, 13,000 blocks, 1.075x | 3721934 | gh065 | 61.4% | 62.0% | 59.3% | 2839 | 2634 | 2970 | 6.0 | 5.7 | 6.1 |
| t2.train.w420, 13,000 blocks, 1.075x | 3722045 | gh015 | 62.7% | 62.1% | 59.3% | 2723 | 2632 | 2967 | 5.8 | 5.7 | 6.1 |
| t3.train.w420, 13,000 blocks, 1x | 3721104 | gh010 | 94.5% | 98.4% | 98.1% | 326 | 199 | 206 | 4.9 | 4.4 | 4.4 |
| t3.train.w420, 13,000 blocks, 1.25x | 3721582 | gh015 | 77.5% | 81.5% | 80.2% | 1675 | 1274 | 1388 | 6.4 | 5.9 | 6.0 |
| t3.train.w420, 13,000 blocks, 1.365x | 3723599 | gh072 | 44.8% | 62.0% | 55.0% | 4814 | 3208 | 3710 | 9.9 | 8.0 | 8.6 |

Gain over LRU.

| Window | Job | Node | Policy | Goodput gain GPU | v4 | v6p3 | Mean latency change GPU | v4 | v6p3 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| t1.heldout.w240, 13,000 blocks, 0.6x | 3723909 | gh143 | agent_t1_single_b | +15.1 | +13.8 | +13.3 | -23.4% | -23.2% | -25.6% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3722997 | gh152 | agent_t2_single_b | +14.8 | +18.5 | +18.5 | -33.1% | -26.8% | -28.5% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723269 | gh068 | agent_t2_multi_a | +19.5 | +20.3 | +20.6 | -30.2% | -28.5% | -29.0% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723269 | gh068 | agent_t2_single_b | +19.6 | +18.5 | +18.5 | -31.6% | -26.9% | -28.5% |
| t2.heldout.w420, 8,000 blocks, 1.0x | 3723474 | gh072 | lfu | +10.5 | +13.3 | +13.2 | -21.0% | -21.6% | -20.3% |
| t2.train.w420, 8,000 blocks, 0.9x | 3722403 | gh152 | lfu | +12.0 | +6.4 | +11.7 | -18.1% | -11.7% | -17.7% |
| t2.train.w420, 8,000 blocks, 0.9x | 3723683 | gh008 | agent_t2_multi_a | +13.1 | +8.2 | +15.4 | -21.6% | -18.1% | -24.7% |
| t2.train.w420, 13,000 blocks, 1.075x | 3722045 | gh015 | agent_t2_single_a | +3.2 | +1.9 | +2.3 | -13.2% | -10.7% | -8.9% |
| t2.train.w420, 13,000 blocks, 1.075x | 3722045 | gh015 | lfu | +1.6 | +0.5 | +1.5 | -9.5% | -5.7% | -8.8% |
| t3.train.w420, 13,000 blocks, 1.365x | 3723599 | gh072 | agent_t3_single_a | +6.5 | +5.1 | +7.6 | -7.4% | -6.2% | -8.3% |

| Mean absolute error | v4 | v6p3 |
|---|---:|---:|
| LRU goodput level (13 jobs) | 5.0 pp | 3.7 pp |
| Goodput gain over LRU (10 comparisons) | 2.4 pp | 1.5 pp |
