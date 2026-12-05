# Do simulator-predicted gains over LRU show up on the GH200?

One row per policy and GPU job (policy and LRU on the same node, back to back). Gains are over LRU.
Simulator columns: at the nominal arrival rate, and (goodput only) with the rate matched to the job's own LRU run.

| Window | Rate | Node | Policy | Goodput: sim | sim matched | GPU | Hit ratio: sim | GPU | Mean latency: sim | GPU |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| t1.heldout | 0.6 | gh143 | agent_t1_single_b | +13.8 | +13.8 | +15.1 | +7.0 | +6.7 | -23.2% | -23.4% |
| t1.heldout | 0.6 | gh152 | task_aware | +6.8 | +9.6 | +9.6 | +4.5 | +4.5 | -13.9% | -19.6% |
| t1.train | 0.5 | gh152 | agent_t1_single_b | +23.9 | +22.3 | +24.0 | +9.6 | +9.3 | -36.7% | -34.8% |
| t2.heldout, 8,000 blocks | 1.0 | gh152 | agent_t2_single_b (first hook) | +18.5 | +10.4 | +14.8 | +12.6 | +13.0 | -26.8% | -33.1% |
| t2.heldout, 8,000 blocks | 1.0 | gh068 | agent_t2_multi_a | +20.3 | +16.0 | +19.5 | +11.9 | +11.7 | -28.5% | -30.2% |
| t2.heldout, 8,000 blocks | 1.0 | gh068 | agent_t2_single_b | +18.5 | +16.8 | +19.6 | +12.5 | +12.6 | -26.9% | -31.6% |
| t2.heldout, 8,000 blocks | 1.0 | gh072 | lfu | +13.3 | +10.1 | +10.5 | -0.7 | -1.9 | -21.6% | -21.0% |
| t2.train, 8,000 blocks | 0.9 | gh152 | agent_t2_multi_a (first hook) | +7.6 | +17.9 | +13.9 | +8.8 | -4.2 | -17.7% | -19.7% |
| t2.train, 8,000 blocks | 0.9 | gh152 | lfu (first hook) | +6.4 | +15.2 | +12.0 | -4.9 | -6.1 | -11.7% | -18.1% |
| t2.train, 8,000 blocks | 0.9 | gh008 | agent_t2_multi_a | +8.2 | +14.0 | +13.1 | +10.8 | +12.0 | -18.1% | -21.6% |
| t2.train | 1.075 | gh015 | agent_t2_single_a (first hook) | +1.9 | +1.9 | +3.2 | +4.0 | +3.8 | -10.7% | -13.2% |
| t2.train | 1.075 | gh015 | lfu (first hook) | +0.5 | +0.5 | +1.6 | -0.8 | -1.3 | -5.7% | -9.5% |
| t3.train | 1.365 | gh072 | agent_t3_single_a | +5.1 | +5.9 | +6.5 | +4.8 | +4.9 | -6.2% | -7.4% |

Over the 12 comparisons that measure the simulator (the first-hook run of agent_t2_multi_a is left out):

| Metric | Mean absolute error of the predicted gain | Same sign as the GPU | Noise on the GPU (LRU against LRU, same job) |
|---|---:|---:|---:|
| Goodput, sim at nominal rate | 2.2 pp | 12 of 12 | 0.9, 2.3, 1.8 pp |
| Goodput, sim at matched rate | 1.8 pp | 12 of 12 | |
| Hit ratio | 0.5 pp | 12 of 12 | 0.7, 0.1, 0.0 pp |
| Mean latency | 3.2 points | 12 of 12 | 9.4, 0.5, 4.7 points |
