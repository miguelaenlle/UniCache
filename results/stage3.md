# Stage 3: predicted against measured

Tuned simulator (timing v4) against one GH200, 13,000 KV blocks unless a row says otherwise (the simulator uses one fewer). Goodput = share of requests with
first token within 2 s and mean gap between tokens within 50 ms. Hit ratio = share of prompt tokens served from cache.
Every number in a group uses the requests that completed in all of that group's runs, on both sides.

## 1. Does the gain over LRU transfer

Each row compares a policy with the mean of the LRU runs of the same job (same node, back to back;
LRU runs first and last). The noise row is the last LRU run minus the first: differences that small are noise.

Mean latency = mean time from sending a request to its last token; negative is better.
"(first hook)": the run used gpu/kv_hook.py, which passed vLLM's reused block ids to the policy. That changes
the behaviour of policies that keep per-id state across evictions (agent_t2_multi_a: yes; LFU and the single
agents: no, checked in the simulator). Runs without the mark used gpu/kv_hook2.py.

| Window | Rate | Node | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t1.heldout.w240 | 0.6 | gh143 | agent_t1_single_b | +13.8 pp | +15.1 pp | +7.0 pp | +6.7 pp | -23.2% | -23.4% |
| unicache-t1.heldout.w240 | 0.6 | gh152 | task_aware | +6.8 pp | +9.6 pp | +4.5 pp | +4.5 pp | -13.9% | -19.6% |
| unicache-t1.train.w240 | 0.5 | gh152 | agent_t1_single_b | +23.9 pp | +24.0 pp | +9.6 pp | +9.3 pp | -36.7% | -34.8% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh152 | agent_t2_single_b (first hook) | +18.5 pp | +14.8 pp | +12.6 pp | +13.0 pp | -26.8% | -33.1% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh152 | LRU last minus LRU first (noise) | +0.0 pp | +0.9 pp | +0.0 pp | +0.7 pp | +0.0% | -9.4% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | agent_t2_multi_a | +20.3 pp | +19.5 pp | +11.9 pp | +11.7 pp | -28.5% | -30.2% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | agent_t2_single_b | +18.5 pp | +19.6 pp | +12.5 pp | +12.6 pp | -26.9% | -31.6% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh072 | lfu | +13.3 pp | +10.5 pp | -0.7 pp | -1.9 pp | -21.6% | -21.0% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | agent_t2_multi_a (first hook) | +7.6 pp | +13.9 pp | +8.8 pp | -4.2 pp | -17.7% | -19.7% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | lfu (first hook) | +6.4 pp | +12.0 pp | -4.9 pp | -6.1 pp | -11.7% | -18.1% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | LRU last minus LRU first (noise) | +0.0 pp | -2.3 pp | +0.0 pp | +0.1 pp | +0.0% | +0.5% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh008 | agent_t2_multi_a | +8.2 pp | +13.1 pp | +10.8 pp | +12.0 pp | -18.1% | -21.6% |
| unicache-t2.train.w420 | 1.075 | gh015 | agent_t2_single_a (first hook) | +1.9 pp | +3.2 pp | +4.0 pp | +3.8 pp | -10.7% | -13.2% |
| unicache-t2.train.w420 | 1.075 | gh015 | lfu (first hook) | +0.5 pp | +1.6 pp | -0.8 pp | -1.3 pp | -5.7% | -9.5% |
| unicache-t2.train.w420 | 1.075 | gh015 | LRU last minus LRU first (noise) | +0.0 pp | -1.8 pp | +0.0 pp | +0.0 pp | +0.0% | +4.7% |
| unicache-t3.train.w420 | 1.365 | gh072 | agent_t3_single_a | +5.1 pp | +6.5 pp | +4.8 pp | +4.9 pp | -6.2% | -7.4% |

## 1b. The same gains with the simulator's load matched to the job

Near the load knee a 1 to 3% difference in node speed moves goodput by several points, so the simulator
at the nominal rate can sit at a different point of the curve than the node did. Here the simulator's
arrival rate is moved (1% steps, -10% to +15%) until its LRU goodput is closest to the job's own LRU runs.
Only LRU is used to pick the rate; the other policies' gains are then predictions.

| Window | Rate | Node | Matched sim rate | LRU goodput sim | LRU goodput GPU | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| unicache-t1.heldout.w240 | 0.6 | gh143 | 0.594 (-1%) | 67.5% | 67.1% | agent_t1_single_b | +13.8 pp | +15.1 pp | +6.4 pp | +6.7 pp | -23.3% | -23.4% |
| unicache-t1.heldout.w240 | 0.6 | gh152 | 0.576 (-4%) | 69.4% | 69.5% | task_aware | +9.6 pp | +9.6 pp | +4.1 pp | +4.5 pp | -15.5% | -19.6% |
| unicache-t1.train.w240 | 0.5 | gh152 | 0.505 (+1%) | 70.8% | 71.7% | agent_t1_single_b | +22.3 pp | +24.0 pp | +9.6 pp | +9.3 pp | -36.1% | -34.8% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh152 | 1.05 (+5%) | 49.5% | 50.0% | agent_t2_single_b (first hook) | +10.4 pp | +14.8 pp | +13.6 pp | +13.0 pp | -30.6% | -33.1% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | 1.01 (+1%) | 54.5% | 53.1% | agent_t2_multi_a | +16.0 pp | +19.5 pp | +11.7 pp | +11.7 pp | -26.8% | -30.2% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh068 | 1.01 (+1%) | 54.5% | 53.1% | agent_t2_single_b | +16.8 pp | +19.6 pp | +12.1 pp | +12.6 pp | -27.4% | -31.6% |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | gh072 | 1.01 (+1%) | 54.5% | 53.6% | lfu | +10.1 pp | +10.5 pp | -1.5 pp | -1.9 pp | -17.8% | -21.0% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | 0.927 (+3%) | 77.8% | 78.8% | agent_t2_multi_a (first hook) | +17.9 pp | +13.9 pp | +9.9 pp | -4.2 pp | -27.5% | -19.7% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh152 | 0.927 (+3%) | 77.8% | 78.8% | lfu (first hook) | +15.2 pp | +12.0 pp | -5.4 pp | -6.1 pp | -21.1% | -18.1% |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | gh008 | 0.909 (+1%) | 82.6% | 82.1% | agent_t2_multi_a | +14.0 pp | +13.1 pp | +11.8 pp | +12.0 pp | -23.0% | -21.6% |
| unicache-t2.train.w420 | 1.075 | gh015 | 1.075 (+0%) | 62.1% | 62.7% | agent_t2_single_a (first hook) | +1.9 pp | +3.2 pp | +4.0 pp | +3.8 pp | -10.7% | -13.2% |
| unicache-t2.train.w420 | 1.075 | gh015 | 1.075 (+0%) | 62.1% | 62.7% | lfu (first hook) | +0.5 pp | +1.6 pp | -0.8 pp | -1.3 pp | -5.7% | -9.5% |
| unicache-t3.train.w420 | 1.365 | gh072 | 1.4196 (+4%) | 42.4% | 44.8% | agent_t3_single_a | +5.9 pp | +6.5 pp | +4.8 pp | +4.9 pp | -6.8% | -7.4% |

## 2. Paired runs, levels

| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t1.heldout.w240 | 0.6 | 3723909-1 | gh143 | lru | 4,950 | 65.2% | 67.1% | 58.3% | 58.8% | 0.61 s |
| unicache-t1.heldout.w240 | 0.6 | 3723909-2 | gh143 | agent_t1_single_b | 4,950 | 79.0% | 82.2% | 65.3% | 65.4% | 1.45 s |
| unicache-t1.heldout.w240 | 0.6 | 3724016-1 | gh152 | lru | 5,053 | 64.6% | 69.5% | 58.2% | 58.7% | 0.61 s |
| unicache-t1.heldout.w240 | 0.6 | 3724016-2 | gh152 | task_aware | 5,053 | 71.5% | 79.2% | 62.7% | 63.2% | 1.44 s |
| unicache-t1.heldout.w240 | 0.6 | 3724174-1 | gh086 | task_aware | 4,827 | 72.7% | 77.4% | 63.3% | 64.0% | 1.20 s |
| unicache-t1.heldout.w240 | 0.6 | 3724174-2 | gh086 | agent_t1_single_b | 4,827 | 79.8% | 81.1% | 65.9% | 65.7% | 1.58 s |
| unicache-t1.train.w240 | 0.5 | 3724142-1 | gh152 | lru | 4,619 | 70.7% | 71.7% | 55.2% | 55.6% | 0.41 s |
| unicache-t1.train.w240 | 0.5 | 3724142-2 | gh152 | agent_t1_single_b | 4,619 | 94.6% | 95.6% | 64.8% | 64.9% | 1.21 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3722997-1 | gh152 | lru | 3,591 | 55.8% | 49.6% | 56.1% | 55.1% | 0.67 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3722997-2 | gh152 | agent_t2_single_b (first hook) | 3,591 | 74.3% | 64.8% | 68.7% | 68.4% | 1.45 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3722997-3 | gh152 | lru | 3,591 | 55.8% | 50.5% | 56.1% | 55.8% | 0.71 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723269-1 | gh068 | lru | 3,589 | 55.8% | 53.1% | 56.5% | 56.5% | 0.62 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723269-2 | gh068 | agent_t2_multi_a | 3,589 | 76.1% | 72.6% | 68.4% | 68.2% | 2.53 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723269-3 | gh068 | agent_t2_single_b | 3,589 | 74.3% | 72.7% | 69.0% | 69.0% | 1.43 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723474-1 | gh072 | lru | 3,592 | 55.8% | 53.6% | 56.6% | 56.7% | 0.61 s |
| unicache-t2.heldout.w420, 8,000 blocks | 1.0 | 3723474-2 | gh072 | lfu | 3,592 | 69.1% | 64.1% | 55.9% | 54.8% | 0.89 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-1 | gh152 | lru | 3,849 | 89.2% | 80.0% | 65.3% | 64.2% | 0.61 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-2 | gh152 | agent_t2_multi_a (first hook) | 3,849 | 96.9% | 92.8% | 74.1% | 60.0% | 2.81 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-3 | gh152 | lfu (first hook) | 3,849 | 95.6% | 90.8% | 60.4% | 58.1% | 0.96 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722403-4 | gh152 | lru | 3,849 | 89.2% | 77.7% | 65.3% | 64.2% | 0.64 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3722942-1 | gh152 | agent_t2_multi_a (first hook) | 3,923 | 96.9% | 88.4% | 75.4% | 61.4% | 4.79 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3723135-1 | gh068 | agent_t2_multi_a | 3,967 | 96.9% | 95.0% | 76.3% | 76.4% | 3.93 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3723683-1 | gh008 | lru | 3,552 | 88.4% | 82.1% | 58.3% | 57.2% | 0.59 s |
| unicache-t2.train.w420, 8,000 blocks | 0.9 | 3723683-2 | gh008 | agent_t2_multi_a | 3,552 | 96.6% | 95.2% | 69.2% | 69.2% | 2.55 s |
| unicache-t2.train.w420 | 1.075 | 3722045-1 | gh015 | lru | 3,875 | 62.1% | 63.5% | 73.4% | 73.5% | 0.69 s |
| unicache-t2.train.w420 | 1.075 | 3722045-2 | gh015 | agent_t2_single_a (first hook) | 3,875 | 64.0% | 65.9% | 77.4% | 77.3% | 1.92 s |
| unicache-t2.train.w420 | 1.075 | 3722045-3 | gh015 | lfu (first hook) | 3,875 | 62.6% | 64.3% | 72.6% | 72.2% | 0.88 s |
| unicache-t2.train.w420 | 1.075 | 3722045-4 | gh015 | lru | 3,875 | 62.1% | 61.8% | 73.4% | 73.5% | 0.65 s |
| unicache-t3.train.w420 | 1.365 | 3723599-1 | gh072 | lru | 1,944 | 62.0% | 44.8% | 21.2% | 21.2% | 0.47 s |
| unicache-t3.train.w420 | 1.365 | 3723599-2 | gh072 | agent_t3_single_a | 1,944 | 67.2% | 51.3% | 26.1% | 26.1% | 0.66 s |

## 3. Single-replay jobs, levels

Each job landed on whatever node was free, so differences between these rows include node speed
(same window, same LRU policy: 69.7% on gh018, 78.5% on gh065). Do not read gains from this table.

| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t2.train.w420 | 1 | 3721000 | gh018 | native | 3,866 | 76.4% | 69.7% | 73.4% | 73.3% | — |
| unicache-t2.train.w420 | 1 | 3721830 | gh065 | lru | 3,866 | 76.4% | 78.5% | 73.4% | 73.5% | 0.64 s |
| unicache-t2.train.w420 | 1.075 | 3721934 | gh065 | lru | 3,877 | 62.0% | 61.4% | 73.3% | 73.4% | 0.64 s |
| unicache-t3.heldout.w420 | 1.365 | 3721740 | gh015 | agent_t3_single_a (first hook) | 2,016 | 35.9% | 22.9% | 28.5% | 27.5% | 0.63 s |
| unicache-t3.train.w420 | 1 | 3721104 | gh010 | native | 1,975 | 98.4% | 94.5% | 23.0% | 23.0% | — |
| unicache-t3.train.w420 | 1.25 | 3721582 | gh015 | native | 1,994 | 81.5% | 77.5% | 23.5% | 23.4% | — |
