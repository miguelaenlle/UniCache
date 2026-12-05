# Stage 3: predicted against measured

Tuned simulator (timing v4) against one GH200, 13,000 KV blocks unless a row says otherwise (the simulator uses one fewer). Goodput = share of requests with
first token within 2 s and mean gap between tokens within 50 ms. Hit ratio = share of prompt tokens served from cache.
Every number in a group uses the requests that completed in all of that group's runs, on both sides.

## 1. Does the gain over LRU transfer

Each row compares a policy with the mean of the LRU runs of the same job (same node, back to back;
LRU runs first and last). The noise row is the last LRU run minus the first: differences that small are noise.

Mean latency = mean time from sending a request to its last token; negative is better.

| Window | Rate | Node | Policy | Goodput gain sim | Goodput gain GPU | Hit ratio gain sim | Hit ratio gain GPU | Mean latency change sim | Mean latency change GPU |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t2.train.w420 | 1.075 | gh015 | agent_t2_single_a | +5.4 pp | +3.2 pp | +4.4 pp | +3.8 pp | -12.5% | -13.2% |
| unicache-t2.train.w420 | 1.075 | gh015 | lfu | +4.9 pp | +1.6 pp | -2.5 pp | -1.3 pp | -9.4% | -9.5% |
| unicache-t2.train.w420 | 1.075 | gh015 | LRU last minus LRU first (noise) | +0.0 pp | -1.8 pp | +0.0 pp | +0.0 pp | +0.0% | +4.7% |

## 2. Paired runs, levels

| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t2.train.w420 | 1.075 | 3722045-1 | gh015 | lru | 3,875 | 51.6% | 63.5% | 72.7% | 73.5% | 0.69 s |
| unicache-t2.train.w420 | 1.075 | 3722045-2 | gh015 | agent_t2_single_a | 3,875 | 57.0% | 65.9% | 77.2% | 77.3% | 1.92 s |
| unicache-t2.train.w420 | 1.075 | 3722045-3 | gh015 | lfu | 3,875 | 56.5% | 64.3% | 70.2% | 72.2% | 0.88 s |
| unicache-t2.train.w420 | 1.075 | 3722045-4 | gh015 | lru | 3,875 | 51.6% | 61.8% | 72.7% | 73.5% | 0.65 s |

## 3. Single-replay jobs, levels

Each job landed on whatever node was free, so differences between these rows include node speed
(same window, same LRU policy: 69.7% on gh018, 78.5% on gh065). Do not read gains from this table.

| Window | Rate | Job | Node | Policy | Requests | Goodput sim | Goodput GPU | Hit ratio sim | Hit ratio GPU | Policy CPU on GPU |
|---|---:|---|---|---|---:|---:|---:|---:|---:|---:|
| unicache-t2.train.w420 | 1 | 3721000 | gh018 | native | 3,866 | 69.0% | 69.7% | 72.4% | 73.3% | — |
| unicache-t2.train.w420 | 1 | 3721830 | gh065 | lru | 3,866 | 69.0% | 78.5% | 72.4% | 73.5% | 0.64 s |
| unicache-t2.train.w420 | 1.075 | 3721934 | gh065 | lru | 3,877 | 51.5% | 61.4% | 72.6% | 73.4% | 0.64 s |
| unicache-t3.heldout.w420 | 1.365 | 3721740 | gh015 | agent_t3_single_a | 2,016 | 35.9% | 22.9% | 28.5% | 27.5% | 0.63 s |
| unicache-t3.train.w420 | 1 | 3721104 | gh010 | native | 1,975 | 94.8% | 94.5% | 22.5% | 23.0% | — |
| unicache-t3.train.w420 | 1.25 | 3721582 | gh015 | native | 1,994 | 75.8% | 77.5% | 23.1% | 23.4% | — |
