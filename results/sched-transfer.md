# Scheduling on the GPU against the simulator (one GH200, Qwen3-32B-FP8, vLLM 0.33)

Each job ran its policies one after another on one node. Gains are against the first LRU, first come first
served run of the same job, over the requests that completed in every run of the job and in every simulator
twin. Simulator: same trace, policy and cache size, nominal load. Hook columns: how many scheduling passes
the queue-order policy was asked in, in how many it changed the queue, requests held back, invalid answers.

## Job 3727761: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh037

3,641 requests compared. LRU with first come, first served: goodput 53.6% on the GPU and 56.4% in the simulator; mean latency 6,442 and 5,950 ms; p99 first-token time 10.8 and 9.8 s; hit ratio 57.7 and 57.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 10.8 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | lru eviction, fcfs order (through the hook) | +2.1 pp | +0.0 pp | -5% | +0% | 9.7 s | 9.8 s | +0.0 pp | +0.0 pp | 11,973 / 0 / 0 / 0 |

## Job 3727828: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh126

3,910 requests compared. LRU with first come, first served: goodput 58.4% on the GPU and 59.4% in the simulator; mean latency 5,910 and 5,609 ms; p99 first-token time 10.6 and 9.8 s; hit ratio 64.5 and 64.3%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 10.6 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | lru eviction, sjf order (through the hook) | +31.6 pp | +31.3 pp | -16% | -8% | 35.1 s | 40.5 s | +0.5 pp | +0.1 pp | 11,725 / 1,621 / 0 / 0 |
| 3 | agent_t2_both_latency_guard_r3 (eviction and queue order) | +30.1 pp | +30.2 pp | -34% | -32% | 10.3 s | 10.3 s | +8.9 pp | +9.1 pp | 9,970 / 1,097 / 0 / 0 |

## Job 3728375: unicache-t1.heldout.w240.jsonl, 0.6x, 13000 blocks, node gh151

6,946 requests compared. LRU with first come, first served: goodput 53.1% on the GPU and 50.6% in the simulator; mean latency 3,890 and 4,290 ms; p99 first-token time 8.4 and 10.3 s; hit ratio 51.6 and 49.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 8.4 s | 10.3 s | +0.0 pp | +0.0 pp | — |
| 2 | lru eviction, sjf order (through the hook) | +7.1 pp | +5.6 pp | -5% | -4% | 20.1 s | 35.0 s | +0.0 pp | +1.0 pp | 9,276 / 2,696 / 0 / 0 |
| 3 | agent_t1_both_latency_guard_r1 (eviction and queue order) | +11.4 pp | +12.0 pp | -27% | -30% | 4.1 s | 4.9 s | +7.5 pp | +9.3 pp | 8,755 / 1,288 / 0 / 0 |

## Job 3728517: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh113

3,913 requests compared. LRU with first come, first served: goodput 56.3% on the GPU and 59.4% in the simulator; mean latency 6,283 and 5,602 ms; p99 first-token time 11.5 and 9.8 s; hit ratio 64.8 and 64.7%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 11.5 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | continuum_style (eviction and queue order) | +16.1 pp | +15.1 pp | +13% | +21% | 25.3 s | 22.7 s | +2.3 pp | +2.6 pp | 12,943 / 1,321 / 0 / 0 |
| 3 | lfu eviction, first come first served (no hook) | +3.2 pp | +12.2 pp | -17% | -21% | 7.0 s | 6.0 s | -7.5 pp | -5.8 pp | — |
| 4 | agent_t2_kv_goodput_r2 eviction, first come first served (no hook) | +19.3 pp | +18.1 pp | -34% | -28% | 5.1 s | 5.3 s | +4.9 pp | +5.0 pp | — |

## Job 3728861: unicache-t1.heldout.w240.jsonl, 0.6x, 13000 blocks, node gh141

7,148 requests compared. LRU with first come, first served: goodput 54.6% on the GPU and 49.3% in the simulator; mean latency 3,809 and 4,547 ms; p99 first-token time 8.1 and 10.4 s; hit ratio 51.9 and 48.3%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 8.1 s | 10.4 s | +0.0 pp | +0.0 pp | — |
| 2 | continuum_style (eviction and queue order) | +4.9 pp | +7.4 pp | -3% | -1% | 22.4 s | 30.4 s | +3.1 pp | +5.6 pp | 9,424 / 2,604 / 0 / 0 |

## Job 3728965: bc.heldout.t150.jsonl, 0.12x, 13000 blocks, node gh152

947 requests compared. LRU with first come, first served: goodput 38.2% on the GPU and 74.8% in the simulator; mean latency 47,656 and 26,740 ms; p99 first-token time 47.5 and 21.4 s; hit ratio 24.3 and 19.0%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 47.5 s | 21.4 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_bc_both_latency_guard_r3 (eviction and queue order) | +20.3 pp | +10.3 pp | -19% | -11% | 58.2 s | 31.9 s | +8.0 pp | +8.4 pp | 15,265 / 14,791 / 128,634 / 0 |

## Job 3729230: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh058

4,000 requests compared. LRU with first come, first served: goodput 55.9% on the GPU and 60.3% in the simulator; mean latency 6,640 and 5,496 ms; p99 first-token time 12.4 and 9.8 s; hit ratio 66.7 and 66.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 12.4 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t2_both_latency_guard_glia_r3 (eviction and queue order) | +29.1 pp | +27.0 pp | -39% | -31% | 10.8 s | 10.1 s | +8.2 pp | +8.0 pp | 10,710 / 742 / 0 / 0 |

## Job 3734262: unicache-t3.heldout.w420.jsonl, 1.365x, 13000 blocks, node gh152

30 requests compared. LRU with first come, first served: goodput 100.0% on the GPU and 100.0% in the simulator; mean latency 3,132 and 3,008 ms; p99 first-token time 0.2 and 0.2 s; hit ratio 7.8 and 7.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 0.2 s | 0.2 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t3_both_latency_guard_glia_r1 (eviction and queue order) | +0.0 pp | +0.0 pp | -1% | +0% | 0.3 s | 0.2 s | +0.0 pp | +0.0 pp | 12,949 / 1,420 / 0 / 0 |
| 3 | agent_t3_both_latency_guard_r6 (eviction and queue order) | -3.3 pp | +0.0 pp | -51% | +0% | 0.2 s | 0.2 s | -5.7 pp | +0.0 pp | — |

## Job 3734420: bc.heldout.t150.jsonl, 0.12x, 13000 blocks, node gh017

946 requests compared. LRU with first come, first served: goodput 56.4% on the GPU and 74.6% in the simulator; mean latency 37,387 and 26,764 ms; p99 first-token time 32.5 and 21.4 s; hit ratio 29.2 and 19.1%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 32.5 s | 21.4 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_bc_both_latency_guard_glia_r2 (eviction and queue order) | +13.5 pp | +11.8 pp | -9% | -8% | 45.3 s | 33.5 s | +2.5 pp | +5.3 pp | 9,643 / 255 / 0 / 0 |
| 3 | agent_bc_both_latency_guard_r3 (eviction and queue order) | +15.5 pp | +10.6 pp | -13% | -11% | 48.2 s | 31.9 s | +6.0 pp | +8.4 pp | 11,041 / 10,216 / 63,443 / 0 |

## Job 3735249: unicache-t1.heldout.w240.jsonl, 0.6x, 13000 blocks, node gh053

6,787 requests compared. LRU with first come, first served: goodput 57.0% on the GPU and 51.9% in the simulator; mean latency 3,463 and 3,959 ms; p99 first-token time 7.4 and 8.9 s; hit ratio 53.6 and 51.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 7.4 s | 8.9 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t1_both_latency_guard_glia_r2 (eviction and queue order) | +5.7 pp | +14.2 pp | -10% | -23% | 13.5 s | 9.7 s | +3.2 pp | +8.8 pp | 8,716 / 2,480 / 0 / 0 |
| 3 | agent_t1_both_latency_guard_r1 (eviction and queue order) | +12.0 pp | +12.2 pp | -24% | -27% | 3.7 s | 4.9 s | +6.4 pp | +7.9 pp | 7,971 / 1,227 / 0 / 0 |

## Job 3735490: unicache-t3.heldout.w420.jsonl, 1.365x, 13000 blocks, node gh019

1,987 requests compared. LRU with first come, first served: goodput 21.5% on the GPU and 31.8% in the simulator; mean latency 15,716 and 10,342 ms; p99 first-token time 23.0 and 15.9 s; hit ratio 21.8 and 21.8%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 23.0 s | 15.9 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t3_both_latency_guard_r6 (eviction and queue order) | +2.6 pp | +18.8 pp | -5% | -12% | 22.5 s | 14.6 s | +7.2 pp | +6.8 pp | 13,151 / 2,754 / 0 / 0 |
| 3 | agent_t3_both_latency_guard_glia_r1 (eviction and queue order) | +2.3 pp | +16.8 pp | -13% | -14% | 25.7 s | 19.1 s | +5.2 pp | +5.0 pp | 13,162 / 1,483 / 0 / 0 |

## Job 3735726: unicache-t2.heldout.w420.jsonl, 1.0x, 8000 blocks, node gh030

3,840 requests compared. LRU with first come, first served: goodput 54.6% on the GPU and 58.7% in the simulator; mean latency 6,971 and 5,689 ms; p99 first-token time 12.4 and 9.8 s; hit ratio 62.3 and 62.7%.

| Run | Policy | Goodput gain, GPU | simulator | Mean latency, GPU | simulator | p99 first-token time, GPU | simulator | Hit ratio gain, GPU | simulator | Hook: asked / changed / held / invalid |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | lru eviction, first come first served (no hook) | +0.0 pp | +0.0 pp | +0% | +0% | 12.4 s | 9.8 s | +0.0 pp | +0.0 pp | — |
| 2 | agent_t2_both_latency_guard_glia_untuned_r3 (eviction and queue order) | +27.1 pp | +20.3 pp | -39% | -20% | 9.9 s | 11.8 s | +10.6 pp | +10.0 pp | 11,014 / 4,864 / 0 / 0 |
| 3 | agent_t2_both_latency_guard_glia_r3 (eviction and queue order) | +32.1 pp | +28.1 pp | -43% | -31% | 10.1 s | 10.2 s | +9.4 pp | +9.1 pp | 10,255 / 686 / 0 / 0 |
| 4 | agent_t2_both_latency_guard_r3 (eviction and queue order) | +31.0 pp | +30.7 pp | -40% | -32% | 10.3 s | 10.3 s | +10.2 pp | +9.5 pp | 10,390 / 1,194 / 0 / 0 |

