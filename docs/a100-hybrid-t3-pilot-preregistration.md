# A100 Hybrid T3 full-eval pilot predictions

Full frozen Hybrid T3 eval at x3 load: 3,496 requests, 2,274,996 prompt tokens,
799,316 output tokens. Workloads: APPS 900 sessions, CodeParrot 900,
MASH-QA 900, ShareGPT 250; no ALFRED. No subset or truncation.

Same pilot configuration as T1: Llama-3.2-3B-Instruct architecture, dummy weights
and recorded output tokens on GPU; real CUDA execution. 4,096 x 16-token KV
blocks (~7 GiB), zero CPU blocks, FCFS, batch cap 32, max model length 131,072.
This differs from Miguel's original larger cache. GPU 7 on the shared lab server is shared.
Run frozen LRU, UniCache, and T3 A1 sequentially, once each. No policy selection
or tuning on eval. No new scheduling policies in this experiment.

Simulator: uncalibrated aiconfigurator a100_sxm, no additional CPU/policy cost.
Predictions saved before corresponding GPU replays, uncommitted, following the
user's prior decision to run without a commit. All three predictions are now saved before any T3 GPU replay.
All completed simulator runs validated request
count, prompt/output lengths and latency coverage.

| Policy | Mean TTFT (s) | p99 TTFT (s) | Mean ITL (ms) | Makespan (s) |
|---|---:|---:|---:|---:|
| lru | 2.4599639874 | 9.0884298216 | 9.93696869 | 899.53798502 |
| unicache | 2.3129246847 | 8.8631861282 | 9.88432521 | 898.54703063 |
| a1 | 2.1034507257 | 8.4038030533 | 9.75205800 | 896.89353731 |

Input SHA-256:

- `run_pilot_t3.sh`: `8bcfc19db33f3559247d1c77d3f7fa8e3a8ffe8df5be25c41b3adbc86e0dca44`
- `eval.yaml`: `06d40f9a7a0e58769e4f594ccc5efbd18b2798b34b95854043271b78ff51881f`
- `A1-011206-863092-hybrid-t3.py`: `0e9dee4858a412840c3639f5a752191e0c49b1bb317c70afdd20cd007f8ffbc9`

Source base: `9edbf9b62fd803d27688c9f6218ccc555c32d169`.
