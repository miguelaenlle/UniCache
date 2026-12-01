# Agent-developed policies from the four-loop experiment

One file per agent run: the submission that run deployed. Chutes T1 to T6, x8, 45 minutes and 8
submissions per run, start from LRU. "Tune" and "deploy" are mean QTTFT against LRU on the same
window, from a cold-start replay of that window; negative is faster. A policy tuned on window i was
deployed on window i+2. See [../online-serving.md](../online-serving.md).

| File | Loop | Tuned on | Submission deployed (of) | Tune vs LRU | Deploy vs LRU | sha256 (first 12) |
|---|---|---|---:|---:|---:|---|
| `basic-T1.py` | Basic loop (the T1 policy is also the naive loop) | T1 | 2 (of 7) | -1.4 % | -0.7 % | `823b1a156c21` |
| `basic-T2.py` | Basic loop | T2 | 5 (of 6) | -4.6 % | +0.8 % | `50309fbdf938` |
| `basic-T3.py` | Basic loop | T3 | 6 (of 7) | -1.7 % | -8.9 % | `ddd3e2718669` |
| `basic-T4.py` | Basic loop | T4 | 4 (of 5) | -9.3 % | -1.0 % | `c03f3450bf40` |
| `all-T2.py` | Basic loop, all previous | T1 to T2 | 4 (of 7) | -2.9 % | -5.7 % | `5719af4fe77c` |
| `exp-T2.py` | Experiential loop | T2 | 2 (of 5) | -4.1 % | -1.6 % | `581ba07b3bfc` |
| `all-exp-T2.py` | Experiential loop, all previous | T1 to T2 | 4 (of 6) | -2.0 % | -2.9 % | `2f171ff7571c` |
| `all-T3.py` | Basic loop, all previous | T1 to T3 | 4 (of 6) | -1.8 % | +14.8 % | `d043811e7745` |
| `exp-T3.py` | Experiential loop | T3 | 3 (of 6) | -1.7 % | -7.3 % | `1bccd40a95fe` |
| `all-T4.py` | Basic loop, all previous | T1 to T4 | 1 (of 4) | -2.2 % | -1.0 % | `e0dd011a72c1` |
| `all-exp-T3.py` | Experiential loop, all previous | T1 to T3 | 5 (of 6) | -1.7 % | -2.6 % | `05419413520b` |
| `exp-T4.py` | Experiential loop | T4 | 5 (of 5) | -7.2 % | -1.0 % | `da6c04dce136` |
| `all-exp-T4.py` | Experiential loop, all previous | T1 to T4 | 2 (of 4) | -2.1 % | -0.9 % | `0028573affb3` |
