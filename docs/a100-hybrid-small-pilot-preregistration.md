# A100 Hybrid T1 small-cache pilot: baseline predictions

Pre-registration for LRU and UniCache GPU eval before either full GPU replay.
Trace: Miguel's frozen Hybrid T1 eval at x2 load, 13,621 requests; 3B model,
FCFS, 4096 GPU blocks x 16 tokens, zero CPU blocks, batch cap 32, max model
length 131072. The pilot changes the original cache and block size. Replay is
on a shared A100 and must be labeled accordingly. GPU workers execute dummy
weights and the recorded output tokens. A1 predictions will be recorded before
its own full GPU evaluation, once its simulation completes. No GPU evaluation
will select policies or tune the configuration.

Simulator timing: uncalibrated A100 aiconfigurator; no policy CPU cost. LRU and
UniCache simulator scores, mean and p99 TTFT, seconds:

| Split | Policy | Mean TTFT | p99 TTFT | Hit ratio |
|---|---|---:|---:|---:|
| tune | LRU | 12.9711573219 | 27.8339526876 | 9.2316% |
| tune | UniCache | 12.9399245855 | 27.9667755069 | 9.6219% |
| eval | LRU | 9.2107233262 | 17.5467240982 | 17.7022% |
| eval | UniCache | 9.1540733334 | 17.5143571836 | 18.5389% |

Simulation complete and all requests/lengths validated. Paths under local
`result/a100-hybrid-pilot/results/sim16-{tune,eval}-{lru,unicache}` contain full
outputs and logs. GPU comparison reports per-run TTFT/ITL, hit ratio, throughput,
request completion and shared-GPU activity; no assumed threshold for success.

Input SHA-256: T1 eval bundle YAML
`5e15b91ee346dcc7f2b47f9c92d3248a973726c99f39eb8ca4a6cceaa5326bc8`;
bundle manifest `b66504edbfce395951acba48baf11eb1adb00e64d0c6d4be04e0a063d9e0de9a`;
replay script `7771966c36b5f7a3229657d2c4386356266d186badb7aa9ab555a70d693fd5b7`.
Code base is `9edbf9b62fd803d27688c9f6218ccc555c32d169`. Output token identity
and total completions must be verified on GPU. A 9-request GPU smoke test passed.


Full replay launch update: the user explicitly requested running the full T1
pilot after declining the commit. Predictions remain saved but uncommitted.
Frozen A1 simulator eval prediction, validated for all 13,621 requests before
its full GPU replay: mean TTFT 8.5262130234 s, p99 TTFT 16.4032130164 s,
mean ITL 0.0217652317 s, makespan 1317.5141498644 s.
Full eval sequence: LRU, UniCache, A1, with identical trace/configuration.
