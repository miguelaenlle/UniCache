# Shared A100 KV cache experiments

These experiments test prefix-cache eviction with native FCFS scheduling. They include default-timing pilots, empirical timing calibration, Codex policy optimization, arrival-rate diagnostics, and full T2 GPU eval. The agent did not consistently beat native heuristics; the calibrated simulator still mispredicted latency on subsequent shared-GPU runs.

The compact, reviewable evidence is in [reports/a100-kv-sim2real](../reports/a100-kv-sim2real/README.md). This branch excludes the local request-scheduling implementation and its results. The earlier scheduling work is archived locally, outside version control.

## Configuration and interpretation

| Setting | Our pilot |
|---|---|
| Serving model | Llama-3.2-3B-Instruct architecture |
| GPU execution | Dummy weights, recorded output lengths, real CUDA kernels and wall time |
| KV cache | 4096 blocks x 16 tokens = 65536 token slots, about 7 GiB |
| CPU cache blocks | 0 |
| Batch cap | 32 sequences |
| Maximum model length | 131072; recorded requests are shorter than cache capacity |
| Scheduler | Native FCFS |
| Hardware | Shared A100-SXM4-80GB; contention is not controlled |
| Agent | Codex CLI structured proposals, tool-disabled isolated context; offline v2 policy workers |
| Selection | Minimum mean tune TTFT, then freeze policy before held-out simulator eval |

Miguel's reported original setup used Claude Opus, started from LRU, used uncalibrated AIC timings, and had 66355 blocks x 8 tokens = 530840 token slots. Our recent cache is about 8.1 times smaller. Our best-native-heuristic start, coding model/driver, charged worker overhead, and subsequent arrival-rate choices also differ. This is an adaptation, not an exact replication of the original agent experiment.

TTFT is first output timestamp minus scheduled arrival. Mean ITL pools consecutive output-token gaps across requests. Hit ratio is total hit prompt tokens divided by total prompt tokens; changes are reported in percentage points. GPU timestamps are engine-observed outputs, not a network-client benchmark. The GPU async output path and CPU sync path differ. This is not a text-quality evaluation.

## Experiment sequence

1. Replay frozen bundled Miguel A1 policies, LRU and UniCache on full T1/T3 eval with default AIC A100 timings and the smaller pilot cache; compare with sequential GPU runs.
2. Collect synthetic GPU step timings and develop calibration revisions v1, v2, v3.
3. Optimize KV eviction with frozen v3 on T1/T2/T3 at their supplied rates: 30 candidate submissions each, plus unchanged starting-worker submission 0. Score selected policies once on simulator eval.
4. Sweep relative first-turn arrival multipliers 0.125, 0.25, 0.5, 1 on tune. Run LRU at every rate and five native heuristics at the selected transition point, then worker controls. Select the first tested rate above the minimum whose LRU mean TTFT is at least twice the minimum-rate score. This is not a maximum-headroom guarantee. Completed: 30 cases.
5. Run new 30-submission optimizations on T1 at 0.5 and T2 at 0.25. Both finished and selected submission 30. Native LFU was the best tune heuristic and starting policy in both.
6. Replay all 5593 T2 eval requests at 0.25 on A100 for LRU, LFU, the frozen agent, and UniCache. All validated. T1's new selected policy has not been GPU-tested.

The supplied original loads are labeled T1 x2, T2 x2.5, T3 x3. A relative multiplier of 1 preserves the supplied configuration. Our sweep divides frozen first-turn timestamps by the multiplier and preserves follow-up think-time parameters. It does not simply undo the original load transformation. Follow-up arrivals depend on previous response completion, so realized arrivals change with execution timing.

## Timing calibration

V1 uses nonnegative least squares to fit a scale and intercept to raw AIC predictions. V2 uses nonnegative relative-error regression on batch/token features, with equal development-run influence, and separately measures request admission and reference-worker communication. V3 refits decode and high-cache prefill on an existing GPU6 synthetic reference grid, while retaining V2's ordinary-prefill formula. Ordinary-prefill development measurements include GPU1/GPU6 conditions. No T2 latency scores fitted these coefficients.

The v3 decode formula in milliseconds is approximately `20.673 + 0.125 * sequences + 0.2045 * total_KV_tokens / 1000`. Ordinary prefill is approximately `21.917 + 62.732 * new_tokens / 1000 + 38.964 * cached_tokens / 1000`. A separate interaction formula applies when every prompt is at least 90% cached. That branch choice was informed by trace diagnostics, so historical T3 results are retrospective diagnostics, not a completely untouched validation set.

Reference-worker RPC cost is about 0.10372 ms/call, including communication and reference computation. Arbitrary agent computation is not fully priced. Native engine processing is included in measured step wall time; the extra CPU multiplier remains zero to avoid double counting. Shared-device contention is monitored but is not explicitly predicted by the fixed formulas.

See [initial calibration](a100-timing-calibration.md), [v2 checks](a100-shared-calibration-v2.md), [v3 refit](a100-offline-calibration-v3.md), and [gap analysis](a100-shared-calibration-gap-analysis.md). Calibration JSON files are included under `calibrations/`.

## Results and limitations

Use the report tables and machine-readable summaries together. Native LRU is the standard baseline; the best heuristic is selected on tune among LRU, LFU, FIFO, LeCaR, UniCache. The matching worker start measures agent progress separately. Do not describe its improvement as a gain over native LFU or LRU.

For T2 at 0.25, the selected policy's simulator tune TTFT is 27.14 s versus native LRU 26.29 s and native LFU 25.36 s. It improves worker LFU from 28.24 s by 3.89%. On simulator eval it narrowly beats LRU, but not LFU or UniCache. GPU measurements show 3.03 s for the agent versus 9.42 s LRU, 0.901 s LFU, and 0.887 s UniCache. These are observed single-run differences, not controlled causal speedups.

GPU0 sharing changed during LRU; a roughly 28 GiB co-tenant allocation disappeared before LFU. UniCache's GPU0 startup failed when a different job filled memory; its successful retry used GPU7. The telemetry supports a contention confound, not a decomposition of all latency differences. On actual recorded T2 decode shapes v3 prices about 23 ms while measured averages are 8-10 ms. Queueing amplifies step errors and changes cache dynamics. Higher cache-hit ratio did not guarantee lower TTFT.

Preregistrations were saved before GPU runs but not committed at that time, following the user's instruction. Publishing them now does not make them timestamped prior Git commitments. GPU result exports label whether evidence was downloaded or transcribed from validated terminal output. Full raw GPU artifacts remain on the lab server; a later SSH expiry prevented a complete raw archive export.

The default-timing replay of the newly selected T1/T2 policies has not run. Scripts prepared for that comparison are not completed experiments. The original Claude setup was prepared only; Claude was unavailable and installation was not approved. No Claude agent run is claimed. Future adaptation informed by these eval results needs fresh final test data.

## Reproduce and inspect

```bash
bash setup-simulator312.sh
# Install the optional AIC dependencies described in docs/aic-timing.md.
# Obtain model configuration/tokenizer assets and Miguel's frozen trace bundle separately.
.venv-sim312/bin/python scripts/aic_timing/prepare_offline_engine.py \
  --model-dir /path/to/Llama-3.2-3B-Instruct

# Requires a supported authenticated Codex CLI on PATH; no credentials in repository.
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
.venv-sim312/bin/python scripts/run_offline_kv_agent.py \
  --out result/new-t2-rate025 --traces hybrid-t2 \
  --arrival-rate 0.25 --submissions 30 --prepare-only
# Remove --prepare-only to launch a new optimization, not to reproduce exact model proposals.
```

The runner defaults to `result/a100-hybrid-pilot/sim2real-bundle`; use `--bundle` for another location. Supplied YAMLs need correct local data paths. The editable environment belongs to this checkout; do not copy a virtualenv. Model aliases and nondeterministic coding proposals prevent an exact historical agent replay, so use archived candidate snapshots for fixed-policy comparison.

`./policy-agent` remains the original Claude workflow; `scripts/run_offline_kv_agent.py` is the Codex experiment driver. Policy workers require an offline OS sandbox. Native simulator runs may require execution outside a parent sandbox that blocks OpenMP shared memory. The new driver selects on tune and evaluates the winner once; the original runner retains its historical protocol.

The compact export excludes raw datasets, per-request traces, model assets, copied engine trees, environments, raw coding-client logs, authentication files, and unexecuted copied reproduction trees. It includes policy snapshots, hashes, histories, aggregate scores and validation evidence. Keep report eval/oracle evidence outside future agent contexts.

Run `scripts/aic_timing/export_kv_results.py` locally to rebuild the compact export from the recorded directories. Some diagnostic helpers use historical run paths; source artifacts must exist at those locations. Missing artifacts are not fabricated.
