#!/bin/bash
# One GH200, several replays back to back on the SAME node, each with a fresh
# vLLM server. Policies must be compared inside one job: GH200 nodes differ by
# 1-3% in speed, and near the load knee that moves goodput by several points
# (jobs 3721000 and 3721830: same window, same policy, 69.7% against 78.5%).
# Submit from $K:  sbatch --time=HH:MM:SS gpu/replay_multi.sbatch SPEEDUP BLOCKS TRACE:POLICY [TRACE:POLICY ...]
#   SPEEDUP   arrival-rate multiplier       BLOCKS  cap on KV blocks
#   TRACE     file under $K/traces          POLICY  native (vLLM's own LRU) or a kvpolicy name
#   A third field ":events" on an entry records that run's hook events to events.tsv.
# Repeat an entry (for example the LRU one, first and last) to measure run-to-run noise.
# Each run writes $K/results/replay-<job>-<n>/. Budget a job as 150 s + runs x (replay seconds + 200 s).
#SBATCH --job-name=kvsim-multi
#SBATCH --account=bcjw-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
SPEEDUP=$1; BLOCKS=$2; shift 2
RUNS=("$@")
LIMIT_S=${LIMIT_S:-1800}
JOB_T0=$(date +%s)
K=${K:-/work/hdd/bcjw/maenlle2/kvsim}
MODEL=$K/hf/Qwen3-32B-FP8
cd "$K"
# The packed Python environment must sit at the path it was built under (see replay.sbatch).
STORE=/tmp
if [ "$(df -Pk /tmp | awk 'NR==2 {print $4}')" -lt 20000000 ]; then STORE=/dev/shm; fi
rm -rf "$STORE/maenlle2-kvsim-store"; mkdir -p "$STORE/maenlle2-kvsim-store"
rm -rf /tmp/maenlle2-kvsim; ln -sfn "$STORE/maenlle2-kvsim-store" /tmp/maenlle2-kvsim
L=/tmp/maenlle2-kvsim
trap 'rm -rf "$STORE/maenlle2-kvsim-store" /tmp/maenlle2-kvsim' EXIT
tar xf "$K/venv.tar" -C "$L"
echo "[job] unpacked environment in $(( $(date +%s) - JOB_T0 )) s on $(hostname -s); ${#RUNS[@]} runs"
source "$L/venv/bin/activate"
export PYTHONPATH=$K/gpu:$K HF_HOME=$K/hf HF_HUB_OFFLINE=1
export VLLM_HOST_IP=127.0.0.1 PYTHONFAULTHANDLER=1 VLLM_SERVER_DEV_MODE=1
# Hook version: kv_hook2 gives policies block ids that are never reused (jobs from 3722997 on used kv_hook).
export KVSIM_HOOK=${KVSIM_HOOK:-kv_hook2}

n=0
for entry in "${RUNS[@]}"; do
  n=$((n + 1))
  IFS=: read -r TRACE POLICY FLAG <<< "$entry"   # TRACE:POLICY[:events | :joint | :<scheduling policy under kvpolicy/sched>]
  OUT=$K/results/replay-$SLURM_JOB_ID-$n
  mkdir -p "$OUT"
  unset KVSIM_EVENT_LOG
  # ":events" records every hook event of this run (about 1 M lines), to compare with the simulator's.
  if [ "${FLAG:-}" = events ]; then export KVSIM_EVENT_LOG=$OUT/events.tsv; fi
  RUN_T0=$(date +%s)
  # Split the time that is left evenly over the runs that are left.
  SLOT=$(( (LIMIT_S - (RUN_T0 - JOB_T0) - 30) / (${#RUNS[@]} - n + 1) ))
  PORT=$((8000 + SLURM_JOB_ID % 1000 + n))
  export STEPLOG_PATH=$OUT/steplog.jsonl
  unset KVSIM_POLICY_ARGS
  if [ "$POLICY" != native ]; then export KVSIM_POLICY_ARGS="{\"policy\": \"$POLICY\"}"; fi
  # Scheduling policy (gpu/sched_hook.py): "joint" = the eviction policy object also orders the queue.
  unset KVSIM_SCHED_ARGS
  if [ "${FLAG:-}" = joint ]; then export KVSIM_SCHED_ARGS='{"policy": "@evict"}';
  elif [ -n "${FLAG:-}" ] && [ "$FLAG" != events ]; then export KVSIM_SCHED_ARGS="{\"policy\": \"$FLAG\"}"; fi
  echo "{\"trace\": \"$TRACE\", \"speedup\": $SPEEDUP, \"window_s\": 0, \"policy\": \"$POLICY\", \"blocks\": \"$BLOCKS\", \"job\": \"$SLURM_JOB_ID-$n\", \"node\": \"$(hostname -s)\", \"order\": $n, \"runs_in_job\": ${#RUNS[@]}, \"hook\": \"$KVSIM_HOOK\", \"sched\": \"${FLAG:-}\"}" > "$OUT/run.json"
  echo "[run $n] $(date +%T) trace=$TRACE speedup=$SPEEDUP policy=$POLICY blocks=$BLOCKS slot=${SLOT}s starting vLLM"
  # Own process group, so the engine's child processes can be killed with the server.
  setsid python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name qwen3-32b-fp8 \
    --host 127.0.0.1 --port $PORT \
    --scheduler-cls steplog.StepLogScheduler \
    --max-num-seqs 32 --max-num-batched-tokens 8192 --max-model-len 32768 \
    --gpu-memory-utilization 0.9 --enable-prompt-tokens-details --num-gpu-blocks-override "$BLOCKS" \
    > "$OUT/vllm.log" 2>&1 &
  SERVER=$!
  READY=0
  for i in $(seq 1 130); do
    if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then READY=1; break; fi
    if ! kill -0 $SERVER 2>/dev/null; then echo "[run $n] server exited early"; break; fi
    sleep 3
  done
  echo "[run $n] ready=$READY after $(( $(date +%s) - RUN_T0 )) s"
  if [ "$READY" = 1 ]; then
    python gpu/smoke_client.py --url http://127.0.0.1:$PORT/v1/completions --model qwen3-32b-fp8 > "$OUT/warmup.jsonl" 2>&1
    curl -s -X POST http://127.0.0.1:$PORT/reset_prefix_cache > /dev/null 2>&1
    BUDGET=$(( SLOT - ($(date +%s) - RUN_T0) - 45 ))
    echo "[run $n] $(date +%T) replay budget ${BUDGET}s"
    python gpu/replay_client.py --url http://127.0.0.1:$PORT/v1/completions --trace "traces/$TRACE" --model qwen3-32b-fp8 \
      --out "$OUT/requests.jsonl" --speedup "$SPEEDUP" --window-s 0 --max-s "$BUDGET" &
    CLIENT=$!
    ( sleep "$BUDGET"; kill -INT $CLIENT 2>/dev/null; sleep 8; kill -9 $CLIENT 2>/dev/null ) &
    WATCH=$!
    wait $CLIENT
    kill $WATCH 2>/dev/null
  else
    kill -ABRT $SERVER 2>/dev/null; sleep 3
    grep -v "torch/_" "$OUT/vllm.log" | tail -30 | cut -c1-300
  fi
  kill -INT -- -$SERVER 2>/dev/null; sleep 10; kill -9 -- -$SERVER 2>/dev/null
  wait $SERVER 2>/dev/null
  # The next server needs the GPU memory back.
  for i in $(seq 1 30); do
    USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "$USED" ] && [ "$USED" -lt 2000 ]; then break; fi
    sleep 2
  done
  echo "[run $n] $(date +%T) done: requests $(wc -l < "$OUT/requests.jsonl" 2>/dev/null)  passes $(wc -l < "$OUT/steplog.jsonl" 2>/dev/null)  gpu memory in use ${USED:-?} MiB  took $(( $(date +%s) - RUN_T0 )) s"
done
echo "[job] $(date +%T) all runs done in $(( $(date +%s) - JOB_T0 )) s"
