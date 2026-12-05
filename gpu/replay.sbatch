#!/bin/bash
# One GH200, <= 15 min: serve a trace window in real time with vLLM 0.33.0
# (default async scheduling) and record per-request latency and cache hits.
# Submit from $K:  sbatch gpu/replay.sbatch TRACE SPEEDUP WINDOW_S [POLICY] [BLOCKS]
#   TRACE     file under $K/traces        SPEEDUP   arrival-rate multiplier
#   WINDOW_S  only sessions starting in the first N trace seconds
#   POLICY    native (vLLM's own LRU) or a kvpolicy name such as lru, fifo
#   BLOCKS    cap on KV blocks (omit for the GPU's full cache)
#SBATCH --job-name=kvsim-replay
#SBATCH --account=bcjw-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=100G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
TRACE=$1; SPEEDUP=${2:-1}; WINDOW_S=${3:-0}; POLICY=${4:-native}; BLOCKS=${5:-}
LIMIT_S=${LIMIT_S:-900}
JOB_T0=$(date +%s)
K=${K:-/work/hdd/bcjw/maenlle2/kvsim}
OUT=$K/results/replay-$SLURM_JOB_ID
MODEL=$K/hf/Qwen3-32B-FP8
mkdir -p "$OUT"
cd "$K"
# Unpack the packed Python environment onto node-local disk (importing vLLM
# from the shared disk took over 5 minutes). It must sit at the path it was
# built under, because its scripts and compile caches name that path, so only
# one of our jobs may run on a node at a time. The interactive partition allows
# one job per user, which guarantees that.
STORE=/tmp
if [ "$(df -Pk /tmp | awk 'NR==2 {print $4}')" -lt 20000000 ]; then STORE=/dev/shm; fi
rm -rf "$STORE/maenlle2-kvsim-store"; mkdir -p "$STORE/maenlle2-kvsim-store"
rm -rf /tmp/maenlle2-kvsim; ln -sfn "$STORE/maenlle2-kvsim-store" /tmp/maenlle2-kvsim
L=/tmp/maenlle2-kvsim
trap 'rm -rf "$STORE/maenlle2-kvsim-store" /tmp/maenlle2-kvsim' EXIT
T_UNPACK=$(date +%s)
tar xf "$K/venv.tar" -C "$L"
echo "[job] unpacked environment in $(( $(date +%s) - T_UNPACK )) s"
source "$L/venv/bin/activate"
PORT=$((8000 + SLURM_JOB_ID % 1000))
export PYTHONPATH=$K/gpu:$K HF_HOME=$K/hf HF_HUB_OFFLINE=1 STEPLOG_PATH=$OUT/steplog.jsonl
export VLLM_HOST_IP=127.0.0.1 PYTHONFAULTHANDLER=1 VLLM_SERVER_DEV_MODE=1
EXTRA=""
if [ -n "$BLOCKS" ]; then EXTRA="--num-gpu-blocks-override $BLOCKS"; fi
if [ "$POLICY" != native ]; then export KVSIM_POLICY_ARGS="{\"policy\": \"$POLICY\"}"; fi
echo "{\"trace\": \"$TRACE\", \"speedup\": $SPEEDUP, \"window_s\": $WINDOW_S, \"policy\": \"$POLICY\", \"blocks\": \"$BLOCKS\", \"job\": \"$SLURM_JOB_ID\", \"node\": \"$(hostname -s)\"}" > "$OUT/run.json"
echo "[job] $(date +%T) trace=$TRACE speedup=$SPEEDUP window=${WINDOW_S}s policy=$POLICY blocks=${BLOCKS:-full} starting vLLM"
python -m vllm.entrypoints.openai.api_server --model "$MODEL" --served-model-name qwen3-32b-fp8 \
  --host 127.0.0.1 --port $PORT \
  --scheduler-cls steplog.StepLogScheduler \
  --max-num-seqs 32 --max-num-batched-tokens 8192 --max-model-len 32768 \
  --gpu-memory-utilization 0.9 --enable-prompt-tokens-details $EXTRA \
  > "$OUT/vllm.log" 2>&1 &
SERVER=$!
READY=0
for i in $(seq 1 130); do
  if curl -sf http://127.0.0.1:$PORT/health > /dev/null 2>&1; then READY=1; break; fi
  if ! kill -0 $SERVER 2>/dev/null; then echo "[job] server exited early"; break; fi
  sleep 3
done
NOW=$(date +%s)
echo "[job] ready=$READY after $((NOW - JOB_T0)) s"
if [ "$READY" != 1 ]; then
  kill -ABRT $SERVER 2>/dev/null; sleep 3
  grep -v "torch/_" "$OUT/vllm.log" | tail -40 | cut -c1-300
  kill -9 $SERVER 2>/dev/null
  exit 1
fi
grep -i -E "GPU KV cache size" "$OUT/vllm.log" | cut -c1-200 | tail -1
# One throwaway request so first-use costs do not land on the trace.
python gpu/smoke_client.py --url http://127.0.0.1:$PORT/v1/completions --model qwen3-32b-fp8 > "$OUT/warmup.jsonl" 2>&1
curl -s -X POST http://127.0.0.1:$PORT/reset_prefix_cache > /dev/null 2>&1
NOW=$(date +%s)
BUDGET=$((LIMIT_S - (NOW - JOB_T0) - 75))
echo "[job] $(date +%T) replay budget ${BUDGET}s"
python gpu/replay_client.py --url http://127.0.0.1:$PORT/v1/completions --trace "traces/$TRACE" --model qwen3-32b-fp8 --out "$OUT/requests.jsonl" \
  --speedup "$SPEEDUP" --window-s "$WINDOW_S" --max-s "$BUDGET" &
CLIENT=$!
# Stop the client at the budget even if requests are still in flight, then give
# the server a moment to write its logs before the job's time limit.
( sleep "$BUDGET"; kill -INT $CLIENT 2>/dev/null; sleep 8; kill -9 $CLIENT 2>/dev/null ) &
wait $CLIENT
kill -INT $SERVER 2>/dev/null; sleep 10; kill -9 $SERVER 2>/dev/null
echo "[job] requests: $(wc -l < "$OUT/requests.jsonl" 2>/dev/null)  passes: $(wc -l < "$OUT/steplog.jsonl")"
echo "[job] $(date +%T) done"
