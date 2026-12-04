#!/bin/bash
# One GH200, <= 15 min: start vLLM 0.33.0 with the step logger, run a short
# smoke check, then the synthetic timing sweep for whatever time is left.
# Submit from $K:  sbatch gpu/sweep.sbatch [seed]
#SBATCH --job-name=kvsim-sweep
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
SEED=${1:-1}
MIXED=${3:-0}        # >0: run this many randomized mixed cases instead of the grid
MODE=${2:-async}   # async = vLLM's default; sync = one pass at a time (clean per-pass times)
LIMIT_S=${LIMIT_S:-900}
JOB_T0=$(date +%s)
K=${K:-/work/hdd/bcjw/maenlle2/kvsim}
OUT=$K/results/sweep-$SLURM_JOB_ID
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
export PYTHONPATH=$K/gpu HF_HOME=$K/hf HF_HUB_OFFLINE=1 STEPLOG_PATH=$OUT/steplog.jsonl
# Without this vLLM hangs at start-up on DeltaAI compute nodes while it looks
# up the host's address (seen 2026-11-25 and again 2026-12-03).
export VLLM_HOST_IP=127.0.0.1
export PYTHONFAULTHANDLER=1
EXTRA=""
if [ "$MODE" = sync ]; then export STEPLOG_SYNC=1; EXTRA="--no-async-scheduling"; fi

{ hostname; date; nvidia-smi; nproc; free -g | head -2; } > "$OUT/hardware.txt" 2>&1
echo "[job] $(date +%T) seed=$SEED mode=$MODE starting vLLM"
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
  # Fail fast with evidence: ask Python for every thread's stack, then stop.
  kill -ABRT $SERVER 2>/dev/null; sleep 3
  echo "[job] vllm.log tail:"; grep -v "torch/_" "$OUT/vllm.log" | tail -60 | cut -c1-300
  kill -9 $SERVER 2>/dev/null
  exit 1
fi
grep -i -E "GPU KV cache size|Maximum concurrency|CUDA graph|max model len|Loading weights took|Model loading took|init engine .* took|Graph capturing finished" "$OUT/vllm.log" | cut -c1-220 | tail -12
head -c 400 "$OUT/steplog.jsonl"; echo

python gpu/smoke_client.py --url http://127.0.0.1:$PORT/v1/completions --model qwen3-32b-fp8 > "$OUT/smoke.jsonl" 2>&1
echo "[job] smoke: $(wc -l < "$OUT/smoke.jsonl") lines"; head -n 4 "$OUT/smoke.jsonl" | cut -c1-260

NOW=$(date +%s)
BUDGET=$((LIMIT_S - (NOW - JOB_T0) - 75))
echo "[job] $(date +%T) sweep budget ${BUDGET}s"
if [ "$BUDGET" -gt 30 ]; then
  python gpu/sweep.py --url http://127.0.0.1:$PORT/v1/completions --model qwen3-32b-fp8 --out "$OUT/cases.jsonl" --budget-s "$BUDGET" --seed "$SEED" --mixed "$MIXED"
fi
kill -INT $SERVER 2>/dev/null; sleep 6; kill -9 $SERVER 2>/dev/null
echo "[job] cases: $(wc -l < "$OUT/cases.jsonl" 2>/dev/null)  passes: $(wc -l < "$OUT/steplog.jsonl")"
echo "[job] $(date +%T) done"
