#!/usr/bin/env bash
set -euo pipefail
cd "${UNICACHE_GPU_REPO:?Set the GPU checkout path}"
: "${CUDA_VISIBLE_DEVICES:?Select a shared A100 with sufficient free memory}"
PY=${UNICACHE_GPU_PYTHON:?Set the GPU virtualenv Python}
INPUT=$PWD/t2-rate025-validation
QUEUE=$PWD/results/t2-rate025-validation-1
mkdir "$QUEUE"
exec > "$QUEUE/queue.log" 2>&1
printf 'started %s\n' "$(date -Is)" > "$QUEUE/status.txt"
sha256sum "$INPUT/policy.py" "$INPUT/eval.server.yaml" "$INPUT/predictions.json" > "$QUEUE/input-sha256.txt"
export VLLM_USE_V1=0 PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg COLLECT_TRACE=0
export UNICACHE_ALLOW_SMALL_KV_CACHE=1 VLLM_ATTENTION_BACKEND=XFORMERS
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.free,utilization.gpu --format=csv -l 10 > "$QUEUE/gpu-monitor.csv" &
MONITOR=$!
trap 'rc=$?; kill "$MONITOR" 2>/dev/null || true; printf "exit=%s %s\n" "$rc" "$(date -Is)" >> "$QUEUE/status.txt"' EXIT
for policy in LRU LFU Agent; do
  out="$QUEUE/$policy"
  mkdir "$out"
  export UNICACHE_COMPLETIONS="$out/completed.json" MPLCONFIGDIR="$out/mpl" VLLM_CACHE_ROOT="$out/cache" VLLM_CONFIG_ROOT="$out/config"
  unset UNICACHE_POLICY_CANDIDATE UNICACHE_POLICY_INTERFACE POLICY_AGENT_INTERFACE
  engine="$policy"
  if [[ "$policy" == Agent ]]; then
    engine=LFU
    export UNICACHE_POLICY_CANDIDATE="$INPUT/policy.py" UNICACHE_POLICY_INTERFACE=v2 UNICACHE_POLICY_SANDBOX=unshare
  fi
  printf 'running %s %s\n' "$policy" "$(date -Is)" >> "$QUEUE/status.txt"
  nvidia-smi > "$out/gpu-before.txt"
  cmd=("$PY" -m policy_agent.replay --model "$PWD/models/Llama-3.2-3B-Instruct"
    --device cuda --disable-simulation --max-num-seqs 32 --max-model-len 131072 --block-size 16
    --simulator-num-gpu-blocks 4096 --simulator-num-cpu-blocks 0 --eviction-policy "$engine" --enable-prefix-caching
    --simulator-task-config "$INPUT/eval.server.yaml" --simulator-output-dir "$out"
    --simulator-step-log "$out/steps.csv" --log-level WARNING)
  printf '%q ' "${cmd[@]}" > "$out/command.sh"
  "${cmd[@]}" > "$out/run.log" 2>&1
  "$PY" validate_run.py "$INPUT/eval.server.yaml" "$out" > "$out/validation.txt"
  nvidia-smi > "$out/gpu-after.txt"
  printf 'validated %s %s\n' "$policy" "$(date -Is)" >> "$QUEUE/status.txt"
done
printf 'completed %s\n' "$(date -Is)" >> "$QUEUE/status.txt"
