#!/usr/bin/env bash
# One new replay: ./run_pilot.sh <sim|gpu> <tune|eval> <LRU|UniCache|A1> <run-name>
set -euo pipefail
cd "${UNICACHE_GPU_REPO:?Set the GPU checkout path}"
mode=${1:?mode}; split=${2:?split}; policy=${3:?policy}; name=${4:?run name}
[[ "$mode" == sim || "$mode" == gpu ]] || { echo 'bad mode' >&2; exit 2; }
[[ "$split" == tune || "$split" == eval ]] || { echo 'bad split' >&2; exit 2; }
[[ "$name" =~ ^[a-zA-Z0-9_-]+$ ]] || { echo 'invalid run name' >&2; exit 2; }
PY=${PY:-${UNICACHE_GPU_PYTHON:?Set the GPU virtualenv Python}}
BLOCK_SIZE=${BLOCK_SIZE:-16}
BLOCKS=${BLOCKS:-4096}
config=${CONFIG_OVERRIDE:-$PWD/sim2real-bundle/traces/hybrid-t2/$split.local.yaml}
[[ -f "$config" ]] || { echo 'Run: $PY localize_traces.py' >&2; exit 2; }
out="$PWD/results/$name"
mkdir -p "$PWD/results"
mkdir "$out"
export VLLM_USE_V1=0 PYTHONHASHSEED=0 VLLM_NO_USAGE_STATS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLBACKEND=Agg COLLECT_TRACE=0
export UNICACHE_COMPLETIONS="$out/completed.json" UNICACHE_ALLOW_SMALL_KV_CACHE=1
export MPLCONFIGDIR="$out/matplotlib" VLLM_CACHE_ROOT="$out/vllm-cache" VLLM_CONFIG_ROOT="$out/vllm-config"
unset UNICACHE_POLICY_CANDIDATE UNICACHE_POLICY_INTERFACE POLICY_AGENT_INTERFACE
case "$policy" in
 LRU) engine=LRU ;;
 UniCache) engine=SimpleHYBRID ;;
 A1) engine=LRU; export UNICACHE_POLICY_INTERFACE=v2
     export UNICACHE_POLICY_CANDIDATE="$PWD/sim2real-bundle/policies/hybrid-t2/A1-011212-764512-hybrid-t2.py"
     export UNICACHE_POLICY_SANDBOX=${UNICACHE_POLICY_SANDBOX:-unshare} ;;
 *) echo 'invalid policy' >&2; exit 2 ;;
esac
if [[ "$mode" == gpu ]]; then
  : "${CUDA_VISIBLE_DEVICES:?Set to the selected GPU index}"
  export VLLM_ATTENTION_BACKEND=XFORMERS
  timing=(--device cuda --disable-simulation)
  nvidia-smi > "$out/gpu-before.txt"
else
  timing=(--device cpu --simulator-enable-virtual-time --simulator-timing aic --simulator-aic-system a100_sxm)
fi
cmd=("$PY" -m policy_agent.replay --model "$PWD/models/Llama-3.2-3B-Instruct"
  "${timing[@]}" --max-num-seqs 32 --max-model-len 131072 --block-size "$BLOCK_SIZE"
  --simulator-num-gpu-blocks "$BLOCKS" --simulator-num-cpu-blocks 0
  --eviction-policy "$engine" --enable-prefix-caching
  --simulator-task-config "$config" --simulator-output-dir "$out"
  --simulator-step-log "$out/steps.csv" --log-level WARNING)
printf '%q ' "${cmd[@]}" > "$out/command.sh"
printf '\n' >> "$out/command.sh"
"${cmd[@]}" > "$out/run.log" 2>&1 || { tail -80 "$out/run.log"; exit 1; }
if [[ "$mode" == gpu ]]; then nvidia-smi > "$out/gpu-after.txt"; fi
"$PY" validate_run.py "$config" "$out" | tee "$out/validation.txt"
