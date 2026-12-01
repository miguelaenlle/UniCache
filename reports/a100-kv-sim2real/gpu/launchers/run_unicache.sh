#!/usr/bin/env bash
set -euo pipefail
cd "${UNICACHE_GPU_REPO:?Set the GPU checkout path}"
export PY=${UNICACHE_GPU_PYTHON:?Set the GPU virtualenv Python}
export CUDA_VISIBLE_DEVICES=7 BLOCK_SIZE=16 BLOCKS=4096
export CONFIG_OVERRIDE="$PWD/t2-rate025-validation/eval.server.yaml"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
queue="$PWD/results/t2-rate025-unicache-3"
mkdir "$queue"
exec > "$queue/queue.log" 2>&1
printf 'started %s\n' "$(date -Is)" > "$queue/status.txt"
sha256sum "$CONFIG_OVERRIDE" t2-rate025-validation/unicache-preregistration.json run_pilot_t2.sh > "$queue/input-sha256.txt"
nvidia-smi --query-gpu=timestamp,index,uuid,memory.used,memory.free,utilization.gpu --format=csv -l 10 > "$queue/gpu-monitor.csv" &
monitor=$!
trap 'rc=$?; kill "$monitor" 2>/dev/null || true; printf "exit=%s %s\n" "$rc" "$(date -Is)" >> "$queue/status.txt"' EXIT
bash run_pilot_t2.sh gpu eval UniCache gpu-t2-rate025-unicache-2
printf 'validated UniCache %s\n' "$(date -Is)" >> "$queue/status.txt"
