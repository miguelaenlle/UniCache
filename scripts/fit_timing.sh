#!/usr/bin/env bash
# Rebuild the timing models v1..v4 from the GH200 measurements in data/gpu.
# The frozen model used for results is models/gh200-qwen3-32b-fp8-v4.json; this
# script writes to models/rebuild/ and prints each version's held-out error.
#   v1  async-mode grid, pass times read naively            (job 3720745)
#   v2  one-pass-at-a-time grid                             (job 3720817)
#   v3  v2 + 200 randomized mixed cases                     (job 3720927)
#   v4  v3 data minus hidden CPU time 1.05 + 0.017*requests ms per pass
set -euo pipefail
cd "$(dirname "$0")/.."
PY=aisim/python/aisim/.venv/bin/python
OUT=models/rebuild
mkdir -p "$OUT"
conv() {  # conv <job dir> <name> [extra converter flags]
  $PY scripts/steplog_to_fpm.py --steplog "data/gpu/$1/steplog.jsonl.gz" --cases "data/gpu/$1/cases.jsonl" \
      --out-dir "runs/fit-rebuild/$2" "${@:3}"
}
train() {  # train <version> <name>...
  local version=$1; shift
  local fit=() held=()
  for name in "$@"; do fit+=("runs/fit-rebuild/$name/fpm-fit.jsonl"); held+=("runs/fit-rebuild/$name/fpm-heldout.jsonl"); done
  echo "== $version"
  $PY -m aisim_core.sdk.fpm_learned train --fpm "${fit[@]}" --holdout-fpm "${held[@]}" --holdout-frac 0 \
      --worker-type aggregated --out "$OUT/gh200-qwen3-32b-fp8-$version.json" 2>&1 | sed -n '/random holdout/,$p' | tail -n +2
}
conv sweep-3720745 v1 --naive-async
train v1 v1
conv sweep-3720817 v2
train v2 v2
conv sweep-3720927 v3mix
train v3 v2 v3mix
conv sweep-3720817 v2h --hidden-host-ms 1.05,0.017
conv sweep-3720927 v3mixh --hidden-host-ms 1.05,0.017
train v4 v2h v3mixh
