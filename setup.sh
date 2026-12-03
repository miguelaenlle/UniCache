#!/usr/bin/env bash
# Build the simulator: AISim v0.14.0 plus the KV eviction hook, in aisim/.
# Needs git, uv, a Rust toolchain (cargo) and a C compiler. Takes about 5 minutes.
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -d aisim/.git ]; then
  git clone --depth 1 --branch v0.14.0 https://github.com/ai-dynamo/aisim aisim
  git -C aisim switch -c kv-evict-hook
  git -C aisim -c user.name=kv-sim2real -c user.email=kv-sim2real@localhost am ../aisim-kv-evict-hook.patch
fi

# Put the system tools first: a `strip` from conda earlier in PATH produced a
# library that macOS refused to load. Stripping is turned off as well.
PATH="/usr/bin:/bin:/usr/sbin:/opt/homebrew/bin:$PATH" CARGO_PROFILE_RELEASE_STRIP=false \
  uv sync --project aisim/python/aisim --python 3.12 --frozen --reinstall-package aisim

aisim/python/aisim/.venv/bin/python -c "import aisim._runtime as r; assert hasattr(r, 'set_kv_eviction_hook'); print('simulator ready, hook present')"
