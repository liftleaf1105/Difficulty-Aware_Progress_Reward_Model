#!/usr/bin/env bash
# Shared settings for scripts/*.sh. Source it; do not run it.
#   PY   Python interpreter (default: python3 of the active environment)
#   GPU  CUDA device index (default 0)
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PY:-python3}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export CUDA_VISIBLE_DEVICES="${GPU:-${CUDA_VISIBLE_DEVICES:-0}}"

need_file() {
  if [[ ! -f "$1" ]]; then
    echo "[error] missing $1" >&2
    [[ -n "${2:-}" ]] && echo "        -> $2" >&2
    return 1
  fi
}
