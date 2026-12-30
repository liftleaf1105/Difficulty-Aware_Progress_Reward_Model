#!/usr/bin/env bash
# Short end-to-end check of the RL pipeline: one DrQ-v2 run of 600 frames with one evaluation episode,
# launched through scripts/run_rl_suite.sh exactly like the paper's runs. It checks that the environment,
# rendering, reward model and logging work; its numbers are meaningless.
#
# Usage:  bash scripts/smoke_test.sh                         # TimeRewarder on stick-push, GPU 0
#         DEVICE=cpu MUJOCO_GL=osmesa bash scripts/smoke_test.sh   # no GPU (CPU rendering through OSMesa)
#         METHOD=prm_diff bash scripts/smoke_test.sh         # needs the v2 PRM checkpoints in prm_ckpt/
#
# Env vars (defaults in brackets):
#   TASK [stick_push]   METHOD [timerewarder]   DEVICE [cuda]   EXP_ROOT [runs/smoke_test]
# The run directory is removed first, so the test always starts from scratch.
set -euo pipefail
source "$(dirname "$0")/common.sh"   # ROOT

TASK="${TASK:-stick_push}"
METHOD="${METHOD:-timerewarder}"
DEVICE="${DEVICE:-cuda}"
EXP_ROOT="${EXP_ROOT:-runs/smoke_test}"
[[ "$EXP_ROOT" = /* ]] || EXP_ROOT="$ROOT/$EXP_ROOT"
DIR="$EXP_ROOT/$TASK/$METHOD/seed_1"
rm -rf "$DIR"

TASKS="$TASK" METHODS="$METHOD" SEEDS=1 EXP_ROOT="$EXP_ROOT" \
NUM_FRAMES=600 EVAL_EVERY_FRAMES=500 NUM_EVAL_EPISODES=1 SNAPSHOT_EVERY_FRAMES=500 PLOT=0 RESUME=0 \
EXTRA_OVERRIDES="device=$DEVICE" \
  bash "$ROOT/scripts/run_rl_suite.sh"

if grep -q "Traceback" "$DIR/run.log" 2>/dev/null; then
  echo "[smoke] FAILED: traceback in $DIR/run.log" >&2; exit 1
fi
frame=$(awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="frame") c=i; next} c&&$c+0>m{m=$c+0} END{print m+0}' "$DIR/eval.csv" 2>/dev/null || echo 0)
if (( frame < 600 )); then
  echo "[smoke] FAILED: eval.csv reached frame $frame (< 600); see $DIR/run.log" >&2; exit 1
fi
echo "[smoke] OK: $TASK/$METHOD reached frame $frame; outputs in $DIR"
