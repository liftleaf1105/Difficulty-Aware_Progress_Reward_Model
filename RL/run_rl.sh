#!/bin/bash
# Single-task downstream RL (rl_agent + timerewarder) from a trained TimeRewarder checkpoint.
# Usage: bash run_rl.sh <metaworld_task> [hydra overrides...]   e.g. drawer_open
# Reads only env vars (no expert data needed): BIN_NUM/TEXT_INPUT/DIFF_REP/TAG/SEED/GPU/CONDA_ENV.
set -euo pipefail
cd "$(dirname "$0")"
export MUJOCO_GL=egl

REPO_ROOT="$(cd .. && pwd)"

MW_TASK="${1:?Usage: $0 <metaworld_task> [hydra overrides...]  e.g. drawer_open}"
shift

# Defaults (intentionally NOT sourcing paths.defaults.sh: RL needs no expert demo root).
BIN_NUM="${BIN_NUM:-20}"
TEXT_INPUT="${TEXT_INPUT:-0}"
USE_TEXT=$([ "$TEXT_INPUT" = "1" ] && echo 1 || echo 0)
DIFF_REP="${DIFF_REP:-0}"
TAG="${TAG:-}"
SEED="${SEED:-1}"
GPU="${GPU:-0}"
CONDA_ENV="${CONDA_ENV:-timerewarder}"

# Resolve task id + checkpoint path from the same naming train.sh exports to.
read -r SHORT TASK_ID CKPT < <(python3 -c "
import sys; sys.path.insert(0, '$REPO_ROOT')
from models.repo_paths import mw_task_to_id, mw_task_short, timerewarder_ckpt_path
tid = mw_task_to_id('$MW_TASK'); short = mw_task_short('$MW_TASK')
print(short, tid, timerewarder_ckpt_path(tid, bin_num=$BIN_NUM, use_text=bool($USE_TEXT),
                                  diff_representation=bool($DIFF_REP), tag='$TAG' or None))
")

if [[ ! -f "$CKPT" ]]; then
  echo "Missing TimeRewarder checkpoint: $CKPT" >&2
  echo "Train it first:  (cd ../training && bash train.sh $TASK_ID)" >&2
  exit 1
fi

DIFF_FLAG=false
[[ "$DIFF_REP" == "1" ]] && DIFF_FLAG=true

echo "RL: $MW_TASK ($TASK_ID)  seed=$SEED  gpu=$GPU"
echo "ckpt: $CKPT"

CUDA_VISIBLE_DEVICES="$GPU" conda run -n "$CONDA_ENV" --no-capture-output python train.py \
  agent=rl_agent suite=metaworld suite/metaworld_task="$SHORT" obs_type=pixels \
  seed="$SEED" adaptive_discount=false \
  cost_encoder=timerewarder cost_encoder_ckpt="$CKPT" \
  timerewarder_bin_num="$BIN_NUM" timerewarder_diff_representation="$DIFF_FLAG" \
  timerewarder_mit_layers=1 timerewarder_parse_ckpt_hints=true \
  suite.num_train_frames=200000 suite.num_seed_frames=200 \
  "$@"
