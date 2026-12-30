#!/bin/bash
# Train TimeRewarder on one MetaWorld task's expert videos, then export the
# checkpoint to models/ckpt/.
#
# Usage:   bash train.sh <metaworld-task> [extra yacs KEY VALUE opts...]
# Example: bash train.sh drawer-open-v2
#          bash train.sh drawer-open-v2 MODEL.IMPLICIT_NEGATIVE False   # an ablation
#
# Defaults (override via env): NGPU=8 EPOCHS=100 BIN_NUM=20 TEXT_INPUT=0 DIFF_REP=0
# Set TAG=<name> to suffix the checkpoint (to keep an extra ablation separate).
set -euo pipefail
cd "$(dirname "$0")"
# Defaults (override via env before calling).
: "${DEMO_ROOT:?Set DEMO_ROOT to the expert demo root (see README)}"
: "${CONDA_ENV:=timerewarder}"
: "${NGPU:=8}"
: "${EPOCHS:=100}"
: "${BIN_NUM:=20}"
: "${TEXT_INPUT:=0}"
: "${DIFF_REP:=0}"
: "${TAG:=}"
REPO_ROOT="$(cd .. && pwd)"
export PYTHONPATH="$(pwd):${PYTHONPATH:-}"

TASK="${1:?Usage: $0 <metaworld-task>  e.g. drawer-open-v2}"; shift
TASK="$(PYTHONPATH="$REPO_ROOT" python3 -c "from models.repo_paths import mw_task_to_id; print(mw_task_to_id('$TASK'))")"
DATA_DIR="$DEMO_ROOT/$TASK"
[[ -f "$DATA_DIR/label.txt" ]] || { echo "Missing $DATA_DIR/label.txt (DEMO_ROOT=$DEMO_ROOT)" >&2; exit 1; }

# Vision-only by default; TEXT_INPUT=1 trains the text-conditioned variant.
if [[ "$TEXT_INPUT" == "1" ]]; then
  USE_TEXT=True; TEXT_TAG="text_"
  [[ -f "$DATA_DIR/text.csv" ]] || { echo "Missing $DATA_DIR/text.csv (needed for TEXT_INPUT=1)" >&2; exit 1; }
else
  USE_TEXT=False; TEXT_TAG=""
fi
[[ "$DIFF_REP" == "1" ]] && DIFF=True || DIFF=False
OUTPUT="${OUTPUT:-$REPO_ROOT/training_output/${TASK}_${TEXT_TAG}${EPOCHS}ep${TAG:+_$TAG}}"
mkdir -p "$OUTPUT"

echo "Task: $TASK | output: $OUTPUT | GPUs: $NGPU | bins: $BIN_NUM | text_input: $TEXT_INPUT | diff_rep: $DIFF_REP"

# Most settings come from configs/metaworld.yaml + config defaults; we only set the
# per-task data paths and the few knobs above. Extra ablation opts are appended verbatim.
OPTS=(
  DATA.ROOT "$DATA_DIR/videos"
  DATA.TRAIN_FILE "$DATA_DIR/label.txt"
  DATA.VAL_FILE "$DATA_DIR/label_val.txt"
  MODEL.BIN_NUM "$BIN_NUM"
  MODEL.USE_TEXT "$USE_TEXT"
  MODEL.DIFF_REPRESENTATION "$DIFF"
  TRAIN.EPOCHS "$EPOCHS"
)
[[ "$USE_TEXT" == "True" ]] && OPTS+=(DATA.LABEL_LIST "$DATA_DIR/text.csv")
OPTS+=("$@")

rc=0
conda run -n "$CONDA_ENV" --no-capture-output torchrun \
  --nproc_per_node="$NGPU" --master_port="${MASTER_PORT:-29501}" \
  main.py -cfg configs/metaworld.yaml --output "$OUTPUT" --opts "${OPTS[@]}" || rc=$?

# torchrun can exit non-zero during DDP teardown even after a successful run,
# so treat "a checkpoint was written" as the real success signal.
if ! ls "$OUTPUT"/best.pth "$OUTPUT"/ckpt_epoch_*.pth >/dev/null 2>&1; then
  echo "Training produced no checkpoint under $OUTPUT (rc=$rc)" >&2
  exit "$((rc == 0 ? 1 : rc))"
fi

EXPORT=(--task "$TASK" --train-out "$OUTPUT" --bin-num "$BIN_NUM" --epochs "$EPOCHS")
[[ "$TEXT_INPUT" == "1" ]] && EXPORT+=(--text)
[[ "$DIFF_REP" == "1" ]] && EXPORT+=(--diff-representation)
[[ -n "$TAG" ]] && EXPORT+=(--tag "$TAG")
python3 "$(dirname "$0")/export_ckpt.py" "${EXPORT[@]}"
echo "Done: trained + exported $TASK"
