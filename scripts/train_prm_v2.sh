#!/usr/bin/env bash
set -euo pipefail

# v2 PRM (pointer-supervised g_phi + scheduled-anchor f_theta) for plate-slide, door-open and stick-push.
# Run with: bash scripts/train_prm_v2.sh
# Note: the door-open step re-renders the neg_low_near_door negatives and merges them into
# prm_data/door-open-v2_{train,val}.npz (the original splits are kept as *_v1.npz). To reuse existing augmented
# splits, run prm/augment_and_retrain_door_open_gphi_v2.py --skip_data instead of that step.
# Override the Python interpreter with: PYTHON=/path/to/python bash ...
PYTHON="${PYTHON:-python}"

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
ROOT_DIR="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

mkdir -p prm_data prm_ckpt

ensure_splits() {
  task_name="$1"
  generator="$2"
  train_file="prm_data/${task_name}_train.npz"
  val_file="prm_data/${task_name}_val.npz"

  if [ -f "$train_file" ] && [ -f "$val_file" ]; then
    echo "Using existing ${task_name} train/validation splits."
  elif [ -e "$train_file" ] || [ -e "$val_file" ]; then
    echo "Error: incomplete ${task_name} splits; refusing to overwrite existing data." >&2
    return 1
  else
    echo "Generating ${task_name} train/validation splits."
    "$PYTHON" "$generator"
  fi
}

echo "=== plate-slide-v2: g_phi then f_theta ==="
ensure_splits plate-slide-v2 prm/generate_plate_slide_data.py
"$PYTHON" prm/train_gphi_v2_miss_gate_v2.py
"$PYTHON" prm/train_ftheta_v2.py \
  --task_name plate-slide-v2 \
  --use_v2_data \
  --include_neg_proj \
  --ckpt_path prm_ckpt/plate-slide-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \
  --gphi_ckpt prm_ckpt/plate-slide-v2_gphi_ztk.pt \
  --use_pointer_anchors \
  --midpoint_bins \
  --scheduled_sampling \
  --rewind_prob 0.5 \
  --sm_allow_done_regression

echo "=== door-open-v2: g_phi then f_theta ==="
ensure_splits door-open-v2 prm/generate_door_open_data.py
"$PYTHON" prm/augment_and_retrain_door_open_gphi_v2.py
"$PYTHON" prm/train_ftheta_v2.py \
  --task_name door-open-v2 \
  --include_neg_proj \
  --ckpt_path prm_ckpt/door-open-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \
  --gphi_ckpt prm_ckpt/door-open-v2_gphi_aug_ztk.pt \
  --use_pointer_anchors \
  --midpoint_bins \
  --scheduled_sampling \
  --rewind_prob 0.5

echo "=== stick-push-v2: g_phi then f_theta ==="
ensure_splits stick-push-v2 prm/generate_stick_push_data.py
if [ -f prm_data/stick-push-v2_offline_aug.npz ]; then
  "$PYTHON" prm/augment_and_retrain_gphi_v2.py --skip_eval --reuse_aug
else
  "$PYTHON" prm/augment_and_retrain_gphi_v2.py --skip_eval
fi
"$PYTHON" prm/ablate_gphi_aug_v2.py --skip_eval --configs sub0_20
"$PYTHON" prm/train_ftheta_v2.py \
  --task_name stick-push-v2 \
  --include_neg_proj \
  --ckpt_path prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \
  --gphi_ckpt prm_ckpt/stick-push-v2_gphi_sub0_20_ztk.pt \
  --use_pointer_anchors \
  --midpoint_bins \
  --scheduled_sampling \
  --rewind_prob 0.5 \
  --sm_ema 0.5 --sm_fwd 2 --sm_bwd 2 --sm_fwd_done 3

echo "All three v2 g_phi and f_theta training workflows completed."
