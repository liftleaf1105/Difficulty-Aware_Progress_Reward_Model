#!/usr/bin/env bash
# Pure-offline PRM training for door-open-v2 (no RL run or existing weights needed).
#   -> prm_ckpt/door-open-v2_ftheta_with_negproj.pt, prm_ckpt/door-open-v2_gphi_aug.pt
# Usage: bash scripts/train_prm_v1_door_open.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$ROOT"

"$PY" -u prm/generate_door_open_data.py                       # -> prm_data/door-open-v2_{train,val}.npz (v1)
"$PY" -u prm/train_ftheta.py --task_name door-open-v2 --include_neg_proj \
    --ckpt_path prm_ckpt/door-open-v2_ftheta_with_negproj.pt   # f_theta on v1 data (as originally trained)
"$PY" -u prm/augment_and_retrain_door_open_gphi.py            # + neg_low_near_door -> door-open-v2_gphi_aug.pt
echo "[done] door-open-v2 PRM: $ROOT/prm_ckpt/door-open-v2_{gphi_aug,ftheta_with_negproj}.pt"
