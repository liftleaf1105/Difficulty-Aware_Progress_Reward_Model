#!/usr/bin/env bash
# Pure-offline PRM training for stick-push-v2 (no RL run or existing weights needed).
#   -> prm_ckpt/stick-push-v2_ftheta_with_negproj.pt, prm_ckpt/stick-push-v2_gphi_sub0_20.pt (RL g_phi)
# Usage: bash scripts/train_prm_v1_stick_push.sh
set -euo pipefail
source "$(dirname "$0")/common.sh"
cd "$ROOT"

"$PY" -u prm/generate_stick_push_data.py --splits train val   # -> prm_data/stick-push-v2_{train,val}.npz
"$PY" -u prm/screen_stick_push_weights.py                     # prints difficulty weights (0.3774/0.4101/0.2125)
"$PY" -u prm/train_ftheta.py --task_name stick-push-v2 --include_neg_proj \
    --ckpt_path prm_ckpt/stick-push-v2_ftheta_with_negproj.pt
"$PY" -u prm/augment_and_retrain_gphi.py --skip_eval          # -> prm_data/stick-push-v2_offline_aug.npz, gphi_aug.pt
"$PY" -u prm/ablate_gphi_aug.py --skip_eval --configs sub0_20 # -> prm_ckpt/stick-push-v2_gphi_sub0_20.pt
echo "[done] stick-push-v2 PRM: $ROOT/prm_ckpt/stick-push-v2_{gphi_sub0_20,ftheta_with_negproj}.pt"
