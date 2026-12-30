#!/usr/bin/env bash
# The downstream RL experiments of the paper as calls of scripts/run_rl_suite.sh.
# Shared protocol: DrQ-v2, 250k frames, seeds 100 / 200 / 300, evaluation every 10k frames over 10 episodes.
#
# Usage:  bash scripts/run_paper_experiments.sh <experiment>
#         DRY_RUN=1 bash scripts/run_paper_experiments.sh <experiment>   # print the train.py commands only
#
# Experiments reported in the paper:
#   main                  TimeRewarder, prm_unif and prm_diff_va on stick-push, plate-slide and door-open
#                         (door-open with the 2-subtask v2 PRM; the prm_diff_va runs are written to prm_diff/)
#                                                         Table 1 (TimeRewarder; prm_unif on stick-push, plate-slide), Table 2
#   prm_diff_stick_push   prm_diff on stick-push                                       Tables 1, 2, 9
#   prm_diff_plate_slide  prm_diff on plate-slide                                      Table 1
#   door_open_3stage      prm_diff and prm_unif with the 3-subtask door-open PRM        Table 1
#   sparse_only           success bonus only (prm_reward_scale=0) on all three tasks    Tables 2, 8
#   gphi_negatives        prm_diff on stick-push with g_phi retrained with / without
#                         the 20 scripted negatives                                    Table 9
# Additional runs (RESULTS.md, Appendix A):
#   plate_slide_prm_diff_sm05   prm_diff on plate-slide with the state machine at EMA 0.5 / fwd 2
#   door_open_3stage_sm07       3-subtask door-open prm_diff with EMA 0.7 / fwd 1
#   door_open_2stage_sm05       2-subtask door-open prm_diff_va with EMA 0.5 / fwd 2 (seed 100)
#   door_open_2stage_prm_v1     2-subtask door-open with the PRM v1 checkpoints (seed 100)
#   stick_push_duration_weights stick-push with duration-proportional stage weights
#
# Checkpoints (see README.md, "Data and checkpoints"):
#   PRM_CKPT_DIR [<repo>/prm_ckpt]   v2 g_phi / f_theta files of scripts/train_prm_v2.sh and the derived files below
#   TR_CKPT_DIR  [<repo>/models/ckpt] released TimeRewarder checkpoints <task>_20bins.pth
# Every other variable of scripts/run_rl_suite.sh (GPUS, JOBS_PER_GPU, SEEDS, EXP_ROOT, ...) is passed through.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"; REPO="$(cd "$HERE/.." && pwd)"
CK="${PRM_CKPT_DIR:-$REPO/prm_ckpt}"
export PRM_CKPT_DIR="$CK"
USER_SEEDS="${SEEDS:-}"
export SEEDS="${USER_SEEDS:-100 200 300}"
EXP="${1:-}"
export EXP_ROOT="${EXP_ROOT:-runs/$EXP}"
SM05="prm_ema_alpha=0.5 prm_fwd_frames=2"
V1W_STICK="$CK/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark_v1w.pt"
suite() { exec bash "$HERE/run_rl_suite.sh"; }
case "$EXP" in
  main)
    export TASKS="stick_push plate_slide door_open" METHODS="timerewarder prm_unif prm_diff"; suite ;;
  prm_diff_stick_push)
    export TASKS=stick_push METHODS=prm_diff PRM_FTHETA="$V1W_STICK"; suite ;;
  prm_diff_plate_slide)
    export TASKS=plate_slide METHODS=prm_diff PRM_FTHETA="$CK/plate-slide-v2_ftheta_with_negproj_gphi_ztk_Lstark_v1w.pt"; suite ;;
  plate_slide_prm_diff_sm05)
    export TASKS=plate_slide METHODS=prm_diff PRM_FTHETA="$CK/plate-slide-v2_ftheta_with_negproj_gphi_ztk_Lstark_v1w.pt"
    export EXTRA_OVERRIDES="$SM05 ${EXTRA_OVERRIDES:-}"; suite ;;
  door_open_3stage|door_open_3stage_sm07)
    export TASKS=door_open METHODS="${METHODS:-prm_diff prm_unif}"
    export PRM_GPHI="$CK/door-open-v2-3stage_gphi_ztk.pt" PRM_FTHETA="$CK/door-open-v2-3stage_ftheta_v2arch_v1w_dist.pt"
    if [[ "$EXP" == door_open_3stage ]]; then export EXTRA_OVERRIDES="$SM05 ${EXTRA_OVERRIDES:-}"
    else export METHODS=prm_diff; fi
    suite ;;
  sparse_only)
    export TASKS="stick_push plate_slide door_open" METHODS=prm_diff
    export EXTRA_OVERRIDES="prm_reward_scale=0.0 ${EXTRA_OVERRIDES:-}"; suite ;;
  gphi_negatives)
    # Two arms that differ only in g_phi (prm/ablate_gphi_aug_v2.py --configs sub0_20 noneg, its sub0_20 output
    # copied to stick-push-v2_gphi_sub0_20cpu_ztk.pt; see README.md); f_theta as prm_diff.
    EXP_ROOT="$EXP_ROOT/with_negatives" bash "$0" gphi_negatives_with
    EXP_ROOT="$EXP_ROOT/without_negatives" bash "$0" gphi_negatives_without ;;
  gphi_negatives_with)
    export TASKS=stick_push METHODS=prm_diff PRM_GPHI="$CK/stick-push-v2_gphi_sub0_20cpu_ztk.pt" PRM_FTHETA="$V1W_STICK"; suite ;;
  gphi_negatives_without)
    export TASKS=stick_push METHODS=prm_diff PRM_GPHI="$CK/stick-push-v2_gphi_noneg_ztk.pt" PRM_FTHETA="$V1W_STICK"; suite ;;
  door_open_2stage_sm05)
    export TASKS=door_open METHODS=prm_diff SEEDS="${USER_SEEDS:-100}" EXTRA_OVERRIDES="$SM05 ${EXTRA_OVERRIDES:-}"; suite ;;
  door_open_2stage_prm_v1)
    export TASKS=door_open METHODS=prm_diff SEEDS="${USER_SEEDS:-100}"
    export PRM_GPHI="$CK/door-open-v2_gphi_aug.pt" PRM_FTHETA="$CK/door-open-v2_ftheta_with_negproj.pt"; suite ;;
  stick_push_duration_weights)
    export TASKS=stick_push METHODS=prm_diff PRM_FTHETA="$CK/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark_durw.pt"; suite ;;
  *)
    sed -n '2,28p' "$0"; exit 2 ;;
esac
