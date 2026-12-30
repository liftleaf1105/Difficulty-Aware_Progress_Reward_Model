#!/usr/bin/env bash
# PRM v1 study on stick-push (RESULTS.md, Appendix B): TimeRewarder vs the v1 PRM with difficulty or uniform stage
# weights, 250k frames, seeds 3 / 4 / 5. Runs RL_prm_v1/train.py, whose PRM goes through the reward-model
# interface (RL_prm_v1/reward_models, config RL_prm_v1/cfgs/reward_model/difficulty_prm.yaml).
#   Track A: dense reward + success bonus     arms tr_suc, prm_diff_suc, prm_unif_suc, sparse_suc
#   Track B: dense reward only                arms tr_nosuc, prm_diff_nosuc, prm_unif_nosuc
#
# Usage:  bash scripts/run_prm_v1_study.sh [arm ...]          (default: all seven arms)
# Env:    SEEDS [3 4 5]  EXP_ROOT [<repo>/runs/prm_v1_study]  GPU [0]  PY [python3]  DRY_RUN [0]
#         EXTRA_OVERRIDES ['']  extra Hydra overrides, e.g. reward_model.model.gphi_sha256=<sha> and
#                         reward_model.model.ftheta_sha256=<sha> for retrained PRM v1 checkpoints
# Checkpoints: models/ckpt/stick_push_20bins.pth (TimeRewarder) and, for the PRM arms,
#   models/ckpt/prm/stick-push-v2_gphi_sub0_20.pt and models/ckpt/prm/stick-push-v2_ftheta_with_negproj.pt
#   (from scripts/train_prm_v1_stick_push.sh). difficulty_prm.yaml pins their sha256 and refuses other files.
set -euo pipefail
source "$(dirname "$0")/common.sh"
SEEDS="${SEEDS:-3 4 5}"
EXP_ROOT="${EXP_ROOT:-runs/prm_v1_study}"; [[ "$EXP_ROOT" = /* ]] || EXP_ROOT="$ROOT/$EXP_ROOT"
ARMS=("$@"); [[ ${#ARMS[@]} -eq 0 ]] && ARMS=(tr_suc tr_nosuc prm_diff_suc prm_diff_nosuc prm_unif_suc prm_unif_nosuc sparse_suc)
TR_CKPT="$ROOT/models/ckpt/stick_push_20bins.pth"
PRM="reward_model=difficulty_prm +suite.task_make_fn.large_interpolation=cubic"
for seed in $SEEDS; do
  for arm in "${ARMS[@]}"; do
    case "$arm" in
      tr_suc)         EXTRA="" ;;
      tr_nosuc)       EXTRA="suc_signal=false" ;;
      prm_diff_suc)   EXTRA="$PRM" ;;
      prm_diff_nosuc) EXTRA="$PRM suc_signal=false" ;;
      prm_unif_suc)   EXTRA="$PRM reward_model.model.uniform_weights=true" ;;
      prm_unif_nosuc) EXTRA="$PRM suc_signal=false reward_model.model.uniform_weights=true" ;;
      sparse_suc)     EXTRA="$PRM reward_model.model.reward_scale=0.0" ;;
      *) echo "[error] unknown arm '$arm'" >&2; exit 2 ;;
    esac
    dir="$EXP_ROOT/${arm}/seed_${seed}"
    # cost_encoder=timerewarder is the TimeRewarder reward; with reward_model=... the PRM replaces it.
    cmd="$PY -u train.py agent=rl_agent suite=metaworld suite/metaworld_task=stick_push obs_type=pixels seed=$seed \
adaptive_discount=false cost_encoder=timerewarder cost_encoder_ckpt=$TR_CKPT timerewarder_bin_num=20 \
timerewarder_diff_representation=false timerewarder_mit_layers=1 timerewarder_parse_ckpt_hints=true \
suite.num_train_frames=250000 suite.num_seed_frames=200 suite.eval_every_frames=10000 suite.num_eval_episodes=10 \
replay_buffer_num_workers=4 tag=prm_v1_${arm} save_video=false save_train_video=true use_tb=true save_model=true \
$EXTRA ${EXTRA_OVERRIDES:-} hydra.run.dir=$dir"
    if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "(cd $ROOT/RL_prm_v1 && $cmd)"; continue; fi
    need_file "$TR_CKPT" "huggingface-cli download CowAndSheep/timerewarder --local-dir models/ckpt"
    mkdir -p "$dir"
    echo "[$(date '+%F %T')] START $arm seed=$seed -> $dir"
    # shellcheck disable=SC2086
    (cd "$ROOT/RL_prm_v1" && $cmd) >> "$dir/run.log" 2>&1 || echo "[$(date '+%F %T')] FAIL $arm seed=$seed (see $dir/run.log)" >&2
  done
done
