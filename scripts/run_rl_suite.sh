#!/usr/bin/env bash
# Batch runner for the downstream RL experiments: TASKS x METHODS x SEEDS DrQ-v2 runs into a fixed directory
# tree. Every RL run reported in the paper was launched through this script (scripts/run_paper_experiments.sh
# sets the per-experiment variables).
#
#   ${EXP_ROOT}/<task>/<method>/seed_<seed>/   (Hydra hydra.run.dir; eval.csv, eval_stages.csv,
#                                               train_proxy.csv, snapshot.pt, snapshot_best.pt, run.log)
#   ${EXP_ROOT}/reports/                       (refreshed by prm/plot_rl_suite.py after every run)
#   ${EXP_ROOT}/suite_status.log               (one line per started / skipped / finished run)
#
# Usage:  bash scripts/run_rl_suite.sh
#         GPUS=0,1 JOBS_PER_GPU=2 nohup bash scripts/run_rl_suite.sh > suite.log 2>&1 &
#
# Env vars (defaults in brackets):
#   TASKS         [plate_slide door_open stick_push]   space- or comma-separated
#   METHODS       [prm_diff prm_unif timerewarder]
#   SEEDS         [100 200 300]
#   NUM_FRAMES    [250000]
#   EVAL_EVERY_FRAMES [10000]   SNAPSHOT_EVERY_FRAMES [50000]   NUM_EVAL_EPISODES [10]
#   GPUS          [0]           e.g. 0,1
#   JOBS_PER_GPU  [1]           concurrent runs per GPU
#   EXP_ROOT      [<repo>/runs]        (relative paths are taken from the repo root)
#   PRM_CKPT_DIR  [<repo>/prm_ckpt]    v2 g_phi / f_theta weights (file names as written by scripts/train_prm_v2.sh)
#   PRM_GPHI / PRM_FTHETA ['']      explicit g_phi / f_theta files instead of the per-task defaults (one task only).
#                 Method prm_diff uses the stage weights stored in the f_theta file: the default v2 file
#                 carries the reference-normalized weights (prm_diff_va in the paper); a file from
#                 prm/make_v1w_ckpt.py carries the D*log(1+L/D) weights (prm_diff in the paper).
#   TR_CKPT_DIR   [<repo>/models/ckpt] TimeRewarder <task>_20bins.pth
#   RESUME        [auto]  auto: an unfinished run with snapshot.pt resumes from it (replay buffer
#                         is rebuilt from the leftover buffer/*.npz); otherwise it is moved to
#                         <dir>.stale_<time> and restarted.  0: always move aside and restart.
#   PLOT          [1]     refresh reports after every run (0 = only at the end)
#   DRY_RUN       [0]     1: print the commands only
#   EXTRA_OVERRIDES ['']  extra Hydra overrides appended to every run
#   PY            [python3]
set -uo pipefail
source "$(dirname "$0")/common.sh"   # ROOT, PY, MUJOCO_GL

split() { echo "${1//,/ }"; }
TASKS=( $(split "${TASKS:-plate_slide door_open stick_push}") )
METHODS=( $(split "${METHODS:-prm_diff prm_unif timerewarder}") )
SEEDS=( $(split "${SEEDS:-100 200 300}") )
GPU_LIST=( $(split "${GPUS:-0}") )
NUM_FRAMES="${NUM_FRAMES:-250000}"
EVAL_EVERY_FRAMES="${EVAL_EVERY_FRAMES:-10000}"
SNAPSHOT_EVERY_FRAMES="${SNAPSHOT_EVERY_FRAMES:-50000}"
NUM_EVAL_EPISODES="${NUM_EVAL_EPISODES:-10}"
JOBS_PER_GPU="${JOBS_PER_GPU:-1}"
RESUME="${RESUME:-auto}"
PLOT="${PLOT:-1}"
DRY_RUN="${DRY_RUN:-0}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
EXP_ROOT="${EXP_ROOT:-runs}"
[[ "$EXP_ROOT" = /* ]] || EXP_ROOT="$ROOT/$EXP_ROOT"
PRM_CKPT_DIR="${PRM_CKPT_DIR:-$ROOT/prm_ckpt}"
TR_CKPT_DIR="${TR_CKPT_DIR:-$ROOT/models/ckpt}"
PRM_GPHI="${PRM_GPHI:-}"; PRM_FTHETA="${PRM_FTHETA:-}"
if [[ -n "$PRM_GPHI$PRM_FTHETA" ]]; then
  (( ${#TASKS[@]} == 1 )) || { echo "[error] PRM_GPHI / PRM_FTHETA need exactly one task in TASKS" >&2; exit 1; }
  # train.py runs from RL/, so the paths must be absolute
  [[ -z "$PRM_GPHI" ]] || PRM_GPHI="$(realpath -m "$PRM_GPHI")"
  [[ -z "$PRM_FTHETA" ]] || PRM_FTHETA="$(realpath -m "$PRM_FTHETA")"
fi
LOCK_DIR="$EXP_ROOT/.locks"
STATUS="$EXP_ROOT/suite_status.log"
mkdir -p "$LOCK_DIR"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$STATUS"; }

# ---- per-task weights + v2 state machine ------------------------------------------------------
# v2 weight names follow scripts/train_prm_v2.sh; SM params match the f_theta v2 training.
task_args() {  # sets MW GPHI FTHETA SM TR_CKPT
  case "$1" in
    plate_slide) MW=plate-slide-v2; GPHI=plate-slide-v2_gphi_ztk.pt
      SM="prm_ema_alpha=0.7 prm_fwd_frames=1 prm_bwd_frames=2 prm_fwd_done_frames=3 prm_allow_done_regression=true" ;;
    door_open)   MW=door-open-v2;   GPHI=door-open-v2_gphi_aug_ztk.pt
      SM="prm_ema_alpha=0.7 prm_fwd_frames=1 prm_bwd_frames=2 prm_fwd_done_frames=3 prm_allow_done_regression=false" ;;
    stick_push)  MW=stick-push-v2;  GPHI=stick-push-v2_gphi_sub0_20_ztk.pt
      SM="prm_ema_alpha=0.5 prm_fwd_frames=2 prm_bwd_frames=2 prm_fwd_done_frames=3 prm_allow_done_regression=false" ;;
    *) echo "[error] unknown task '$1' (plate_slide | door_open | stick_push)" >&2; return 1 ;;
  esac
  GPHI="${PRM_GPHI:-$PRM_CKPT_DIR/$GPHI}"
  FTHETA="${PRM_FTHETA:-$PRM_CKPT_DIR/${MW}_ftheta_with_negproj_gphi_ztk_Lstark.pt}"
  TR_CKPT="$TR_CKPT_DIR/${1}_20bins.pth"
}

method_args() {  # $1 task $2 method -> ARGS
  task_args "$1" || return 1
  case "$2" in
    prm_diff|prm_unif)
      local unif=false; [[ "$2" == prm_unif ]] && unif=true
      need_file "$GPHI" || return 1; need_file "$FTHETA" || return 1
      ARGS="agent.auto_rew_scale=false cost_encoder=difficulty_prm prm_rewarder_module=rl_rewarder_v2 \
suc_signal=true prm_gamma_pbrs=1.0 prm_reward_scale=1.0 prm_uniform_weights=$unif prm_p_ema_alpha=1.0 \
$SM prm_gphi_ckpt=$GPHI prm_ftheta_ckpt=$FTHETA save_prm_hud_video=true" ;;
    timerewarder)
      # TimeRewarder with suc_signal=true: identical success bonus to PRM
      # (suc_signal_scale=10, suc_scale_calib_episodes=100); auto_rew_scale stays at its default,
      # which clip_rewarder never reads.
      need_file "$TR_CKPT" "huggingface-cli download CowAndSheep/timerewarder --local-dir models/ckpt" || return 1
      ARGS="cost_encoder=timerewarder cost_encoder_ckpt=$TR_CKPT timerewarder_bin_num=20 \
timerewarder_diff_representation=false timerewarder_mit_layers=1 timerewarder_parse_ckpt_hints=true \
suc_signal=true" ;;
    *) echo "[error] unknown method '$2' (prm_diff | prm_unif | timerewarder)" >&2; return 1 ;;
  esac
}

max_frame() {  # largest `frame` in a CSV (0 if missing/empty)
  [[ -f "$1" ]] || { echo 0; return; }
  awk -F, 'NR==1{for(i=1;i<=NF;i++) if($i=="frame") c=i; next} c&&$c+0>m{m=$c+0} END{printf "%d\n", m+0}' "$1"
}

plot_reports() {
  [[ "$DRY_RUN" == 1 ]] && return 0
  flock "$LOCK_DIR/plot.lock" "$PY" "$ROOT/prm/plot_rl_suite.py" --exp_root "$EXP_ROOT" \
    --num_frames "$NUM_FRAMES" > "$EXP_ROOT/.plot.log" 2>&1 \
    || echo "[warn] plot_rl_suite.py failed (see $EXP_ROOT/.plot.log)" >&2
}

run_one() {  # $1 task $2 method $3 seed $4 gpu
  local task=$1 method=$2 seed=$3 gpu=$4
  local dir="$EXP_ROOT/$task/$method/seed_$seed"
  exec 9>"$LOCK_DIR/${task}_${method}_${seed}.lock"
  if ! flock -n 9; then log "BUSY  $task/$method/seed_$seed (another runner holds it)"; return 0; fi

  local mf; mf=$(max_frame "$dir/eval.csv")
  if (( mf >= NUM_FRAMES )); then log "SKIP  $task/$method/seed_$seed (eval.csv at frame $mf)"; return 0; fi

  method_args "$task" "$method" || { log "FAIL  $task/$method/seed_$seed (bad config)"; return 1; }
  local resume_args=""
  if [[ -d "$dir" ]] && [[ -n "$(ls -A "$dir" 2>/dev/null)" ]]; then
    if [[ "$RESUME" == auto && -f "$dir/snapshot.pt" ]]; then
      resume_args="load_checkpoint=true checkpoint_path=$dir/snapshot.pt"
      log "RESUME $task/$method/seed_$seed from snapshot.pt (eval.csv at frame $mf)"
    elif [[ "$DRY_RUN" != 1 ]]; then
      local stale="$dir.stale_$(date +%Y%m%d_%H%M%S)"
      mv "$dir" "$stale"; log "STALE $task/$method/seed_$seed -> $(basename "$stale")"
    fi
  fi

  local common="agent=rl_agent suite=metaworld obs_type=pixels adaptive_discount=false \
suite/metaworld_task=$task seed=$seed tag=${method}_s${seed} \
suite.num_train_frames=$NUM_FRAMES suite.num_seed_frames=200 suite.eval_every_frames=$EVAL_EVERY_FRAMES \
suite.num_eval_episodes=$NUM_EVAL_EPISODES save_video=false save_train_video=true \
save_model=true save_snapshot_every_frames=$SNAPSHOT_EVERY_FRAMES save_best_snapshot=true final_eval=true \
log_eval_stages=true log_train_proxy=true"
  local cmd="$PY -u train.py $common $ARGS $resume_args $EXTRA_OVERRIDES hydra.run.dir=$dir"
  if [[ "$DRY_RUN" == 1 ]]; then echo "CUDA_VISIBLE_DEVICES=$gpu (cd $ROOT/RL && $cmd)"; return 0; fi

  mkdir -p "$dir"
  log "START $task/$method/seed_$seed gpu=$gpu"
  local t0=$SECONDS rc
  # shellcheck disable=SC2086
  ( cd "$ROOT/RL" && CUDA_VISIBLE_DEVICES=$gpu $cmd ) >> "$dir/run.log" 2>&1
  rc=$?
  mf=$(max_frame "$dir/eval.csv")
  if (( rc == 0 && mf >= NUM_FRAMES )); then
    log "DONE  $task/$method/seed_$seed in $(( (SECONDS - t0) / 60 )) min (frame $mf)"
  else
    log "FAIL  $task/$method/seed_$seed rc=$rc frame=$mf (see $dir/run.log)"
  fi
  [[ "$PLOT" == 1 ]] && plot_reports
  return 0
}

# ---- job queue (dynamic: each worker pulls the next job, so slow runs don't block a GPU) ------
QUEUE="$EXP_ROOT/.queue.$$"; COUNTER="$QUEUE.next"
: > "$QUEUE"
for s in "${SEEDS[@]}"; do for t in "${TASKS[@]}"; do for m in "${METHODS[@]}"; do
  echo "$t $m $s" >> "$QUEUE"; done; done; done
echo 1 > "$COUNTER"
N_JOBS=$(wc -l < "$QUEUE")
trap 'rm -f "$QUEUE" "$COUNTER"' EXIT

next_job() {  # prints "task method seed" or nothing
  (
    flock 8
    local i; i=$(cat "$COUNTER")
    (( i > N_JOBS )) && exit 0
    echo $(( i + 1 )) > "$COUNTER"
    sed -n "${i}p" "$QUEUE"
  ) 8>"$QUEUE.lock"
}

worker() {  # $1 gpu
  local job
  while job=$(next_job) && [[ -n "$job" ]]; do
    # shellcheck disable=SC2086
    run_one $job "$1"
  done
}

N_WORKERS=$(( ${#GPU_LIST[@]} * JOBS_PER_GPU ))
log "suite: ${N_JOBS} jobs | tasks=${TASKS[*]} methods=${METHODS[*]} seeds=${SEEDS[*]} | frames=$NUM_FRAMES | gpus=${GPU_LIST[*]} x $JOBS_PER_GPU | exp_root=$EXP_ROOT"
pids=()
for g in "${GPU_LIST[@]}"; do
  for (( j = 0; j < JOBS_PER_GPU; j++ )); do
    worker "$g" & pids+=($!)
    [[ "$DRY_RUN" == 1 ]] || sleep 5   # stagger start-up (CLIP / TR checkpoint loading)
  done
done
for p in "${pids[@]}"; do wait "$p"; done
rm -f "$QUEUE.lock"
plot_reports
log "suite finished -> $EXP_ROOT/reports"
