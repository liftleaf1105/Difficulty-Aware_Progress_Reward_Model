#!/usr/bin/env python
"""
Post-hoc std vs strict success evaluation for stick-push-v2 policy snapshots (CPU only).

std_success    : same rule as RL/train.py eval -> sum(goal_achieved over agent steps) > STD_MIN_SUCCESS_STEPS.
                 goal_achieved is the repo-patched MetaWorld success (RL/suite/metaworld.py):
                 native info['success'] (container within 0.12 m of target AND grasp_success at that instant)
                 AND reward >= 9.9.
strict_success : std_success AND the stick stays held while the kettle is being pushed and while the
                 episode is counted as successful (see STRICT_* constants below).
"Held" uses the same physical test as the local GT stage detector (prm/task_specs.py StickPushStageDetector,
condition shared by Stage 1/2): |stick+[0.015,0,0] - hand| < HOLD_RADIUS and stick_z - stick_init_z > LIFT_THRESH.

The strict thresholds are the constants block below.

Example:
  CUDA_VISIBLE_DEVICES="" python prm/eval_stick_push_std_vs_strict.py \
      --snapshot RL/exp_local/<run>/snapshot.pt --num_episodes 100 --seed 0 --device cpu \
      --save_case_videos prm/eval_outputs/stick_push_std_vs_strict/videos_<run>
"""
from __future__ import annotations

import os

# ---- hard CPU-only guard: must run before torch / mujoco are imported ----
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("LP_NUM_THREADS", "4")  # cap llvmpipe render threads so the live training run keeps its CPU share

# =====================================================================================
# STRICT DEFINITION
# =====================================================================================
TASK_NAME = "stick-push-v2"
FRAME_STACK = 3
ACTION_REPEAT = 2

STD_MIN_SUCCESS_STEPS = 3          # train.py: success if sum(goal_achieved) > 3 (agent steps)

# Holding test (defaults = local GT detector Stage 1/2 condition, prm/task_specs.py)
HOLD_RADIUS = 0.055                # m, |stick(+0.015 x offset) - hand|
LIFT_THRESH = 0.008                # m, stick_z - stick_init_z
STICK_X_OFFSET = 0.015             # same offset the GT detector adds to obs[4]

# "Push period": agent steps where the kettle moves, from the first kettle motion up to the first success step.
PUSH_MOVE_EPS = 0.002              # m of kettle displacement per agent step (2 physics steps) to count as "moving"

# strict = std AND all of the enabled checks below
STRICT_MIN_HOLD_RATIO_PUSH = 0.9       # held fraction over push-period steps (None = do not check)
STRICT_MIN_HOLD_RATIO_SUCCESS = 0.9    # held fraction over steps where goal_achieved == 1 (None = do not check)
STRICT_REQUIRE_HOLD_AT_FIRST_SUCCESS = True
STRICT_MIN_PUSH_STEPS = 1              # kettle must actually have been pushed (guards against odd zero-push cases)
STRICT_REQUIRE_HOLD_AT_END = False     # True = also fail episodes that let go of the stick after succeeding

MAX_CASE_VIDEOS_PER_TYPE = 2
VIDEO_FPS = 15
# =====================================================================================

import argparse
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RL_DIR = REPO / "RL"
for p in (str(RL_DIR), str(REPO)):
    if p not in sys.path:
        sys.path.insert(0, p)

import torch  # noqa: E402

try:
    import imageio.v2 as imageio
except ImportError:  # pragma: no cover
    import imageio


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot", required=True, type=Path)
    ap.add_argument("--num_episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0, help="fixes the env task list and the episode init configs")
    ap.add_argument("--device", default="cpu", choices=["cpu"], help="CPU only by design")
    ap.add_argument("--save_case_videos", type=Path, default=None,
                    help="dir for case_shortcut_std1_strict0_*.mp4 / case_clean_std1_strict1_*.mp4")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="CSV/JSON output dir (default: prm/eval_outputs/stick_push_std_vs_strict/<run>_seed<seed>)")
    ap.add_argument("--torch_threads", type=int, default=2)
    return ap.parse_args()


# ----------------------------------------------------------------------------- env / policy
def unwrap_to(env, attr):
    cur = env
    for _ in range(12):
        if attr in getattr(cur, "__dict__", {}):
            return cur
        nxt = cur.__dict__.get("_env") if hasattr(cur, "__dict__") else None
        if nxt is None:
            break
        cur = nxt
    raise RuntimeError(f"wrapper with attribute {attr!r} not found")


def make_env(seed: int):
    # Seed every RNG the suite touches so the ML1 task list and the per-episode task picks are identical
    # for every snapshot evaluated with the same --seed.
    random.seed(seed)
    np.random.seed(seed)
    from suite import metaworld as mw_suite
    env, max_len = mw_suite.make(TASK_NAME, frame_stack=FRAME_STACK, action_repeat=ACTION_REPEAT, seed=seed)
    random.seed(seed)  # task picks in reset() start from the same state regardless of make() internals
    return env, max_len


def load_policy(snapshot: Path):
    payload = torch.load(snapshot, map_location="cpu", weights_only=False)
    if "actor" not in payload or "encoder" not in payload:
        raise KeyError(f"{snapshot}: expected 'actor' and 'encoder' in snapshot, got {sorted(payload)}")
    actor, encoder = payload["actor"].to("cpu").eval(), payload["encoder"].to("cpu").eval()
    meta = {k: int(payload[k]) for k in ("_global_step", "_global_episode") if k in payload}
    return actor, encoder, meta


@torch.no_grad()
def act(actor, encoder, pixels: np.ndarray) -> np.ndarray:
    obs = torch.as_tensor(pixels, device="cpu").unsqueeze(0)
    dist = actor(encoder(obs), 0.1)  # std irrelevant: eval uses dist.mean (train.py eval_mode=True)
    return dist.mean.cpu().numpy()[0]


# ----------------------------------------------------------------------------- metrics helpers
def is_holding(obs: np.ndarray, stick_init_z: float) -> bool:
    hand = obs[:3]
    stick = obs[4:7] + np.array([STICK_X_OFFSET, 0.0, 0.0], dtype=np.float32)
    return bool(np.linalg.norm(stick - hand) < HOLD_RADIUS and (stick[2] - stick_init_z) > LIFT_THRESH)


def ratio(mask: np.ndarray, sel: np.ndarray):
    n = int(sel.sum())
    return (float(mask[sel].mean()) if n else None), n


def judge_strict(std_success: bool, m: dict) -> tuple[bool, list[str]]:
    fails = []
    if not std_success:
        fails.append("no_std_success")
    if STRICT_MIN_PUSH_STEPS is not None and m["push_steps"] < STRICT_MIN_PUSH_STEPS:
        fails.append("no_push_detected")
    if STRICT_MIN_HOLD_RATIO_PUSH is not None:
        r = m["grasp_hold_ratio_during_push"]
        if r is None or r < STRICT_MIN_HOLD_RATIO_PUSH:
            fails.append("released_during_push")
    if STRICT_MIN_HOLD_RATIO_SUCCESS is not None:
        r = m["grasp_hold_ratio_during_success"]
        if r is None or r < STRICT_MIN_HOLD_RATIO_SUCCESS:
            fails.append("released_during_success")
    if STRICT_REQUIRE_HOLD_AT_FIRST_SUCCESS and not m["hold_at_first_success"]:
        fails.append("not_holding_at_first_success")
    if STRICT_REQUIRE_HOLD_AT_END and not m["held_at_end"]:
        fails.append("released_before_end")
    return (len(fails) == 0), fails


def draw_hud(frame: np.ndarray, std_now: bool, strict_flag: str, stage: int, held: bool, t: int) -> np.ndarray:
    img = np.ascontiguousarray(frame.copy())
    lines = [
        (f"STD    {'PASS' if std_now else '----'}", (46, 204, 113) if std_now else (200, 200, 200)),
        (f"STRICT {strict_flag}", (46, 204, 113) if strict_flag == "PASS" else
         ((235, 87, 87) if strict_flag == "FAIL" else (200, 200, 200))),
        (f"GT Stage {stage}", (56, 189, 248)),
        (f"Grasp  {'HELD' if held else 'FREE'}", (46, 204, 113) if held else (235, 87, 87)),
        (f"t={t}", (200, 200, 200)),
    ]
    h = 12 * len(lines) + 6
    overlay = img.copy()
    cv2.rectangle(overlay, (2, 2), (112, 2 + h), (0, 0, 0), -1)
    img = cv2.addWeighted(overlay, 0.55, img, 0.45, 0)
    for i, (txt, col) in enumerate(lines):
        cv2.putText(img, txt, (6, 14 + 12 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)
    return img


# ----------------------------------------------------------------------------- episode
def run_episode(env, actor, encoder, keep_frames: bool):
    from prm.task_specs import StickPushStageDetector

    ts = env.reset()
    rgb_wrapper = unwrap_to(env, "episode_step")  # RGBArrayAsObservationWrapper (attr exists after reset)
    raw_env = rgb_wrapper._env                     # MetaWorld env instance
    obs0 = np.asarray(ts.observation["features"], dtype=np.float32)
    det = StickPushStageDetector(hold_radius=HOLD_RADIUS, lift_thresh=LIFT_THRESH)
    det.reset(obs0, raw_env)
    det_phys = StickPushStageDetector(hold_radius=HOLD_RADIUS, lift_thresh=LIFT_THRESH)
    det_phys.reset(obs0, raw_env)
    stick_init_z = float(obs0[6])
    target = np.asarray(raw_env._target_pos, dtype=np.float32).copy()
    init_cfg = np.concatenate([obs0[4:7], obs0[11:14], target]).round(4)
    cfg_hash = hashlib.md5(init_cfg.tobytes()).hexdigest()[:10]

    frames = [ts.observation["pixels_large"][-3:].transpose(1, 2, 0).copy()] if keep_frames else []
    goal, held, stage, phys_stage, kettle = [], [], [], [], [obs0[11:14].copy()]
    total_reward = 0.0
    while not ts.last():
        action = act(actor, encoder, ts.observation["pixels"])
        ts = env.step(action)
        o = np.asarray(ts.observation["features"], dtype=np.float32)
        g = float(ts.observation["goal_achieved"])
        goal.append(g)
        held.append(is_holding(o, stick_init_z))
        stage.append(int(det.get_stage(o, {"success": g})))
        phys_stage.append(int(det_phys.get_stage(o, None)))  # same detector, success override off
        kettle.append(o[11:14].copy())
        total_reward += float(ts.reward)
        if keep_frames:
            frames.append(ts.observation["pixels_large"][-3:].transpose(1, 2, 0).copy())

    phys_steps = int(rgb_wrapper.episode_step)
    goal = np.asarray(goal) > 0
    held = np.asarray(held, dtype=bool)
    kettle = np.asarray(kettle)
    moving = np.linalg.norm(np.diff(kettle, axis=0), axis=1) > PUSH_MOVE_EPS
    first_succ = int(np.argmax(goal)) if goal.any() else None
    push_sel = moving.copy()
    if first_succ is not None:
        push_sel[first_succ + 1:] = False
    r_push, n_push = ratio(held, push_sel)
    r_succ, n_succ = ratio(held, goal)
    std = bool(goal.sum() > STD_MIN_SUCCESS_STEPS)
    m = {
        "init_cfg_hash": cfg_hash,
        "stick_init_xyz": init_cfg[0:3].tolist(),
        "kettle_init_xyz": init_cfg[3:6].tolist(),
        "target_xyz": init_cfg[6:9].tolist(),
        "agent_steps": int(len(goal)),
        "success_steps": int(goal.sum()),
        "first_success_step": first_succ,
        "push_steps": n_push,
        "grasp_hold_ratio_during_push": r_push,
        "grasp_hold_ratio_during_success": r_succ,
        "success_window_steps": n_succ,
        "hold_at_first_success": bool(held[first_succ]) if first_succ is not None else False,
        "held_at_end": bool(held[-1]),
        "max_gt_stage": int(max(stage)),
        "final_gt_stage": int(stage[-1]),
        "final_phys_stage": int(phys_stage[-1]),
        "max_phys_stage": int(max(phys_stage)),
        "kettle_final_dist_to_target": float(np.linalg.norm(kettle[-1] - target)),
        # MetaWorld native dense reward: wrappers add +1 per physics step (ActionDTypeWrapper)
        "episode_reward": float(total_reward - phys_steps),
        "episode_reward_train_csv_style": float(total_reward),
    }
    strict, fails = judge_strict(std, m)
    m.update(std_success=int(std), strict_success=int(strict), strict_fail_reasons="|".join(fails))
    trace = {"goal": goal, "held": held, "stage": stage}
    return m, frames, trace


def write_case_video(path: Path, frames, trace, m):
    goal, held, stage = trace["goal"], trace["held"], trace["stage"]
    strict_flag = "PASS" if m["strict_success"] else "FAIL"
    out = []
    cum = 0
    for t, f in enumerate(frames):
        if t == 0:
            out.append(draw_hud(f, False, "....", 0, False, 0))
            continue
        cum += int(goal[t - 1])
        std_now = cum > STD_MIN_SUCCESS_STEPS
        out.append(draw_hud(f, std_now, strict_flag if std_now else "....", stage[t - 1], bool(held[t - 1]), t))
    path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(str(path), out, fps=VIDEO_FPS, macro_block_size=1)


# ----------------------------------------------------------------------------- main
def main():
    args = parse_args()
    assert not torch.cuda.is_available(), "CUDA is visible; this script must run CPU-only"
    torch.set_num_threads(max(1, args.torch_threads))
    torch.manual_seed(args.seed)

    snap = args.snapshot.expanduser().resolve()
    run_name = snap.parent.name
    out_dir = args.out_dir or (REPO / "prm" / "eval_outputs" / "stick_push_std_vs_strict" / f"{run_name}_seed{args.seed}")
    out_dir.mkdir(parents=True, exist_ok=True)

    actor, encoder, snap_meta = load_policy(snap)
    env, _ = make_env(args.seed)

    rows, n_case = [], {"shortcut": 0, "clean": 0}
    t0 = time.time()
    for ep in range(args.num_episodes):
        keep = args.save_case_videos is not None and (
            n_case["shortcut"] < MAX_CASE_VIDEOS_PER_TYPE or n_case["clean"] < MAX_CASE_VIDEOS_PER_TYPE)
        te = time.time()
        m, frames, trace = run_episode(env, actor, encoder, keep)
        m = {"episode": ep, **m, "wall_sec": round(time.time() - te, 2)}
        rows.append(m)
        if keep and m["std_success"]:
            kind = "shortcut" if not m["strict_success"] else "clean"
            if n_case[kind] < MAX_CASE_VIDEOS_PER_TYPE:
                name = (f"case_shortcut_std1_strict0_ep{ep:03d}.mp4" if kind == "shortcut"
                        else f"case_clean_std1_strict1_ep{ep:03d}.mp4")
                write_case_video(args.save_case_videos / name, frames, trace, m)
                n_case[kind] += 1
                m["case_video"] = name
        print(f"[ep {ep:03d}] std={m['std_success']} strict={m['strict_success']} "
              f"hold_push={m['grasp_hold_ratio_during_push']} stage(max/final/phys)="
              f"{m['max_gt_stage']}/{m['final_gt_stage']}/{m['final_phys_stage']} "
              f"R={m['episode_reward']:.1f} cfg={m['init_cfg_hash']} {m['wall_sec']}s"
              + (f" fail={m['strict_fail_reasons']}" if m["std_success"] and not m["strict_success"] else ""),
              flush=True)
    wall = time.time() - t0

    cols = ["episode", "init_cfg_hash", "std_success", "strict_success", "strict_fail_reasons", "episode_reward",
            "max_gt_stage", "final_gt_stage", "max_phys_stage", "final_phys_stage",
            "grasp_hold_ratio_during_push", "push_steps", "grasp_hold_ratio_during_success", "success_window_steps",
            "success_steps", "first_success_step", "hold_at_first_success", "held_at_end",
            "kettle_final_dist_to_target", "episode_reward_train_csv_style", "agent_steps",
            "stick_init_xyz", "kettle_init_xyz", "target_xyz", "wall_sec", "case_video"]
    with open(out_dir / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in cols})

    n = len(rows)
    std_n = sum(r["std_success"] for r in rows)
    strict_n = sum(r["strict_success"] for r in rows)
    shortcut_n = sum(1 for r in rows if r["std_success"] and not r["strict_success"])
    hold = [r["grasp_hold_ratio_during_push"] for r in rows if r["grasp_hold_ratio_during_push"] is not None]
    reasons = {}
    for r in rows:
        if r["std_success"] and not r["strict_success"]:
            for k in r["strict_fail_reasons"].split("|"):
                reasons[k] = reasons.get(k, 0) + 1
    summary = {
        "snapshot": str(snap),
        "snapshot_meta": snap_meta,
        "task": TASK_NAME,
        "seed": args.seed,
        "num_episodes": n,
        "init_cfg_set_hash": hashlib.md5("".join(r["init_cfg_hash"] for r in rows).encode()).hexdigest()[:12],
        "std_success_rate": std_n / n,
        "strict_success_rate": strict_n / n,
        "shortcut_gap": shortcut_n / n,
        "shortcut_share_of_std": (shortcut_n / std_n) if std_n else None,
        "shortcut_fail_reasons": reasons,
        "episode_reward_mean": float(np.mean([r["episode_reward"] for r in rows])),
        "episode_reward_std": float(np.std([r["episode_reward"] for r in rows])),
        "grasp_hold_ratio_during_push_mean": float(np.mean(hold)) if hold else None,
        "std_success_but_released_by_end": sum(1 for r in rows if r["std_success"] and not r["held_at_end"]) / n,
        "max_gt_stage_hist": {str(s): sum(r["max_gt_stage"] == s for r in rows) for s in range(4)},
        "final_gt_stage_hist": {str(s): sum(r["final_gt_stage"] == s for r in rows) for s in range(4)},
        "final_phys_stage_hist": {str(s): sum(r["final_phys_stage"] == s for r in rows) for s in range(3)},
        "case_videos": [r["case_video"] for r in rows if r.get("case_video")],
        "case_video_dir": str(args.save_case_videos) if args.save_case_videos else None,
        "strict_definition": {
            "STD_MIN_SUCCESS_STEPS": STD_MIN_SUCCESS_STEPS, "HOLD_RADIUS": HOLD_RADIUS, "LIFT_THRESH": LIFT_THRESH,
            "STICK_X_OFFSET": STICK_X_OFFSET, "PUSH_MOVE_EPS": PUSH_MOVE_EPS,
            "STRICT_MIN_HOLD_RATIO_PUSH": STRICT_MIN_HOLD_RATIO_PUSH,
            "STRICT_MIN_HOLD_RATIO_SUCCESS": STRICT_MIN_HOLD_RATIO_SUCCESS,
            "STRICT_REQUIRE_HOLD_AT_FIRST_SUCCESS": STRICT_REQUIRE_HOLD_AT_FIRST_SUCCESS,
            "STRICT_MIN_PUSH_STEPS": STRICT_MIN_PUSH_STEPS,
            "STRICT_REQUIRE_HOLD_AT_END": STRICT_REQUIRE_HOLD_AT_END,
        },
        "wall_sec_total": round(wall, 1),
        "wall_sec_per_episode": round(wall / n, 2),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: summary[k] for k in ("std_success_rate", "strict_success_rate", "shortcut_gap",
                                              "episode_reward_mean", "grasp_hold_ratio_during_push_mean",
                                              "init_cfg_set_hash", "wall_sec_total", "wall_sec_per_episode")},
                     indent=2))
    print(f"[out] {out_dir}/episodes.csv  {out_dir}/summary.json")


if __name__ == "__main__":
    main()
