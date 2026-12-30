#!/usr/bin/env python3
"""
Export unified HUD diagnostic videos for each Meta-World task:
  - Training-distribution trajectories: expert_clean, expert_var_speed, and all neg_* subtypes
  - Synthetic stress tests derived from accepted expert_clean episodes:
      * stall_mid_s{k}: freeze for N frames in the middle of each active stage k, then resume
      * regression_backtrack: progress into later stage, backtrack to earlier stage, then recover
"""
from __future__ import annotations

import argparse
import csv
import importlib
import inspect
import math
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "RL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import metaworld
from metaworld.policies.policy import move

from prm.hud_video import render_prm_hud_video
from prm.rl_rewarder import DifficultyPRMRewarder
from prm.task_specs import TASK_SPECS


TASK_CONFIGS: dict[str, dict[str, str]] = {
    "plate-slide-v2": {
        "gen_module": "prm.generate_plate_slide_data",
        "policy_module": "metaworld.policies.sawyer_plate_slide_v2_policy",
        "policy_cls": "SawyerPlateSlideV2Policy",
        "gphi_ckpt": "prm_ckpt/plate-slide-v2_gphi_v2.pt",
        "ftheta_ckpt": "prm_ckpt/plate-slide-v2_ftheta_with_negproj.pt",
    },
    "door-open-v2": {
        "gen_module": "prm.generate_door_open_data",
        "policy_module": "metaworld.policies.sawyer_door_open_v2_policy",
        "policy_cls": "SawyerDoorOpenV2Policy",
        "gphi_ckpt": "prm_ckpt/door-open-v2_gphi_aug.pt",
        "ftheta_ckpt": "prm_ckpt/door-open-v2_ftheta_with_negproj.pt",
    },
    "stick-push-v2": {
        "gen_module": "prm.generate_stick_push_data",
        "policy_module": "metaworld.policies.sawyer_stick_push_v2_policy",
        "policy_cls": "SawyerStickPushV2Policy",
        "gphi_ckpt": "prm_ckpt/stick-push-v2_gphi_sub0_20.pt",
        "ftheta_ckpt": "prm_ckpt/stick-push-v2_ftheta_with_negproj.pt",
    },
    "basketball-v3": {
        "gen_module": "prm.generate_basketball_data",
        "policy_module": "metaworld.policies.sawyer_basketball_v2_policy",
        "policy_cls": "SawyerBasketballV2Policy",
        "gphi_ckpt": "prm_ckpt/basketball-v3_gphi_aug2.pt",
        "ftheta_ckpt": "prm_ckpt/basketball-v3_ftheta_with_negproj.pt",
    },
}


def _to_rgb_224(frames: np.ndarray) -> list[np.ndarray]:
    out = []
    for fr in frames:
        if fr.shape[0] != 224 or fr.shape[1] != 224:
            fr = cv2.resize(fr, (224, 224), interpolation=cv2.INTER_CUBIC)
        out.append(np.ascontiguousarray(fr, dtype=np.uint8))
    return out


def _eval_and_render(
    rewarder: DifficultyPRMRewarder,
    frames_rgb: list[np.ndarray],
    gt_stages: np.ndarray,
    success: np.ndarray,
    out_path: Path,
    title: str,
    suc_signal: bool = False,
    fps: int = 15,
) -> dict[str, Any]:
    arr_hwc = np.stack(frames_rgb, axis=0)  # (N, 224, 224, 3)
    arr_chw = np.transpose(arr_hwc, (0, 3, 1, 2))  # (N, 3, 224, 224)
    init_frame = np.ascontiguousarray(arr_chw[0])
    post_pixels = np.tile(arr_chw[1:], (1, 3, 1, 1))
    goal_arr = np.asarray(success[1:], dtype=np.float32)

    rew, _, raw_rew, _ = rewarder.compute_episode_rewards(
        post_pixels,
        goal_arr,
        step=0,
        suc_signal=suc_signal,
        init_frame=init_frame,
        update_calib=False,
    )
    diag = rewarder.last_diag
    render_prm_hud_video(
        frames_rgb=frames_rgb,
        out_path=out_path,
        gphi_stages=diag["stages"],
        local_p=diag["local_p"],
        global_P=diag["global_P"],
        rewards=rew,
        stage_weights=rewarder.stage_weights,
        gt_stages=gt_stages,
        raw_probs=diag.get("raw_probs"),
        instructions=rewarder.instructions,
        env_rewards=None,
        title=title,
        fps=fps,
    )

    pred_st = np.asarray(diag["stages"], dtype=np.int64)
    gt_st = np.asarray(gt_stages, dtype=np.int64)[: len(pred_st)]
    stage_acc = float(np.mean(pred_st == gt_st)) if len(gt_st) > 0 else 0.0
    return {
        "file": str(out_path.name),
        "frames": len(frames_rgb),
        "stage_acc": round(stage_acc, 4),
        "gt_max_st": int(gt_st.max()) if len(gt_st) else -1,
        "pred_max_st": int(pred_st.max()) if len(pred_st) else -1,
        "P_max": round(float(diag["P_max"]), 4),
        "P_end": round(float(diag["P_end"]), 4),
        "sum_r": round(float(np.sum(rew)), 4),
        "raw_rew": raw_rew,
    }


def _collect_episode(gen_mod, env, policy, tasks, ep_type: str, subtype: str | None, rng, camera_name: str, max_tries: int = 30):
    rollout_fn = gen_mod.rollout_episode
    sig_roll = inspect.signature(rollout_fn)
    has_subtype = "subtype" in sig_roll.parameters

    accept_fn = getattr(gen_mod, "accept", None)
    accept_params = len(inspect.signature(accept_fn).parameters) if accept_fn is not None else 0

    last_ep = None
    for attempt in range(max_tries):
        task = tasks[int(rng.integers(0, len(tasks)))]
        if has_subtype:
            ep = rollout_fn(env, policy, task, ep_type, subtype or ep_type, rng, camera_name)
        else:
            ep = rollout_fn(env, policy, task, ep_type, rng, camera_name)
        last_ep = ep
        if accept_fn is None:
            st = np.asarray(ep["stages"], dtype=np.int64)
            if ep_type in ("expert_clean", "expert_var_speed"):
                if int(st.max()) >= 2 and int((st == 1).sum()) >= 3 and int((st == 2).sum()) >= 3:
                    ep = dict(ep)
                    ep["_task"] = task
                    return ep
                continue
            ep = dict(ep)
            ep["_task"] = task
            return ep
        ok = accept_fn(ep_type, subtype or ep_type, ep) if accept_params == 3 else accept_fn(ep_type, ep)
        if ok:
            ep = dict(ep)
            ep["_task"] = task
            return ep
    print(f"  [WARN] {ep_type}/{subtype}: accept() not satisfied in {max_tries} tries; using last sample")
    if isinstance(last_ep, dict):
        last_ep = dict(last_ep)
        last_ep["_task"] = task
    return last_ep


def _enumerate_task_categories(gen_mod) -> list[tuple[str, str | None]]:
    counts = gen_mod.SPLIT_COUNTS["train"]["counts"]
    sub_fn = getattr(gen_mod, "build_subtypes", None) or getattr(gen_mod, "subtype_schedule", None)
    pairs: list[tuple[str, str | None]] = []
    for ep_type, cnt in counts.items():
        if sub_fn is not None:
            subs = list(dict.fromkeys(sub_fn(ep_type, max(cnt, 10))))
            for s in subs:
                pairs.append((ep_type, s))
        else:
            pairs.append((ep_type, None))
    return pairs


def _make_stall_sequence(frames: list[np.ndarray], stages: np.ndarray, success: np.ndarray, target_stage: int, hold_frames: int = 24):
    idxs = np.where(stages == target_stage)[0]
    if len(idxs) == 0:
        return None
    mid = int(idxs[len(idxs) // 2])
    new_frames = frames[: mid + 1] + [frames[mid]] * hold_frames + frames[mid + 1 :]
    new_stages = np.concatenate([stages[: mid + 1], np.full(hold_frames, stages[mid], dtype=stages.dtype), stages[mid + 1 :]])
    new_suc = np.concatenate([success[: mid + 1], np.full(hold_frames, success[mid], dtype=success.dtype), success[mid + 1 :]])
    return new_frames, new_stages, new_suc, (mid, mid + hold_frames)


class _WanderingStallPolicy:
    """Smooth low-frequency wandering around the current EE pose during [stall_start, stall_start + hold_frames)."""

    def __init__(
        self,
        base_policy,
        stall_start: int,
        hold_frames: int,
        amp_xyz: tuple[float, float, float],
        phases: np.ndarray,
        p_gain: float = 8.0,
        max_vel: float = 0.25,
        ortho_only: bool = False,
        back_off_fwd: float = 0.0,
        lift_z_only: bool = False,
    ):
        self.base_policy = base_policy
        self.stall_start = int(stall_start)
        self.hold_frames = int(hold_frames)
        self.amp_xyz = tuple(float(x) for x in amp_xyz)
        self.phases = np.asarray(phases, dtype=np.float32)
        self.p_gain = float(p_gain)
        self.max_vel = float(max_vel)
        self.ortho_only = bool(ortho_only)
        self.back_off_fwd = float(back_off_fwd)
        self.lift_z_only = bool(lift_z_only)
        self.step_idx = 0
        self.anchor: np.ndarray | None = None
        self.hold_grip: float = 0.0
        self.ref_fwd_xy = np.array([0.0, 1.0], dtype=np.float32)
        self.stall_positions: list[np.ndarray] = []

    def get_action(self, obs: np.ndarray) -> np.ndarray:
        t = self.step_idx
        self.step_idx += 1
        if t < self.stall_start or t >= self.stall_start + self.hold_frames:
            return self.base_policy.get_action(obs)

        hand = np.asarray(obs[:3], dtype=np.float32)
        if self.anchor is None:
            self.anchor = hand.copy()
            ref_act = np.asarray(self.base_policy.get_action(obs), dtype=np.float32)
            self.hold_grip = float(ref_act[3])
            v2 = ref_act[:2]
            n2 = float(np.linalg.norm(v2))
            if n2 > 1e-4:
                self.ref_fwd_xy = (v2 / n2).astype(np.float32)
        self.stall_positions.append(hand.copy())

        u = (t - self.stall_start) / max(self.hold_frames - 1, 1)
        env_w = math.sin(math.pi * u)

        oz = self.amp_xyz[2] * math.sin(2.0 * math.pi * 1.0 * u + float(self.phases[2]))
        if self.lift_z_only:
            oz = abs(oz) + 0.008

        if self.ortho_only:
            u_fwd = self.ref_fwd_xy
            u_lat = np.array([-u_fwd[1], u_fwd[0]], dtype=np.float32)
            lat = self.amp_xyz[0] * math.sin(2.0 * math.pi * 1.5 * u + float(self.phases[0]))
            fwd = -self.back_off_fwd
            oxy = u_lat * lat + u_fwd * fwd
            ox, oy = float(oxy[0]), float(oxy[1])
        else:
            ox = self.amp_xyz[0] * math.sin(2.0 * math.pi * 1.5 * u + float(self.phases[0]))
            oy = self.amp_xyz[1] * math.sin(2.0 * math.pi * 1.0 * u + float(self.phases[1]))

        offset = env_w * np.array([ox, oy, oz], dtype=np.float32)
        des = self.anchor + offset
        delta = move(hand, to_xyz=des, p=self.p_gain)
        delta = np.clip(delta, -self.max_vel, self.max_vel)
        return np.clip(np.array([delta[0], delta[1], delta[2], self.hold_grip], dtype=np.float32), -1.0, 1.0)


def _base_wander_amp(task_name: str, target_stage: int) -> tuple[float, float, float]:
    if task_name == "stick-push-v2":
        if target_stage == 0:
            return (0.022, 0.020, 0.016)
        if target_stage == 1:
            return (0.026, 0.022, 0.020)
        return (0.014, 0.000, 0.012)
    if target_stage == 0:
        return (0.030, 0.025, 0.022)
    if task_name == "plate-slide-v2":
        return (0.024, 0.000, 0.018)
    if task_name == "door-open-v2":
        return (0.018, 0.018, 0.016)
    return (0.020, 0.020, 0.018)


def _make_stage_detector(task_name: str, gen_mod):
    import prm.task_specs as ts

    name_map = {
        "plate-slide-v2": "PlateSlideStageDetector",
        "door-open-v2": "DoorOpenStageDetector",
        "stick-push-v2": "StickPushStageDetector",
        "basketball-v3": "BasketballStageDetector",
    }
    cls_name = name_map.get(task_name)
    if cls_name and hasattr(ts, cls_name):
        return getattr(ts, cls_name)()
    for mod in (gen_mod, ts):
        for attr in dir(mod):
            if attr.endswith("StageDetector"):
                obj = getattr(mod, attr)
                if inspect.isclass(obj):
                    return obj()
    raise RuntimeError(f"Cannot locate StageDetector for {task_name}")


def _call_detector_reset(det, obs0, env):
    n = len(inspect.signature(det.reset).parameters)
    return int(det.reset(obs0, env) if n >= 2 else det.reset(obs0))


def _call_detector_stage(det, obs, info, env):
    n = len(inspect.signature(det.get_stage).parameters)
    if n >= 3:
        return int(det.get_stage(obs, info, env))
    if n == 2:
        return int(det.get_stage(obs, info))
    return int(det.get_stage(obs))


def _rollout_wandering_stall(
    task_name: str,
    gen_mod,
    env,
    policy,
    task,
    expert_stages: np.ndarray,
    target_stage: int,
    num_stages: int,
    camera_name: str,
    rng: np.random.Generator,
    hold_frames: int = 24,
):
    idxs = np.where(expert_stages == target_stage)[0]
    if len(idxs) == 0 or task is None:
        return None

    # Pick a safe cut-in point per task and stage, so that S0 does not knock the object away and S2 is not
    # already next to the goal line
    if task_name == "stick-push-v2" and target_stage == 0:
        mid = max(2, int(idxs[len(idxs) // 3]))
    elif task_name == "stick-push-v2" and target_stage == 2:
        mid = int(idxs[0])
    elif task_name == "plate-slide-v2" and target_stage == 1:
        mid = int(idxs[len(idxs) // 3])
    else:
        mid = max(1, int(idxs[len(idxs) // 2]))

    extra_recover = 15 if task_name == "stick-push-v2" else 0
    total_rl_steps = max(len(expert_stages) - 1, 63) + hold_frames + extra_recover
    action_repeat = int(getattr(gen_mod, "ACTION_REPEAT", 2))
    render_fn = getattr(gen_mod, "render_frame", None)

    def _grab():
        if render_fn is not None:
            return render_fn(env, camera_name)
        return env.render(offscreen=True, camera_name=camera_name)

    orig_max_path = getattr(env, "max_path_length", None)
    if orig_max_path is not None and orig_max_path < total_rl_steps * action_repeat + 10:
        env.max_path_length = total_rl_steps * action_repeat + 10

    base_amp = _base_wander_amp(task_name, target_stage)
    ortho_only = (task_name == "plate-slide-v2" and target_stage == 1) or (
        task_name == "stick-push-v2" and target_stage == 2
    )
    back_off_fwd = 0.010 if (task_name == "plate-slide-v2" and target_stage == 1) else (0.018 if (task_name == "stick-push-v2" and target_stage == 2) else 0.0)
    lift_z_only = (task_name == "stick-push-v2" and target_stage == 0)
    max_vel = 0.22 if (task_name == "stick-push-v2" and target_stage == 2) else (0.18 if lift_z_only else 0.25)

    best = None
    best_key = (-1, -1.0, -1.0)

    try:
        for scale in (1.0, 0.72, 0.48):
            amp = tuple(a * scale for a in base_amp)
            for _ in range(4):
                phases = rng.uniform(0.0, 2.0 * math.pi, size=3)
                wrapped = _WanderingStallPolicy(
                    policy,
                    stall_start=mid,
                    hold_frames=hold_frames,
                    amp_xyz=amp,
                    phases=phases,
                    max_vel=max_vel,
                    ortho_only=ortho_only,
                    back_off_fwd=back_off_fwd,
                    lift_z_only=lift_z_only,
                )
                env.set_task(task)
                reset_out = env.reset()
                obs = (reset_out[0] if isinstance(reset_out, tuple) else reset_out).copy()

                det = _make_stage_detector(task_name, gen_mod)
                s0 = _call_detector_reset(det, obs, env)
                frames = [_grab()]
                stages_list = [s0]
                suc_list = [0.0]

                for _step in range(total_rl_steps):
                    act = np.clip(wrapped.get_action(obs), -1.0, 1.0)
                    info = {}
                    for _rep in range(action_repeat):
                        step_out = env.step(act)
                        obs = step_out[0]
                        info = step_out[-1]
                    st_t = _call_detector_stage(det, obs, info, env)
                    frames.append(_grab())
                    stages_list.append(st_t)
                    suc_list.append(float(info.get("success", 0.0)))

                st = np.asarray(stages_list, dtype=np.int64)
                suc = np.asarray(suc_list, dtype=np.float32)
                t0, t1 = mid, min(mid + hold_frames, len(st) - 1)
                stay_rate = float(np.mean(st[t0 : t1 + 1] == target_stage)) if t1 > t0 else 0.0
                reached_done = int(int(st.max()) >= num_stages - 1)

                pos = np.asarray(wrapped.stall_positions, dtype=np.float32)
                if len(pos) >= 2:
                    r_max_cm = float(np.linalg.norm(pos - pos[0], axis=-1).max() * 100.0)
                    path_cm = float(np.linalg.norm(np.diff(pos, axis=0), axis=-1).sum() * 100.0)
                else:
                    r_max_cm, path_cm = 0.0, 0.0

                cand_pack = (
                    _to_rgb_224(np.asarray(frames, dtype=np.uint8)),
                    st,
                    suc,
                    (t0, t1),
                    {"r_max_cm": r_max_cm, "path_cm": path_cm, "stay_rate": stay_rate},
                )
                key = (reached_done, stay_rate, min(r_max_cm, 3.0))
                if key > best_key:
                    best_key = key
                    best = cand_pack
                if reached_done and stay_rate >= 0.90 and r_max_cm >= 0.6:
                    return cand_pack
    finally:
        if orig_max_path is not None:
            env.max_path_length = orig_max_path

    return best


def _make_regression_sequence(frames: list[np.ndarray], stages: np.ndarray, success: np.ndarray, num_stages: int):
    # Find a point in the last active stage (num_stages - 2) or max visited stage before done
    peak_stage = max(1, min(num_stages - 2, int(stages.max())))
    peak_idxs = np.where(stages == peak_stage)[0]
    if len(peak_idxs) == 0:
        return None
    peak_t = int(peak_idxs[len(peak_idxs) // 2])
    # Backtrack to early stage (S0 mid or ~20% of peak_t)
    s0_idxs = np.where(stages == 0)[0]
    back_t = int(s0_idxs[len(s0_idxs) // 2]) if len(s0_idxs) > 0 and s0_idxs[len(s0_idxs) // 2] < peak_t else max(1, peak_t // 4)
    if peak_t - back_t < 4:
        return None

    # Forward [0..peak_t] -> Reverse [peak_t-1..back_t] -> Hold 4 -> Recover [back_t+1..end]
    seq_idx = (
        list(range(0, peak_t + 1))
        + list(range(peak_t - 1, back_t - 1, -1))
        + [back_t] * 4
        + list(range(back_t + 1, len(frames)))
    )
    new_frames = [frames[i] for i in seq_idx]
    new_stages = stages[seq_idx]
    new_suc = success[seq_idx]
    rev_start = peak_t
    rev_end = peak_t + (peak_t - back_t)
    return new_frames, new_stages, new_suc, (rev_start, rev_end)


def export_task(task_name: str, out_root: Path, per_type: int, device: str, seed: int, suc_signal: bool, fps: int, stall_mode: str = 'wander', demo_only: bool = False):
    cfg = TASK_CONFIGS[task_name]
    gphi_path = ROOT / cfg["gphi_ckpt"]
    ftheta_path = ROOT / cfg["ftheta_ckpt"]
    if not gphi_path.exists() or not ftheta_path.exists():
        print(f"[SKIP] {task_name}: missing checkpoint ({gphi_path} / {ftheta_path})")
        return

    print(f"\n================ Exporting {task_name} ================")
    spec = TASK_SPECS[task_name]
    gen_mod = importlib.import_module(cfg["gen_module"])
    pol_mod = importlib.import_module(cfg["policy_module"])
    policy = getattr(pol_mod, cfg["policy_cls"])()

    ml1 = metaworld.ML1(task_name, seed=seed)
    env = ml1.train_classes[task_name]()
    tasks = ml1.train_tasks
    rng = np.random.default_rng(seed)

    rewarder = DifficultyPRMRewarder(
        gphi_ckpt=str(gphi_path),
        ftheta_ckpt=str(ftheta_path),
        device=device,
        ema_alpha=0.5,
        fwd_frames=2,
        bwd_frames=2,
        fwd_done_frames=3,
        allow_done_regression=False,
        gamma_rl=0.9,
        gamma_pbrs=1.0,
        reward_scale=1.0,
        uniform_weights=False,
    )

    task_dir = out_root / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    categories = [("expert_clean", "expert_clean")] if demo_only else _enumerate_task_categories(gen_mod)
    clean_experts: list[dict[str, Any]] = []

    # 1) Training-distribution trajectories: expert & all neg subtypes
    for ep_type, subtype in categories:
        for k in range(per_type):
            ep = _collect_episode(gen_mod, env, policy, tasks, ep_type, subtype, rng, spec.camera_name)
            frames_rgb = _to_rgb_224(ep["frames"])
            stages = np.asarray(ep["stages"], dtype=np.int64)
            success = np.asarray(ep["success"], dtype=np.float32)

            if ep_type == "expert_clean":
                clean_experts.append({"frames": frames_rgb, "stages": stages, "success": success, "task": ep.get("_task")})

            name_tag = f"{ep_type}_{subtype}" if (subtype and subtype != ep_type) else ep_type
            out_mp4 = task_dir / f"{name_tag}_{k:02d}.mp4"
            res = _eval_and_render(
                rewarder,
                frames_rgb,
                stages,
                success,
                out_mp4,
                title=f"{task_name} | {name_tag} #{k}",
                suc_signal=suc_signal,
                fps=fps,
            )
            row = {"task": task_name, "category": name_tag, "note": "", **{kk: vv for kk, vv in res.items() if kk != "raw_rew"}}
            rows.append(row)
            print(f"  [OK] {out_mp4.name:38s} | acc={res['stage_acc']:.2f} | P_max={res['P_max']:.2f} P_end={res['P_end']:.2f} | sum_r={res['sum_r']:+.3f}")

    # 2) Stress tests from clean_experts: Stall per active stage + Regression backtrack
    n_active = rewarder.num_stages - 1
    for k, ex in enumerate(clean_experts):
        # 2a) Stall in each active stage
        for s_idx in range(n_active):
            w_meta = None
            if stall_mode == "wander":
                built_w = _rollout_wandering_stall(
                    task_name, gen_mod, env, policy, ex.get("task"), ex["stages"],
                    target_stage=s_idx, num_stages=rewarder.num_stages,
                    camera_name=spec.camera_name, rng=rng, hold_frames=24,
                )
                if built_w is None:
                    continue
                s_frames, s_stages, s_suc, (t0, t1), w_meta = built_w
                s_title = f"{task_name} | STALL-WANDER S{s_idx} (t={t0}..{t1})"
            else:
                built = _make_stall_sequence(ex["frames"], ex["stages"], ex["success"], target_stage=s_idx, hold_frames=24)
                if built is None:
                    continue
                s_frames, s_stages, s_suc, (t0, t1) = built
                s_title = f"{task_name} | STALL S{s_idx} (t={t0}..{t1})"
            out_mp4 = task_dir / f"stress_stall_mid_s{s_idx}_{k:02d}.mp4"
            res = _eval_and_render(
                rewarder,
                s_frames,
                s_stages,
                s_suc,
                out_mp4,
                title=s_title,
                suc_signal=suc_signal,
                fps=fps,
            )
            stall_net = float(np.sum(res["raw_rew"][t0:t1])) if t1 <= len(res["raw_rew"]) else 0.0
            if w_meta is not None:
                note = f"wander[{t0}:{t1}] r_max={w_meta['r_max_cm']:.1f}cm path={w_meta['path_cm']:.1f}cm stay={w_meta['stay_rate']*100:.0f}% net_r={stall_net:+.4f}"
            else:
                note = f"stall[{t0}:{t1}] net_r={stall_net:+.4f}"
            row = {
                "task": task_name,
                "category": f"stress_stall_mid_s{s_idx}",
                "note": note,
                **{kk: vv for kk, vv in res.items() if kk != "raw_rew"},
            }
            rows.append(row)
            extra = f" | r_max={w_meta['r_max_cm']:.1f}cm path={w_meta['path_cm']:.1f}cm stay={w_meta['stay_rate']*100:.0f}%" if w_meta else ""
            print(f"  [OK] {out_mp4.name:38s} | acc={res['stage_acc']:.2f} | stall_net_r={stall_net:+.4f}{extra} | sum_r={res['sum_r']:+.3f}")

        # 2b) Regression backtrack + recovery
        reg = _make_regression_sequence(ex["frames"], ex["stages"], ex["success"], num_stages=rewarder.num_stages)
        if reg is not None:
            r_frames, r_stages, r_suc, (rev0, rev1) = reg
            out_mp4 = task_dir / f"stress_regression_backtrack_{k:02d}.mp4"
            res = _eval_and_render(
                rewarder,
                r_frames,
                r_stages,
                r_suc,
                out_mp4,
                title=f"{task_name} | REGRESSION (rev t={rev0}..{rev1})",
                suc_signal=suc_signal,
                fps=fps,
            )
            rev_net = float(np.sum(res["raw_rew"][rev0:rev1])) if rev1 <= len(res["raw_rew"]) else 0.0
            row = {
                "task": task_name,
                "category": "stress_regression_backtrack",
                "note": f"rev[{rev0}:{rev1}] net_r={rev_net:+.4f}",
                **{kk: vv for kk, vv in res.items() if kk != "raw_rew"},
            }
            rows.append(row)
            print(f"  [OK] {out_mp4.name:38s} | acc={res['stage_acc']:.2f} | rev_net_r={rev_net:+.4f} | sum_r={res['sum_r']:+.3f}")

    # Save summary CSV
    csv_path = task_dir / "summary.csv"
    if rows:
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"Saved summary -> {csv_path} ({len(rows)} videos)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["plate-slide-v2", "door-open-v2", "stick-push-v2"],
        choices=list(TASK_CONFIGS.keys()),
    )
    parser.add_argument("--out-dir", type=str, default="diagnostic_videos")
    parser.add_argument("--per-type", type=int, default=1, help="Videos per (ep_type, subtype)")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suc-signal", action="store_true", help="Include suc_signal bonus in displayed reward")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--stall-mode", choices=["wander", "freeze"], default="wander", help="wander=smooth small-range physics motion; freeze=duplicate frame")
    parser.add_argument("--demo-only", action="store_true", help="Only export expert_clean, stress_stall, and stress_regression")
    args = parser.parse_args()

    out_root = ROOT / args.out_dir
    for t in args.tasks:
        export_task(t, out_root, args.per_type, args.device, args.seed, args.suc_signal, args.fps, stall_mode=args.stall_mode, demo_only=args.demo_only)


if __name__ == "__main__":
    main()
