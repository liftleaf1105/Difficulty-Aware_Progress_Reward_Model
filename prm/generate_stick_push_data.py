"""
Offline data collection for the stick-push-v2 (K=4) Difficulty-Aware PRM.

Aligned with prm/generate_plate_slide_data.py:
  - camera_name="corner", offscreen=True rendering, no vertical flip
  - action_repeat=2, NUM_RL_STEPS=63 -> 64 frames (t=0..63)
  - same .npz fields (obj_pos = container position), plus stick_pos / ep_subtypes

Strict unseen-task split: task_ids 0..39 -> train, 40..49 -> val.
Output: prm_data/stick-push-v2_{train,val}.npz
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import metaworld
from metaworld.policies import SawyerStickPushV2Policy
from metaworld.policies.policy import move

from prm.clip_encoder import CLIPViTB16Encoder
from prm.task_specs import TASK_SPECS, StickPushStageDetector

TASK_NAME = "stick-push-v2"
NUM_RL_STEPS = 63      # action_repeat=2 -> 126 phys steps, 64 frames (t=0..63)
ACTION_REPEAT = 2
NUM_STAGES = 4
STICK_GRASP_OFFSET = np.array([0.015, 0.0, 0.0], dtype=np.float32)
MAX_ATTEMPTS_PER_TASK = 40

SPLIT_COUNTS = {
    "train": {
        "task_ids": list(range(0, 40)),
        "counts": {
            "expert_clean": 40,
            "expert_var_speed": 48,
            "neg_empty_grasp": 40,
            "neg_barehand_push": 40,
            "neg_partial_stall": 40,
            "neg_random_explore": 32,
        },
    },
    "val": {
        "task_ids": list(range(40, 50)),
        "counts": {
            "expert_clean": 10,
            "expert_var_speed": 12,
            "neg_empty_grasp": 10,
            "neg_barehand_push": 10,
            "neg_partial_stall": 10,
            "neg_random_explore": 8,
        },
    },
}


def step_action_repeat(env, act, repeat=ACTION_REPEAT):
    obs = None
    info = {}
    for _ in range(repeat):
        obs, _, _, info = env.step(act)
    return obs, info


def pd_action(hand: np.ndarray, des: np.ndarray, grip: float, p: float = 10.0, scale: float = 1.0) -> np.ndarray:
    delta = move(hand, to_xyz=des, p=p) * scale
    return np.clip(np.concatenate([delta, [grip]]), -1.0, 1.0).astype(np.float32)


def in_grasp_window(curr_stage: int, expert_act: np.ndarray) -> bool:
    """Expert is closing its fingers on the stick (still S0, grip command > 0)."""
    return curr_stage == 0 and float(expert_act[3]) > 0.0


def rollout_episode(env, policy, task, ep_type: str, subtype: str, rng: np.random.Generator, camera_name: str):
    env.set_task(task)
    obs0 = env.reset().copy()
    obs = obs0.copy()

    detector = StickPushStageDetector()
    s0 = detector.reset(obs0, env)
    stick_init = obs0[4:7].copy()
    cont_init = obs0[11:14].copy()
    target_pos = env._target_pos.copy()

    frames = [env.render(offscreen=True, camera_name=camera_name)]
    stages = [s0]
    obj_pos_list = [obs0[11:14].copy()]
    stick_pos_list = [obs0[4:7].copy()]
    hand_pos_list = [obs0[:3].copy()]
    success_list = [0.0]

    # ---- Per-episode randomized parameters ----
    speed_scale = float(rng.uniform(0.45, 0.95))
    pause_start = int(rng.integers(2, 30))
    pause_len = int(rng.integers(4, 13))          # 4..12 steps
    noise_std = float(rng.uniform(0.02, 0.06))

    # neg_empty_grasp
    hover_h = float(rng.uniform(0.06, 0.10))
    swing_steps = int(rng.integers(3, 9))
    swing_amp = float(rng.uniform(0.03, 0.06))
    stop_short = float(rng.uniform(0.08, 0.12))
    empty_phase = 0
    swing_t = 0

    # neg_barehand_push
    push_z = float(rng.uniform(0.04, 0.12))
    push_dy = float(rng.uniform(-0.03, 0.03))
    bare_grip = float(rng.choice([-1.0, 1.0]))
    bare_scale = float(rng.uniform(0.6, 1.0))
    bare_phase = 0

    # neg_partial_stall
    advance_scale = float(rng.uniform(0.6, 1.0))
    post_entry_scale = float(rng.uniform(0.15, 0.4))  # slower push after S2 entry so 2-10 steps rarely reach success
    if subtype == "stall_s1":
        stall_trigger_stage, extra_steps = 1, int(rng.integers(3, 13))   # 3..12
    else:
        stall_trigger_stage, extra_steps = 2, int(rng.integers(2, 11))   # 2..10
    entered_t = None
    stalled = False
    stall_pos = None
    stall_grip = 0.7

    rand_act = np.zeros(4, dtype=np.float32)
    curr_stage = s0

    for rl_t in range(NUM_RL_STEPS):
        hand = obs[:3]
        if ep_type == "expert_clean":
            act = np.clip(policy.get_action(obs), -1.0, 1.0)

        elif ep_type == "expert_var_speed":
            raw_act = np.clip(policy.get_action(obs), -1.0, 1.0)
            if in_grasp_window(curr_stage, raw_act):
                # The expert's finger-closing is timed to its own descent speed; slowing/pausing
                # here makes the fingers close above the stick and pin it to the table.
                act = raw_act
            elif pause_start <= rl_t < pause_start + pause_len:
                # Pause but keep the expert's grip so a held stick is not dropped
                act = np.array([0.0, 0.0, 0.0, raw_act[3]], dtype=np.float32)
            else:
                act = raw_act.copy()
                # Speed scaling as a per-axis velocity cap: long moves slow down, while the
                # expert's fine P-control near the stick / kettle keeps full gain (a pure
                # multiplicative scale stalls the descent onto the stick under contact).
                act[:3] = np.clip(act[:3], -speed_scale, speed_scale) + rng.normal(0.0, noise_std, size=3)
                act = np.clip(act, -1.0, 1.0)

        elif ep_type == "neg_empty_grasp":
            stick_g = obs[4:7] + STICK_GRASP_OFFSET
            cont = obs[11:14]
            if subtype == "hover_swing":
                # Hover 6-10cm above the stick with open gripper, swing in the air, then fly to the kettle
                hover_pt = np.array([stick_g[0], stick_g[1], stick_init[2] + hover_h], dtype=np.float32)
                if empty_phase == 0:
                    des = hover_pt
                    if np.linalg.norm(hand - hover_pt) < 0.02:
                        empty_phase = 1
                elif empty_phase == 1:
                    ang = 2.0 * np.pi * swing_t / max(swing_steps, 1)
                    des = hover_pt + np.array([0.0, swing_amp * np.sin(ang), 0.0], dtype=np.float32)
                    swing_t += 1
                    if swing_t >= swing_steps:
                        empty_phase = 2
                else:
                    # Fly toward the kettle but stop short of it (no contact -> not a bare-hand push)
                    des = np.array([cont[0] - stop_short, cont[1], stick_init[2] + hover_h], dtype=np.float32)
                act = pd_action(hand, des, grip=-1.0)
            else:
                # "open_claw": mimic the expert approach/descent but never close the gripper,
                # then rise without the stick and carry the empty hand to the kettle
                above_pt = np.array([stick_g[0], stick_g[1], stick_init[2] + 0.13], dtype=np.float32)
                grasp_pt = np.array([stick_g[0], stick_g[1], stick_init[2] + 0.03], dtype=np.float32)
                if empty_phase == 0:
                    des = above_pt
                    if np.linalg.norm(hand[:2] - above_pt[:2]) < 0.02:
                        empty_phase = 1
                elif empty_phase == 1:
                    des = grasp_pt
                    if abs(hand[2] - grasp_pt[2]) < 0.02:
                        empty_phase = 2
                        swing_t = 0
                elif empty_phase == 2:
                    des = grasp_pt + np.array([0.0, 0.0, hover_h], dtype=np.float32)
                    swing_t += 1
                    if swing_t >= 3:
                        empty_phase = 3
                else:
                    des = np.array([stick_g[0], cont[1], stick_init[2] + hover_h], dtype=np.float32)
                    if abs(hand[1] - cont[1]) < 0.02:
                        des = np.array([cont[0] - stop_short, cont[1], stick_init[2] + hover_h], dtype=np.float32)
                act = pd_action(hand, des, grip=-1.0)

        elif ep_type == "neg_barehand_push":
            # Ignore the stick: go behind the kettle, drop to push height, shove it toward the target
            behind_hi = np.array([cont_init[0] - 0.10, cont_init[1] + push_dy, 0.22], dtype=np.float32)
            behind_lo = np.array([cont_init[0] - 0.10, cont_init[1] + push_dy, push_z], dtype=np.float32)
            goal_pt = np.array([target_pos[0], target_pos[1] + push_dy, push_z], dtype=np.float32)
            if bare_phase == 0:
                des = behind_hi
                if np.linalg.norm(hand[:2] - behind_hi[:2]) < 0.03:
                    bare_phase = 1
            elif bare_phase == 1:
                des = behind_lo
                if abs(hand[2] - push_z) < 0.02:
                    bare_phase = 2
            else:
                des = goal_pt
            act = pd_action(hand, des, grip=bare_grip, scale=bare_scale)

        elif ep_type == "neg_partial_stall":
            if (entered_t is None) and curr_stage >= stall_trigger_stage:
                entered_t = rl_t
            if (not stalled) and entered_t is not None and (rl_t - entered_t) >= extra_steps:
                stalled = True
                if subtype == "stall_s1":
                    # Lift the held stick and hang in the air
                    stall_pos = hand + np.array(
                        [rng.uniform(-0.03, 0.03), rng.uniform(-0.05, 0.05), rng.uniform(0.06, 0.12)],
                        dtype=np.float32,
                    )
                else:
                    # Withdraw the stick away from the kettle and hold still
                    stall_pos = hand + np.array(
                        [-rng.uniform(0.06, 0.12), rng.uniform(-0.03, 0.03), rng.uniform(0.0, 0.05)],
                        dtype=np.float32,
                    )
            if stalled:
                act = pd_action(hand, stall_pos, grip=stall_grip, p=8.0)
            else:
                act = np.clip(policy.get_action(obs), -1.0, 1.0)
                if not in_grasp_window(curr_stage, act):
                    cap = post_entry_scale if (entered_t is not None and subtype == "stall_s2") else advance_scale
                    act[:3] = np.clip(act[:3], -cap, cap)
                stall_grip = float(act[3]) if act[3] > 0 else 0.7

        elif ep_type == "neg_random_explore":
            # Smooth temporally-correlated random exploration (OU-like), same params as plate-slide
            rand_act[:3] = 0.7 * rand_act[:3] + rng.normal(0.0, 0.45, size=3)
            rand_act[3] = float(rng.choice([-1.0, 1.0]))
            act = np.clip(rand_act, -1.0, 1.0)

        else:
            raise ValueError(f"Unknown ep_type: {ep_type}")

        obs, info = step_action_repeat(env, act, repeat=ACTION_REPEAT)
        curr_stage = detector.get_stage(obs, info)

        frames.append(env.render(offscreen=True, camera_name=camera_name))
        stages.append(curr_stage)
        obj_pos_list.append(obs[11:14].copy())
        stick_pos_list.append(obs[4:7].copy())
        hand_pos_list.append(obs[:3].copy())
        success_list.append(float(info.get("success", 0.0)))

    return {
        "frames": np.asarray(frames, dtype=np.uint8),
        "stages": np.asarray(stages, dtype=np.int64),
        "obj_pos": np.asarray(obj_pos_list, dtype=np.float32),
        "stick_pos": np.asarray(stick_pos_list, dtype=np.float32),
        "hand_pos": np.asarray(hand_pos_list, dtype=np.float32),
        "target_pos": np.asarray(target_pos, dtype=np.float32),
        "success": np.asarray(success_list, dtype=np.float32),
    }


def full_progression(st: np.ndarray) -> bool:
    """S0 -> S1 -> S2 -> S3 all visited, with strictly increasing first-entry times."""
    firsts = []
    for k in range(1, NUM_STAGES):
        idx = np.where(st >= k)[0]
        if len(idx) == 0 or not np.any(st == k):
            return False
        firsts.append(int(idx[0]))
    return all(a < b for a, b in zip(firsts, firsts[1:]))


def accept(ep_type: str, subtype: str, ep: dict) -> bool:
    st, succ = ep["stages"], ep["success"]
    if ep_type == "expert_clean":
        return full_progression(st)
    if ep_type == "neg_empty_grasp":
        return int(st.max()) == 0
    if ep_type == "neg_barehand_push":
        return int(st.max()) == 0 and float(succ.max()) == 0.0
    if ep_type == "neg_partial_stall":
        if subtype == "stall_s1":
            return int(st.max()) == 1
        return int(st.max()) == 2 and float(succ.max()) == 0.0
    return True  # expert_var_speed / neg_random_explore: no filter


def subtype_schedule(ep_type: str, count: int) -> list[str]:
    if ep_type == "neg_partial_stall":
        half = count // 2
        return ["stall_s1"] * half + ["stall_s2"] * (count - half)
    if ep_type == "neg_empty_grasp":
        half = count // 2
        return ["hover_swing"] * half + ["open_claw"] * (count - half)
    return [ep_type] * count


def generate_split(split_name: str, env, policy, mt1, enc: CLIPViTB16Encoder, out_dir: Path, seed: int):
    rng = np.random.default_rng(seed)
    spec = TASK_SPECS[TASK_NAME]
    cfg = SPLIT_COUNTS[split_name]
    task_ids = cfg["task_ids"]

    keys = ("z", "stages", "obj", "stick", "hand", "tgt", "succ")
    buf = {k: [] for k in keys}
    ep_types_all, subtypes_all, task_ids_all = [], [], []

    total_eps = sum(cfg["counts"].values())
    done_eps = 0
    t_start = time.perf_counter()
    summary = {}

    for ep_type, count in cfg["counts"].items():
        type_stage_counts = np.zeros(NUM_STAGES, dtype=np.int64)
        max_stage_hist = np.zeros(NUM_STAGES, dtype=np.int64)
        attempts_total = 0
        tid_shifts = 0
        sub_list = subtype_schedule(ep_type, count)

        for i, subtype in enumerate(sub_list):
            ep = None
            # Try the assigned task id first; on persistent rejection fall back to the next ids (same split)
            for shift in range(len(task_ids)):
                tid = int(task_ids[(i + shift) % len(task_ids)])
                n_try = 1 if ep_type == "expert_clean" else MAX_ATTEMPTS_PER_TASK  # clean expert is deterministic
                for _ in range(n_try):
                    attempts_total += 1
                    cand = rollout_episode(env, policy, mt1.train_tasks[tid], ep_type, subtype, rng, spec.camera_name)
                    if accept(ep_type, subtype, cand):
                        ep = cand
                        break
                if ep is not None:
                    tid_shifts += int(shift > 0)
                    break
            if ep is None:
                raise RuntimeError(f"[{split_name}] could not generate a valid {ep_type}/{subtype} episode")

            z = enc.encode_images(ep["frames"], batch_size=64).cpu().numpy().astype(np.float32)
            buf["z"].append(z)
            buf["stages"].append(ep["stages"])
            buf["obj"].append(ep["obj_pos"])
            buf["stick"].append(ep["stick_pos"])
            buf["hand"].append(ep["hand_pos"])
            buf["tgt"].append(ep["target_pos"])
            buf["succ"].append(ep["success"])
            ep_types_all.append(ep_type)
            subtypes_all.append(subtype)
            task_ids_all.append(tid)

            for k in range(NUM_STAGES):
                type_stage_counts[k] += int((ep["stages"] == k).sum())
            max_stage_hist[int(ep["stages"].max())] += 1
            done_eps += 1

        elapsed = time.perf_counter() - t_start
        accept_rate = count / max(attempts_total, 1)
        summary[ep_type] = (count, type_stage_counts.tolist(), max_stage_hist.tolist(), accept_rate, tid_shifts)
        print(
            f"[{split_name:5s}] {ep_type:18s} ({count:2d} eps) | "
            f"frames(S0,S1,S2,S3)={type_stage_counts.tolist()} | max_stage hist(0..3)={max_stage_hist.tolist()} | "
            f"accept={accept_rate*100:5.1f}% tid_shift={tid_shifts} | {done_eps}/{total_eps} ({elapsed:.1f}s)",
            flush=True,
        )

    text_embs = enc.encode_texts(spec.instructions).cpu().numpy().astype(np.float32)
    out_path = out_dir / f"{TASK_NAME}_{split_name}.npz"
    np.savez_compressed(
        out_path,
        z_seq=np.stack(buf["z"], axis=0),              # (N, 64, 512)
        stages=np.stack(buf["stages"], axis=0),        # (N, 64)
        obj_pos=np.stack(buf["obj"], axis=0),          # (N, 64, 3)  container
        stick_pos=np.stack(buf["stick"], axis=0),      # (N, 64, 3)
        hand_pos=np.stack(buf["hand"], axis=0),        # (N, 64, 3)
        target_pos=np.stack(buf["tgt"], axis=0),       # (N, 3)
        success=np.stack(buf["succ"], axis=0),         # (N, 64)
        ep_types=np.asarray(ep_types_all),             # (N,)
        ep_subtypes=np.asarray(subtypes_all),          # (N,)
        task_ids=np.asarray(task_ids_all, dtype=np.int64),
        text_embs=text_embs,                           # (4, 512)
        instructions=np.asarray(spec.instructions),    # (4,)
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"==> Saved {out_path} ({size_mb:.1f} MB, N={len(ep_types_all)})\n", flush=True)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--overwrite", action="store_true", help="Allow overwriting existing stick-push-v2 npz files")
    args = ap.parse_args()

    out_dir = ROOT_DIR / "prm_data"
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        p = out_dir / f"{TASK_NAME}_{split}.npz"
        if p.exists() and not args.overwrite:
            raise FileExistsError(f"{p} exists; pass --overwrite to replace it")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP ViT-B/16 on {device} ...")
    enc = CLIPViTB16Encoder(device=device, model_name="ViT-B/16")
    print(f"Using backend: {enc.backend}")

    mt1 = metaworld.MT1(TASK_NAME)
    env = mt1.train_classes[TASK_NAME]()
    policy = SawyerStickPushV2Policy()

    seeds = {"train": 42, "val": 1042}
    for split in args.splits:
        generate_split(split, env, policy, mt1, enc, out_dir, seed=seeds[split])


if __name__ == "__main__":
    main()
