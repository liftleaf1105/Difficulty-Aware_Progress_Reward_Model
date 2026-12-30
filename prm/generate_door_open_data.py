"""
Offline data collection for the door-open-v2 (K=3) Difficulty-Aware PRM.

Aligned with RL/suite/metaworld.py and prm/generate_plate_slide_data.py:
- metaworld.ML1("door-open-v2", seed=0), camera_name="corner3", offscreen=True, no flip
- action_repeat=2, MAX_PATH_LENGTH=125 -> NUM_RL_STEPS=63 -> 64 frames (t=0..63)
- Strict unseen-task split: task_ids 0..39 -> train, 40..49 -> val.
Output: prm_data/door-open-v2_{train,val}.npz
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import cv2
import metaworld
import numpy as np
import torch
from metaworld.policies.sawyer_door_open_v2_policy import SawyerDoorOpenV2Policy

from prm.clip_encoder import CLIPViTB16Encoder
from prm.task_specs import DoorOpenStageDetector, TASK_SPECS

TASK_NAME = "door-open-v2"
MAX_PHYS_STEPS = 125
ACTION_REPEAT = 2
NUM_RL_STEPS = (MAX_PHYS_STEPS + ACTION_REPEAT - 1) // ACTION_REPEAT  # 63 -> 64 frames
MAX_ATTEMPTS_PER_TASK = 12

SPLIT_COUNTS = {
    "train": {
        "task_ids": list(range(0, 40)),
        "counts": {
            "expert_clean": 40,
            "expert_var_speed": 40,
            "neg_empty_pull": 40,
            "neg_partial_stall": 40,
            "neg_random_explore": 30,
        },
    },
    "val": {
        "task_ids": list(range(40, 50)),
        "counts": {
            "expert_clean": 10,
            "expert_var_speed": 10,
            "neg_empty_pull": 10,
            "neg_partial_stall": 10,
            "neg_random_explore": 10,
        },
    },
}


def pd_action(hand: np.ndarray, des: np.ndarray, grip: float, p: float = 10.0) -> np.ndarray:
    delta = (des - hand) * p
    return np.clip(np.concatenate([delta, [grip]]), -1.0, 1.0).astype(np.float32)


def step_action_repeat(env, act: np.ndarray, repeat: int = ACTION_REPEAT):
    info = {}
    obs = None
    for _ in range(repeat):
        out = env.step(act)
        obs = out[0]
        info = out[-1]
    return obs, info


def render_224(env, camera_name: str) -> np.ndarray:
    frame = env.render(offscreen=True, camera_name=camera_name)
    return cv2.resize(frame, (224, 224), interpolation=cv2.INTER_CUBIC)


def build_subtypes(ep_type: str, count: int) -> list[str]:
    if ep_type == "neg_empty_pull":
        pool = ["high_arc", "front_sweep", "near_hover_wobble"]
        return [pool[i % len(pool)] for i in range(count)]
    if ep_type == "neg_partial_stall":
        half = count // 2
        return ["stall_hold"] * half + ["stall_retreat"] * (count - half)
    if ep_type == "neg_random_explore":
        n_lunge = max(1, count // 3)
        return ["cam_lunge"] * n_lunge + ["ws_wander"] * (count - n_lunge)
    return [ep_type] * count


def rollout_episode(env, policy, task, ep_type: str, subtype: str, rng: np.random.Generator, camera_name: str):
    env.set_task(task)
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    obs = obs.copy()

    detector = DoorOpenStageDetector()
    s0 = detector.reset(obs, env)
    hand0 = obs[:3].copy()
    obj0 = obs[4:7].copy()
    target_pos = np.asarray(env._target_pos, dtype=np.float32).copy()
    init_dist = float(np.linalg.norm(obj0 - target_pos))

    # Pre-sample episode-level parameters
    speed_scale = float(rng.uniform(0.55, 0.95))
    pause_t = int(rng.integers(6, 26))
    pause_len = int(rng.integers(0, 8))

    # neg_empty_pull parameters
    z_lift = float(rng.uniform(0.11, 0.21))
    y_front = float(rng.uniform(-0.18, -0.10))
    arc_t1 = int(rng.integers(14, 24))
    arc_t2 = int(rng.integers(38, 52))
    hover_off = np.array(
        [rng.uniform(-0.07, 0.03), rng.uniform(-0.09, -0.02), rng.uniform(0.08, 0.16)],
        dtype=np.float32,
    )

    # neg_partial_stall parameters (full open is ~0.50m)
    stall_prog = float(rng.uniform(0.06, 0.34))
    stall_speed = float(rng.uniform(0.65, 1.0))
    stalled = False
    stall_anchor: np.ndarray | None = None

    # neg_random_explore parameters
    sim = getattr(env, "sim", None)
    model = sim.model if sim is not None else env.model
    data = sim.data if sim is not None else env.data
    cid = model.camera_name2id(camera_name)
    cpos = np.asarray(data.cam_xpos[cid], dtype=np.float32).copy()
    cvec = cpos - hand0
    cvec = cvec / max(float(np.linalg.norm(cvec)), 1e-6)
    lunge_tgt = np.clip(
        hand0 + rng.uniform(0.28, 0.42) * cvec + rng.uniform(-0.05, 0.05, size=3),
        [-0.35, 0.38, 0.18],
        [0.35, 0.88, 0.46],
    ).astype(np.float32)
    wp_list = [
        np.array([rng.uniform(-0.32, 0.32), rng.uniform(0.40, 0.84), rng.uniform(0.18, 0.44)], dtype=np.float32)
        for _ in range(3)
    ]
    rand_grip = float(rng.choice([-1.0, 1.0]))

    frames = [render_224(env, camera_name)]
    stages = [s0]
    obj_pos_list = [obs[4:7].copy()]
    hand_pos_list = [obs[:3].copy()]
    success_list = [0.0]

    phys_t = 0
    for rl_t in range(NUM_RL_STEPS):
        hand = obs[:3]
        obj = obs[4:7]
        prog = init_dist - float(np.linalg.norm(obj - target_pos))

        if ep_type == "expert_clean":
            act = np.clip(policy.get_action(obs), -1.0, 1.0).astype(np.float32)

        elif ep_type == "expert_var_speed":
            if pause_t <= rl_t < pause_t + pause_len:
                act = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            else:
                raw = np.clip(policy.get_action(obs), -1.0, 1.0).astype(np.float32)
                act = raw.copy()
                act[:3] *= speed_scale

        elif ep_type == "neg_empty_pull":
            jitter = rng.uniform(-0.015, 0.015, size=3).astype(np.float32)
            if subtype == "high_arc":
                p1 = obj0 + np.array([0.0, -0.02, z_lift], dtype=np.float32)
                p2 = target_pos + np.array([0.0, 0.0, z_lift], dtype=np.float32)
                if rl_t < arc_t1:
                    des, g = p1, -1.0
                else:
                    alpha = min(1.0, (rl_t - arc_t1) / max(1, arc_t2 - arc_t1))
                    des, g = (1.0 - alpha) * p1 + alpha * p2, 1.0
                act = pd_action(hand, des + jitter, grip=g, p=10.0)
            elif subtype == "front_sweep":
                p1 = obj0 + np.array([0.0, y_front, rng.uniform(0.0, 0.06)], dtype=np.float32)
                p2 = target_pos + np.array([0.0, y_front, 0.04], dtype=np.float32)
                if rl_t < arc_t1:
                    des, g = p1, -1.0
                else:
                    alpha = min(1.0, (rl_t - arc_t1) / max(1, arc_t2 - arc_t1))
                    des, g = (1.0 - alpha) * p1 + alpha * p2, 1.0
                act = pd_action(hand, des + jitter, grip=g, p=10.0)
            else:  # near_hover_wobble
                des = obj0 + hover_off + rng.uniform(-0.035, 0.035, size=3).astype(np.float32)
                act = pd_action(hand, des, grip=float(rng.choice([-1.0, 1.0])), p=9.0)

        elif ep_type == "neg_partial_stall":
            if (not stalled) and prog >= stall_prog:
                stalled = True
                if subtype == "stall_hold":
                    stall_anchor = hand.copy()
                else:
                    stall_anchor = hand + np.array(
                        [rng.uniform(-0.06, 0.06), rng.uniform(-0.14, -0.06), rng.uniform(0.10, 0.20)],
                        dtype=np.float32,
                    )
            if stalled and stall_anchor is not None:
                jitter = rng.uniform(-0.015, 0.015, size=3).astype(np.float32)
                g = 1.0 if subtype == "stall_hold" else -1.0
                act = pd_action(hand, stall_anchor + jitter, grip=g, p=8.0)
            else:
                raw = np.clip(policy.get_action(obs), -1.0, 1.0).astype(np.float32)
                act = raw.copy()
                act[:3] *= stall_speed

        elif ep_type == "neg_random_explore":
            if subtype == "cam_lunge":
                lift_pt = np.array([hand0[0], hand0[1], max(float(hand0[2]) + 0.14, 0.30)], dtype=np.float32)
                des = lift_pt if rl_t < 6 else lunge_tgt + rng.uniform(-0.04, 0.04, size=3).astype(np.float32)
                act = pd_action(hand, des, grip=rand_grip, p=10.0)
            else:
                wp = wp_list[min(2, rl_t // 21)]
                des = wp + rng.uniform(-0.03, 0.03, size=3).astype(np.float32)
                act = pd_action(hand, des, grip=rand_grip, p=9.0)
        else:
            raise ValueError(f"Unknown ep_type: {ep_type}")

        rep = min(ACTION_REPEAT, MAX_PHYS_STEPS - phys_t)
        obs, info = step_action_repeat(env, act, repeat=rep)
        phys_t += rep
        curr_stage = detector.get_stage(obs, info)

        frames.append(render_224(env, camera_name))
        stages.append(curr_stage)
        obj_pos_list.append(obs[4:7].copy())
        hand_pos_list.append(obs[:3].copy())
        success_list.append(float(info.get("success", 0.0)))

    return {
        "frames": np.stack(frames, axis=0),                        # (64, 224, 224, 3) uint8
        "stages": np.asarray(stages, dtype=np.int64),              # (64,)
        "obj_pos": np.asarray(obj_pos_list, dtype=np.float32),     # (64, 3)
        "hand_pos": np.asarray(hand_pos_list, dtype=np.float32),   # (64, 3)
        "success": np.asarray(success_list, dtype=np.float32),     # (64,)
    }


def accept(ep_type: str, ep: dict) -> bool:
    st = ep["stages"]
    if ep_type in ("expert_clean", "expert_var_speed"):
        return int((st == 0).sum()) >= 3 and int((st == 1).sum()) >= 3 and int((st == 2).sum()) >= 3
    if ep_type in ("neg_empty_pull", "neg_random_explore"):
        return int(st.max()) == 0
    if ep_type == "neg_partial_stall":
        return int((st == 1).sum()) >= 5 and int(st.max()) == 1
    return True


def generate_split(split_name: str, env, policy, ml1, enc: CLIPViTB16Encoder, out_dir: Path, seed: int):
    t0 = time.time()
    spec = TASK_SPECS[TASK_NAME]
    cfg = SPLIT_COUNTS[split_name]
    task_ids = cfg["task_ids"]
    rng = np.random.default_rng(seed)

    z_all, st_all, obj_all, hand_all, suc_all = [], [], [], [], []
    ep_types_all, ep_subtypes_all, task_ids_all = [], [], []

    for ep_type, count in cfg["counts"].items():
        subtypes = build_subtypes(ep_type, count)
        attempts_total = 0
        tid_shifts = 0
        type_stages = []

        for i in range(count):
            subtype = subtypes[i]
            ep = None
            chosen_tid = task_ids[i % len(task_ids)]
            for shift in range(len(task_ids)):
                tid = int(task_ids[(i + shift) % len(task_ids)])
                n_try = 1 if ep_type == "expert_clean" else MAX_ATTEMPTS_PER_TASK
                for _ in range(n_try):
                    attempts_total += 1
                    cand = rollout_episode(env, policy, ml1.train_tasks[tid], ep_type, subtype, rng, spec.camera_name)
                    if accept(ep_type, cand):
                        ep = cand
                        chosen_tid = tid
                        break
                if ep is not None:
                    tid_shifts += int(shift > 0)
                    break
            if ep is None:
                raise RuntimeError(f"Failed to generate valid episode for {split_name}/{ep_type}/{subtype}")

            chw = np.transpose(ep["frames"], (0, 3, 1, 2))
            with torch.no_grad():
                z = enc.encode_images(chw, batch_size=64).cpu().numpy().astype(np.float32)

            z_all.append(z)
            st_all.append(ep["stages"])
            obj_all.append(ep["obj_pos"])
            hand_all.append(ep["hand_pos"])
            suc_all.append(ep["success"])
            ep_types_all.append(ep_type)
            ep_subtypes_all.append(subtype)
            task_ids_all.append(chosen_tid)
            type_stages.append(ep["stages"])

        flat = np.concatenate(type_stages)
        dist = [int((flat == k).sum()) for k in range(len(spec.instructions))]
        print(
            f"[{split_name:5s}] {ep_type:18s} ({count:2d} eps) | attempts={attempts_total:3d} shifts={tid_shifts:2d} | "
            f"stage_frames(S0,S1,S2)={dist}",
            flush=True,
        )

    text_embs = enc.encode_texts(spec.instructions).cpu().numpy().astype(np.float32)
    out_path = out_dir / f"{TASK_NAME}_{split_name}.npz"
    np.savez_compressed(
        out_path,
        z_seq=np.stack(z_all, axis=0),
        stages=np.stack(st_all, axis=0),
        text_embs=text_embs,
        ep_types=np.asarray(ep_types_all),
        ep_subtypes=np.asarray(ep_subtypes_all),
        task_ids=np.asarray(task_ids_all, dtype=np.int64),
        instructions=np.asarray(spec.instructions),
        obj_pos=np.stack(obj_all, axis=0),
        hand_pos=np.stack(hand_all, axis=0),
        success=np.stack(suc_all, axis=0),
    )
    print(f"Saved {out_path} ({len(z_all)} eps, shape={np.stack(z_all).shape}) in {time.time() - t0:.1f}s\n", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out_dir", type=Path, default=ROOT_DIR / "prm_data")
    p.add_argument("--device", type=str, default="cuda")
    args = p.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    ml1 = metaworld.ML1(TASK_NAME, seed=0)
    env = ml1.train_classes[TASK_NAME]()
    policy = SawyerDoorOpenV2Policy()
    enc = CLIPViTB16Encoder(device=args.device)

    generate_split("train", env, policy, ml1, enc, args.out_dir, seed=100)
    generate_split("val", env, policy, ml1, enc, args.out_dir, seed=200)


if __name__ == "__main__":
    main()
