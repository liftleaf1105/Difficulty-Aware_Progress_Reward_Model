import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import metaworld
from metaworld.policies import SawyerPlateSlideV2Policy
from metaworld.policies.policy import move

from prm.clip_encoder import CLIPViTB16Encoder
from prm.task_specs import TASK_SPECS, PlateSlideStageDetector

TASK_NAME = "plate-slide-v2"
NUM_RL_STEPS = 63      # action_repeat=2 -> 126 phys steps, 64 frames (t=0..63)
ACTION_REPEAT = 2

SPLIT_COUNTS = {
    "train": {
        "task_ids": list(range(0, 40)),
        "counts": {
            "expert_clean": 32,
            "expert_var_speed": 48,
            "neg_empty_push": 32,
            "neg_partial_stall": 24,
            "neg_random_explore": 24,
        },
    },
    "val": {
        "task_ids": list(range(40, 50)),
        "counts": {
            "expert_clean": 8,
            "expert_var_speed": 12,
            "neg_empty_push": 8,
            "neg_partial_stall": 6,
            "neg_random_explore": 6,
        },
    },
}


def step_action_repeat(env, act, repeat=ACTION_REPEAT):
    obs = None
    info = {}
    for _ in range(repeat):
        obs, _, _, info = env.step(act)
    return obs, info


def rollout_episode(env, policy, task, ep_type: str, rng: np.random.Generator, camera_name: str):
    env.set_task(task)
    obs0 = env.reset().copy()
    obs = obs0.copy()

    detector = PlateSlideStageDetector()
    s0 = detector.reset(obs0, env)
    puck_init = obs0[4:7].copy()
    target_pos = env._target_pos.copy()

    frames = [env.render(offscreen=True, camera_name=camera_name)]
    stages = [s0]
    obj_pos_list = [obs0[4:7].copy()]
    hand_pos_list = [obs0[:3].copy()]
    success_list = [0.0]

    # Per-episode randomized parameters
    speed_scale = float(rng.uniform(0.45, 0.95))
    pause_start = int(rng.integers(2, 22))
    pause_len = int(rng.integers(4, 14))
    noise_std = float(rng.uniform(0.02, 0.08))

    hover_z = float(puck_init[2]) + float(rng.uniform(0.075, 0.115))
    lateral_bias = float(rng.choice([0.0, rng.uniform(-0.14, -0.09), rng.uniform(0.09, 0.14)]))
    empty_phase = 0

    stall_target_prog = float(rng.uniform(0.035, 0.135))
    stalled = False
    retreat_pos = None

    rand_act = np.zeros(4, dtype=np.float32)

    for rl_t in range(NUM_RL_STEPS):
        if ep_type == "expert_clean":
            act = np.clip(policy.get_action(obs), -1.0, 1.0)

        elif ep_type == "expert_var_speed":
            if pause_start <= rl_t < pause_start + pause_len:
                act = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32)
            else:
                raw_act = policy.get_action(obs)
                act = raw_act.copy()
                act[:3] = act[:3] * speed_scale + rng.normal(0.0, noise_std, size=3)
                act = np.clip(act, -1.0, 1.0)

        elif ep_type == "neg_empty_push":
            hand = obs[:3]
            behind_pt = np.array(
                [puck_init[0] + lateral_bias, puck_init[1] - 0.06, hover_z], dtype=np.float32
            )
            goal_pt = np.array(
                [target_pos[0] + lateral_bias * 0.5, 0.86, hover_z], dtype=np.float32
            )
            if empty_phase == 0:
                des = behind_pt + np.array([0.0, 0.0, 0.08], dtype=np.float32)
                if np.linalg.norm(hand[:2] - behind_pt[:2]) < 0.035:
                    empty_phase = 1
            elif empty_phase == 1:
                des = behind_pt
                if np.linalg.norm(hand - behind_pt) < 0.035:
                    empty_phase = 2
            else:
                des = goal_pt
            delta = move(hand, to_xyz=des, p=10.0) * float(rng.uniform(0.7, 1.0))
            act = np.clip(np.concatenate([delta, [-1.0]]), -1.0, 1.0)

        elif ep_type == "neg_partial_stall":
            curr_dist = float(np.linalg.norm(obs[4:7] - target_pos))
            prog = detector.init_dist - curr_dist
            if (not stalled) and prog >= stall_target_prog:
                stalled = True
                # Lift slightly or pull back so plate stays in Stage 1 without entering goal
                retreat_pos = obs[:3] + np.array(
                    [rng.uniform(-0.08, 0.08), -0.10, rng.uniform(0.06, 0.14)], dtype=np.float32
                )
            if stalled:
                delta = move(obs[:3], to_xyz=retreat_pos, p=8.0)
                act = np.clip(np.concatenate([delta, [-1.0]]), -1.0, 1.0)
            else:
                raw_act = policy.get_action(obs)
                act = raw_act.copy()
                act[:3] = act[:3] * float(rng.uniform(0.65, 1.0))
                act = np.clip(act, -1.0, 1.0)

        elif ep_type == "neg_random_explore":
            # Smooth temporally-correlated random exploration (OU-like)
            rand_act[:3] = 0.7 * rand_act[:3] + rng.normal(0.0, 0.45, size=3)
            rand_act[3] = float(rng.choice([-1.0, 1.0]))
            act = np.clip(rand_act, -1.0, 1.0)

        else:
            raise ValueError(f"Unknown ep_type: {ep_type}")

        obs, info = step_action_repeat(env, act, repeat=ACTION_REPEAT)
        st = detector.get_stage(obs, info)

        frames.append(env.render(offscreen=True, camera_name=camera_name))
        stages.append(st)
        obj_pos_list.append(obs[4:7].copy())
        hand_pos_list.append(obs[:3].copy())
        success_list.append(float(info.get("success", 0.0)))

    return {
        "frames": np.asarray(frames, dtype=np.uint8),
        "stages": np.asarray(stages, dtype=np.int64),
        "obj_pos": np.asarray(obj_pos_list, dtype=np.float32),
        "hand_pos": np.asarray(hand_pos_list, dtype=np.float32),
        "target_pos": np.asarray(target_pos, dtype=np.float32),
        "success": np.asarray(success_list, dtype=np.float32),
    }


def generate_split(split_name: str, env, policy, mt1, enc: CLIPViTB16Encoder, out_dir: Path, seed: int):
    rng = np.random.default_rng(seed)
    spec = TASK_SPECS[TASK_NAME]
    cfg = SPLIT_COUNTS[split_name]
    task_ids = cfg["task_ids"]

    z_all, stage_all, obj_all, hand_all, tgt_all, succ_all = [], [], [], [], [], []
    ep_types_all, task_ids_all = [], []

    total_eps = sum(cfg["counts"].values())
    done_eps = 0
    t_start = time.perf_counter()

    for ep_type, count in cfg["counts"].items():
        type_stage_counts = np.zeros(3, dtype=np.int64)
        for i in range(count):
            tid = int(task_ids[i % len(task_ids)])
            ep = rollout_episode(env, policy, mt1.train_tasks[tid], ep_type, rng, spec.camera_name)

            z = enc.encode_images(ep["frames"], batch_size=64).cpu().numpy().astype(np.float32)

            z_all.append(z)
            stage_all.append(ep["stages"])
            obj_all.append(ep["obj_pos"])
            hand_all.append(ep["hand_pos"])
            tgt_all.append(ep["target_pos"])
            succ_all.append(ep["success"])
            ep_types_all.append(ep_type)
            task_ids_all.append(tid)

            for k in range(3):
                type_stage_counts[k] += int((ep["stages"] == k).sum())
            done_eps += 1

        elapsed = time.perf_counter() - t_start
        print(
            f"[{split_name:5s}] {ep_type:18s} ({count:2d} eps) | "
            f"frames(S0,S1,S2)={type_stage_counts.tolist()} | "
            f"{done_eps}/{total_eps} ({elapsed:.1f}s)"
        )

    text_embs = enc.encode_texts(spec.instructions).cpu().numpy().astype(np.float32)
    out_path = out_dir / f"{TASK_NAME}_{split_name}.npz"
    np.savez_compressed(
        out_path,
        z_seq=np.stack(z_all, axis=0),               # (N, 64, 512)
        stages=np.stack(stage_all, axis=0),          # (N, 64)
        obj_pos=np.stack(obj_all, axis=0),           # (N, 64, 3)
        hand_pos=np.stack(hand_all, axis=0),         # (N, 64, 3)
        target_pos=np.stack(tgt_all, axis=0),        # (N, 3)
        success=np.stack(succ_all, axis=0),          # (N, 64)
        ep_types=np.asarray(ep_types_all),           # (N,)
        task_ids=np.asarray(task_ids_all, dtype=np.int64),
        text_embs=text_embs,                         # (3, 512)
        instructions=np.asarray(spec.instructions),  # (3,)
    )
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"==> Saved {out_path} ({size_mb:.1f} MB)\n")


def main():
    out_dir = ROOT_DIR / "prm_data"
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading CLIP ViT-B/16 on {device} ...")
    enc = CLIPViTB16Encoder(device=device, model_name="ViT-B/16")
    print(f"Using backend: {enc.backend}")

    mt1 = metaworld.MT1(TASK_NAME)
    env = mt1.train_classes[TASK_NAME]()
    policy = SawyerPlateSlideV2Policy()

    generate_split("train", env, policy, mt1, enc, out_dir, seed=42)
    generate_split("val", env, policy, mt1, enc, out_dir, seed=1042)


if __name__ == "__main__":
    main()
