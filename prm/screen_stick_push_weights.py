from __future__ import annotations

import math, os, sys, time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import metaworld
from metaworld.policies import SawyerStickPushV2Policy

from prm.clip_encoder import CLIPViTB16Encoder

TASK_NAME = "stick-push-v2"
CAMERA_NAME = "corner"
ACTION_REPEAT = 2
NUM_RL_STEPS = 63  # matches MAX_PATH_LENGTH=125 with action_repeat=2


def get_stick_push_stage(obs, info, stick_init_z, container_init_pos, target_pos, init_c_dist, prev_grasped):
    """
    Physical 4-stage detector aligned with sawyer_stick_push_v2.py:
      0: approach & grasp stick
      1: carry stick to thermos/container (stick grasped & lifted >= 1.0cm)
      2: push container toward target (container moved closer to target by >= 1.5cm)
      3: done (official success > 0)
    """
    if float(info.get("success", 0.0)) > 0.0:
        return 3, True
    hand = obs[:3]
    stick = obs[4:7] + np.array([0.015, 0.0, 0.0], dtype=np.float32)
    container = obs[11:14]
    curr_c_dist = float(np.linalg.norm(container - target_pos))
    c_disp = float(np.linalg.norm(container - container_init_pos))
    grasped = prev_grasped or (
        float(np.linalg.norm(stick - hand)) < 0.04 and (float(stick[2]) - stick_init_z) > 0.01
    )
    if (init_c_dist - curr_c_dist) > 0.015 or c_disp > 0.02:
        return 2, grasped
    if grasped:
        return 1, True
    return 0, False


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    enc = CLIPViTB16Encoder(device=device, model_name="ViT-B/16")
    mt1 = metaworld.MT1(TASK_NAME)
    env = mt1.train_classes[TASK_NAME]()
    policy = SawyerStickPushV2Policy()

    n_eps = 20
    stats = {k: {"D": [], "L": [], "tau": [], "s": [], "steps": [], "disp": []} for k in range(3)}
    t0 = time.perf_counter()
    valid = 0

    for tid in range(n_eps):
        env.set_task(mt1.train_tasks[tid])
        obs = env.reset().copy()
        stick_init_z = float(obs[6])
        container_init = obs[11:14].copy()
        target_pos = env._target_pos.copy()
        init_c_dist = float(np.linalg.norm(container_init - target_pos))

        frames = [env.render(offscreen=True, camera_name=CAMERA_NAME)]
        stages = [0]
        grasped = False
        for _ in range(NUM_RL_STEPS):
            act = np.clip(policy.get_action(obs), -1.0, 1.0)
            info = {}
            for _ in range(ACTION_REPEAT):
                obs, _, _, info = env.step(act)
            st, grasped = get_stick_push_stage(
                obs, info, stick_init_z, container_init, target_pos, init_c_dist, grasped
            )
            frames.append(env.render(offscreen=True, camera_name=CAMERA_NAME))
            stages.append(st)

        st_arr = np.asarray(stages, dtype=np.int64)
        bounds = [0]
        ok = True
        for k in (1, 2, 3):
            idx = np.where(st_arr >= k)[0]
            if len(idx) == 0:
                ok = False
                break
            bounds.append(int(idx[0]))
        if not ok:
            print(f"  [skip tid={tid:02d}] unique stages={np.unique(st_arr).tolist()}")
            continue

        z = enc.encode_images(np.asarray(frames, dtype=np.uint8), batch_size=32).cpu().numpy().astype(np.float32)
        valid += 1
        for k in range(3):
            a, b = bounds[k], bounds[k + 1]
            if b <= a:
                continue
            seg = z[a : b + 1]
            disp = seg[-1] - seg[0]
            L = float(np.linalg.norm(seg[1:] - seg[:-1], axis=-1).sum())
            D = float(np.linalg.norm(disp))
            tau = L / max(D, 1e-6)
            s = D * math.log(1.0 + tau)
            stats[k]["D"].append(D)
            stats[k]["L"].append(L)
            stats[k]["tau"].append(tau)
            stats[k]["s"].append(s)
            stats[k]["steps"].append(b - a)
            stats[k]["disp"].append(disp)

    s_mean = np.array([np.mean(stats[k]["s"]) for k in range(3)], dtype=np.float32)
    w = s_mean / max(float(s_mean.sum()), 1e-8)
    u = np.concatenate([[0.0], np.cumsum(w[:-1])])

    print(f"\n=== {TASK_NAME} CLIP ViT-B/16 p.6 Difficulty Weights (valid={valid}/{n_eps}, {time.perf_counter()-t0:.1f}s) ===")
    for k in range(3):
        disps = np.stack(stats[k]["disp"], axis=0)
        vh = disps / (np.linalg.norm(disps, axis=-1, keepdims=True) + 1e-12)
        triu = (vh @ vh.T)[np.triu_indices(len(vh), k=1)]
        print(
            f"  Stage {k} | RL steps={np.mean(stats[k]['steps']):4.1f} | D={np.mean(stats[k]['D']):.4f} | "
            f"L={np.mean(stats[k]['L']):.4f} | tau={np.mean(stats[k]['tau']):.2f} | "
            f"s={s_mean[k]:.4f} | w_{k}={w[k]:.4f} | u_{k}={u[k]:.4f} | v_hat cos={triu.mean():.3f} (p10={np.percentile(triu,10):.3f})"
        )
    print(f"  Asymmetry ratio max(w)/min(w) = {w.max()/max(w.min(),1e-8):.2f}x  (vs Uniform 0.3333)")


if __name__ == "__main__":
    main()
