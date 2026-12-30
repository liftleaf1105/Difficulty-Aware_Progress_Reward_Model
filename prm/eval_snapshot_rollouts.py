"""Evaluate N rollouts of a trained RL snapshot.pt on a Meta-World task and export:
1. <task_name>_best_rollout_kinematics.csv : p_t, v_t = p_t - p_{t-1}, a_t = v_t - v_{t-1}
   for the rollout with the highest progress.
2. <task_name>_subtask_stats.csv           : mean & variance of success rate and timesteps
   needed for each subtask across the N rollouts.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT_DIR = Path(__file__).resolve().parents[1]
for p in (str(ROOT_DIR), str(ROOT_DIR / "RL")):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import torch
from suite import metaworld as mw_suite

from prm.hud_video import make_gt_stage_detector
from prm.rl_rewarder_v2 import DifficultyPRMRewarder


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rl-snapshot", type=str, required=True, help="Path to RL snapshot.pt")
    p.add_argument("--task-name", type=str, default="plate-slide-v2")
    p.add_argument("--gphi-ckpt", type=str, required=True, help="Path to g_phi checkpoint")
    p.add_argument("--ftheta-ckpt", type=str, required=True, help="Path to f_theta checkpoint")
    p.add_argument("--n-rollouts", type=int, default=10, help="Number of rollouts to evaluate (default: 10)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--out-dir", type=str, default="prm_vis")
    p.add_argument("--ema-alpha", type=float, default=0.7)
    p.add_argument("--fwd-frames", type=int, default=1)
    p.add_argument("--bwd-frames", type=int, default=2)
    p.add_argument("--fwd-done-frames", type=int, default=3)
    p.add_argument("--allow-done-regression", action="store_true")
    args = p.parse_args()
    if args.n_rollouts < 1:
        p.error("--n-rollouts must be at least 1")
    return args


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rewarder = DifficultyPRMRewarder(
        gphi_ckpt=args.gphi_ckpt,
        ftheta_ckpt=args.ftheta_ckpt,
        device=args.device,
        ema_alpha=args.ema_alpha,
        fwd_frames=args.fwd_frames,
        bwd_frames=args.bwd_frames,
        fwd_done_frames=args.fwd_done_frames,
        allow_done_regression=args.allow_done_regression,
        task_name=args.task_name,
    )
    dev = rewarder.device

    ck = torch.load(args.rl_snapshot, map_location=dev, weights_only=False)
    enc, act = ck["encoder"].to(dev).eval(), ck["actor"].to(dev).eval()

    K = rewarder.num_stages
    num_subtasks = K - 1

    best_rollout = None
    best_progress = -float("inf")

    subtask_success = [[] for _ in range(num_subtasks)]
    subtask_steps = [[] for _ in range(num_subtasks)]

    for i in range(args.n_rollouts):
        env, _ = mw_suite.make(args.task_name, frame_stack=3, action_repeat=2, seed=args.seed + i)
        raw_env = env
        while hasattr(raw_env, "_env"):
            raw_env = raw_env._env

        det = make_gt_stage_detector(args.task_name)
        ts = env.reset()
        obs0 = raw_env._get_obs()
        gt_stages = [det.reset(obs0, raw_env)]
        hand_pos_list = [obs0[:3].copy()]
        px_large = []
        goal_achieved = []

        while not ts.last():
            with torch.no_grad():
                o = torch.as_tensor(ts.observation["pixels"], dtype=torch.float32, device=dev).unsqueeze(0)
                a = act(enc(o), 0.1).mean.cpu().numpy()[0]
            ts = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
            px_large.append(ts.observation["pixels_large"])
            ga = float(ts.observation["goal_achieved"])
            goal_achieved.append(ga)
            obs_cur = raw_env._get_obs()
            hand_pos_list.append(obs_cur[:3].copy())
            gt_stages.append(det.get_stage(obs_cur, {"success": ga}))

        px_arr = np.asarray(px_large)
        rewarder.compute_episode_rewards(
            px_arr, np.asarray(goal_achieved, dtype=np.float32), 0, suc_signal=False
        )
        global_P = rewarder.last_diag["global_P"]
        p_max = float(np.max(global_P))
        if p_max > best_progress:
            best_progress = p_max
            best_rollout = (i, np.asarray(hand_pos_list, dtype=np.float64))

        gt_arr = np.asarray(gt_stages, dtype=np.int64)
        for k in range(num_subtasks):
            t_start_idx = np.where(gt_arr >= k)[0]
            t_end_idx = np.where(gt_arr >= k + 1)[0]
            succ = int(len(t_start_idx) > 0 and len(t_end_idx) > 0)
            subtask_success[k].append(succ)
            if succ:
                subtask_steps[k].append(int(t_end_idx[0] - t_start_idx[0]))

        print(f"Rollout {i + 1:02d}/{args.n_rollouts} | P_max={p_max:.4f} | GT max_stage={int(gt_arr.max())}")

    # 1. Best rollout 3D kinematics CSV: (x, y, z), (vx, vy, vz, v_norm), (ax, ay, az, a_norm)
    best_idx, pos_seq = best_rollout
    v_seq = np.zeros_like(pos_seq)
    if len(pos_seq) > 1:
        v_seq[1:] = pos_seq[1:] - pos_seq[:-1]
    a_seq = np.zeros_like(pos_seq)
    if len(v_seq) > 1:
        a_seq[1:] = v_seq[1:] - v_seq[:-1]
    v_norm = np.linalg.norm(v_seq, axis=-1)
    a_norm = np.linalg.norm(a_seq, axis=-1)

    kin_path = out_dir / f"{args.task_name}_best_rollout_kinematics.csv"
    with open(kin_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["t", "x", "y", "z", "vx", "vy", "vz", "v_norm", "ax", "ay", "az", "a_norm"])
        for t in range(len(pos_seq)):
            writer.writerow([
                t,
                f"{pos_seq[t, 0]:.6f}", f"{pos_seq[t, 1]:.6f}", f"{pos_seq[t, 2]:.6f}",
                f"{v_seq[t, 0]:.6f}", f"{v_seq[t, 1]:.6f}", f"{v_seq[t, 2]:.6f}", f"{v_norm[t]:.6f}",
                f"{a_seq[t, 0]:.6f}", f"{a_seq[t, 1]:.6f}", f"{a_seq[t, 2]:.6f}", f"{a_norm[t]:.6f}",
            ])
    print(f"Saved best rollout (#{best_idx}, P_max={best_progress:.4f}) kinematics -> {kin_path}")

    # 2. Subtask success rate & timesteps stats CSV
    stats_path = out_dir / f"{args.task_name}_subtask_stats.csv"
    with open(stats_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "subtask",
            "n_rollouts",
            "n_success",
            "success_rate_mean",
            "success_rate_var",
            "timesteps_mean",
            "timesteps_var",
        ])
        for k in range(num_subtasks):
            sr = np.asarray(subtask_success[k], dtype=np.float64)
            st = np.asarray(subtask_steps[k], dtype=np.float64)
            st_mean = f"{st.mean():.4f}" if len(st) > 0 else "nan"
            st_var = f"{st.var():.4f}" if len(st) > 0 else "nan"
            writer.writerow([
                f"S{k}->S{k+1}",
                args.n_rollouts,
                int(sr.sum()),
                f"{sr.mean():.4f}",
                f"{sr.var():.4f}",
                st_mean,
                st_var,
            ])
    print(f"Saved subtask stats -> {stats_path}")


if __name__ == "__main__":
    main()
