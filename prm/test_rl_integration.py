import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
from metaworld.policies import SawyerPlateSlideV2Policy
from metaworld.policies.policy import move
import suite.metaworld as mw_suite

from prm.rl_rewarder import DifficultyPRMRewarder


def discounted_return(rewards: np.ndarray, gamma: float = 0.9) -> float:
    disc = gamma ** np.arange(len(rewards), dtype=np.float64)
    return float(np.sum(disc * rewards))


def run_wrapped_episode(env, policy, mode: str, rng: np.random.Generator):
    ts = env.reset()
    reset_frame_gt = ts.observation["pixels_large"][-3:].copy()
    obs0 = ts.observation["features"].copy()
    puck_init = obs0[4:7].copy()
    target_pos = env._target_pos.copy()

    pixels, goals = [], []
    empty_phase = 0
    hover_z = float(puck_init[2]) + 0.095
    rand_act = np.zeros(4, dtype=np.float32)

    while not ts.last():
        obs = ts.observation["features"]
        if mode == "expert":
            act = np.clip(policy.get_action(obs), -1.0, 1.0).astype(np.float32)
        elif mode == "empty_push":
            hand = obs[:3]
            behind_pt = np.array([puck_init[0], puck_init[1] - 0.06, hover_z], dtype=np.float32)
            goal_pt = np.array([target_pos[0], 0.86, hover_z], dtype=np.float32)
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
            delta = move(hand, to_xyz=des, p=10.0)
            act = np.clip(np.concatenate([delta, [-1.0]]), -1.0, 1.0).astype(np.float32)
        else:
            rand_act[:3] = 0.7 * rand_act[:3] + rng.normal(0.0, 0.45, size=3)
            rand_act[3] = float(rng.choice([-1.0, 1.0]))
            act = np.clip(rand_act, -1.0, 1.0).astype(np.float32)

        ts = env.step(act)
        pixels.append(ts.observation["pixels_large"])
        goals.append(float(ts.observation["goal_achieved"]))

    pixels = np.stack(pixels, axis=0)
    goals = np.asarray(goals, dtype=np.float32)
    return reset_frame_gt, pixels, goals


def main():
    rng = np.random.default_rng(123)
    env, _ = mw_suite.make(name="plate-slide-v2", frame_stack=3, action_repeat=2, seed=1)
    policy = SawyerPlateSlideV2Policy()

    rewarder = DifficultyPRMRewarder(
        gphi_ckpt=ROOT_DIR / "prm_ckpt/plate-slide-v2_gphi_best.pt",
        ftheta_ckpt=ROOT_DIR / "prm_ckpt/plate-slide-v2_ftheta_with_negproj.pt",
        device="cuda",
        ema_alpha=0.7,
        fwd_frames=1,
        bwd_frames=2,
        gamma_rl=0.9,
        gamma_pbrs=-1.0,
        reward_scale=1.0,
    )

    episodes = {}
    for mode in ("expert", "empty_push", "random"):
        f0_gt, px, goals = run_wrapped_episode(env, policy, mode, rng)
        rec = rewarder.reconstruct_episode_frames(px)
        f0_diff = int(np.abs(rec[0].astype(np.int32) - f0_gt.astype(np.int32)).max())
        assert f0_diff == 0, f"Frame 0 reconstruction mismatch! max_diff={f0_diff}"
        episodes[mode] = (px, goals)
        print(f"[Rollout] {mode:10s} | pixels={px.shape} | f0_reconstruct_err={f0_diff} | succ_steps={int(goals.sum())}")

    # Warmup GPU once
    rewarder.compute_episode_rewards(*episodes["expert"], suc_signal=False)

    for suc_signal in (True, False):
        rewarder.suc_scale = 0.0
        rewarder.computed_suc_scale = 0
        # Calibrate suc_scale on random + empty_push first (realistic RL start)
        if suc_signal:
            for m in ("random", "empty_push"):
                rewarder.compute_episode_rewards(*episodes[m], suc_signal=True)

        mode_name = "Shaping (suc_signal=True, gamma_pbrs=0.9)" if suc_signal else "Pure PRM (suc_signal=False, gamma_pbrs=1.0)"
        print(f"\n=== {mode_name} ===")
        print(f"  {'ep_type':10s} | {'max_st':6s} | {'P_end':6s} | {'P_max':6s} | {'disc_R(g=0.9)':13s} | {'sum(r)':8s} | {'ms':6s}")
        for m in ("expert", "empty_push", "random"):
            t0 = time.perf_counter()
            r, val, raw_r, bonus = rewarder.compute_episode_rewards(*episodes[m], suc_signal=suc_signal)
            ms = (time.perf_counter() - t0) * 1000.0
            d = rewarder.last_diag
            disc_r = discounted_return(r, gamma=0.9)
            print(
                f"  {m:10s} | {d['max_stage']:6d} | {d['P_end']:6.3f} | {d['P_max']:6.3f} | "
                f"{disc_r:+13.4f} | {float(r.sum()):+8.3f} | {ms:6.1f}"
            )


if __name__ == "__main__":
    main()
