"""
[REWRITTEN VERSION - not the original code]
door-open-v2: add `neg_low_near_door` hard negatives to the offline data and retrain g_phi
-> prm_ckpt/door-open-v2_gphi_aug.pt (the g_phi used by every door-open RL run).

Why this is a rewrite
---------------------
door-open-v2_gphi_aug.pt was trained on prm_data/door-open-v2_{train,val}.npz =
(v1 data from generate_door_open_data.py) + 40 / 10 `neg_low_near_door` episodes.
The code that generated those episodes was never committed and could not be recovered
(not in git history, shell history or agent logs). This script re-implements it from the
recorded data (ep_subtypes + hand_pos / obj_pos trajectories) and the existing pipeline
conventions (generate_door_open_data.py rollout + CLIP encoding, train_gphi.py
selection penalty on neg_low_near_door). Re-generated data / checkpoints are therefore
NOT bit-identical to the originals; the behaviour statistics below are matched instead
(`--report` prints the same statistics for the newly generated episodes).

Recorded behaviour of the original episodes (hand minus initial handle position, metres)
  all subtypes    : hand drops to handle height and stays low; GT stage stays 0,
                    door moves < 2 cm, success = 0 (the "low, hugging the door" failure
                    mode where the old gphi_best.pt jumped to S1 online)
  low_park_beside : park beside / in front of the handle at ~(-0.05, -0.08, 0.00), hold
  low_touch_closed: rest against the handle front at ~(-0.06, -0.02, 0.00), door closed
  low_sweep_closed: reach ~(-0.05, -0.09, -0.015) by t~16, then sweep low along -x/-y
                    (a fake "pull" arc) to ~(-0.13..-0.18, -0.12..-0.14) and hold
  layout          : subtypes cycle park/touch/sweep; task_ids follow 0..39 (train) and
                    40..49 (val); episodes are inserted right after neg_empty_pull.

Pure-offline pipeline (repo root)
---------------------------------
  python prm/generate_door_open_data.py                        # v1 data  -> prm_data/door-open-v2_{train,val}.npz
  python prm/train_ftheta.py --task_name door-open-v2 --include_neg_proj \
      --ckpt_path prm_ckpt/door-open-v2_ftheta_with_negproj.pt  # f_theta (trained on v1 data, as originally)
  python prm/augment_and_retrain_door_open_gphi.py              # -> *_v1.npz backup, augmented {train,val}.npz,
                                                                #    prm_ckpt/door-open-v2_gphi_aug.pt
Re-running is idempotent: the base is always the *_v1.npz backup (or the current file with
any existing neg_low_near_door episodes stripped).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import metaworld
import numpy as np
import torch

from prm.clip_encoder import CLIPViTB16Encoder
from prm.generate_door_open_data import (
    ACTION_REPEAT,
    MAX_ATTEMPTS_PER_TASK,
    MAX_PHYS_STEPS,
    NUM_RL_STEPS,
    TASK_NAME,
    pd_action,
    render_224,
    step_action_repeat,
)
from prm.task_specs import DoorOpenStageDetector, TASK_SPECS

EP_TYPE = "neg_low_near_door"
SUBTYPES = ["low_park_beside", "low_touch_closed", "low_sweep_closed"]
SPLITS = {
    "train": {"task_ids": list(range(0, 40)), "count": 40, "seed": 300},
    "val": {"task_ids": list(range(40, 50)), "count": 10, "seed": 400},
}
# Acceptance thresholds (all original episodes satisfy them).
MAX_DOOR_DISP = 0.02      # handle displacement from its initial position (m)
TOUCH_MAX_MIN_DIST = 0.09  # low_touch_closed must actually get close to the handle
ARRAY_KEYS = ["z_seq", "stages", "ep_types", "ep_subtypes", "task_ids", "obj_pos", "hand_pos", "success"]


def rollout_low_near_door(env, task, subtype: str, rng: np.random.Generator, camera_name: str) -> dict:
    env.set_task(task)
    obs = env.reset()
    if isinstance(obs, tuple):
        obs = obs[0]
    obs = obs.copy()

    detector = DoorOpenStageDetector()
    s0 = detector.reset(obs, env)
    handle0 = obs[4:7].copy()

    # Offset ranges = mean +/- ~1.5 std of the ORIGINAL train episodes (val was not used for tuning).
    if subtype == "low_park_beside":
        dz = float(rng.uniform(-0.02, 0.025))
        off1 = np.array([rng.uniform(-0.12, 0.02), rng.uniform(-0.12, -0.04), dz], dtype=np.float32)
        off2, t1, t2 = off1, NUM_RL_STEPS, NUM_RL_STEPS
    elif subtype == "low_touch_closed":
        dz = float(rng.uniform(-0.02, 0.02))
        off1 = np.array([rng.uniform(-0.10, -0.02), rng.uniform(-0.06, 0.0), dz], dtype=np.float32)
        off2, t1, t2 = off1, NUM_RL_STEPS, NUM_RL_STEPS
    elif subtype == "low_sweep_closed":
        dz = float(rng.uniform(-0.04, 0.01))
        off1 = np.array([rng.uniform(-0.09, -0.01), rng.uniform(-0.11, -0.05), dz], dtype=np.float32)
        off2 = np.array([rng.uniform(-0.20, -0.07), rng.uniform(-0.16, -0.07), dz], dtype=np.float32)
        t1, t2 = int(rng.integers(12, 19)), int(rng.integers(36, 49))
    else:
        raise ValueError(f"Unknown subtype: {subtype}")
    grip = float(rng.choice([-1.0, 1.0]))
    gain = float(rng.uniform(8.0, 10.0))

    frames = [render_224(env, camera_name)]
    stages = [s0]
    obj_pos_list = [obs[4:7].copy()]
    hand_pos_list = [obs[:3].copy()]
    success_list = [0.0]

    phys_t = 0
    for rl_t in range(NUM_RL_STEPS):
        alpha = 0.0 if rl_t < t1 else min(1.0, (rl_t - t1) / max(1, t2 - t1))
        des = handle0 + (1.0 - alpha) * off1 + alpha * off2
        des = des + rng.uniform(-0.012, 0.012, size=3).astype(np.float32)
        act = pd_action(obs[:3], des, grip=grip, p=gain)

        rep = min(ACTION_REPEAT, MAX_PHYS_STEPS - phys_t)
        obs, info = step_action_repeat(env, act, repeat=rep)
        phys_t += rep

        frames.append(render_224(env, camera_name))
        stages.append(detector.get_stage(obs, info))
        obj_pos_list.append(obs[4:7].copy())
        hand_pos_list.append(obs[:3].copy())
        success_list.append(float(info.get("success", 0.0)))

    return {
        "frames": np.stack(frames, axis=0),
        "stages": np.asarray(stages, dtype=np.int64),
        "obj_pos": np.asarray(obj_pos_list, dtype=np.float32),
        "hand_pos": np.asarray(hand_pos_list, dtype=np.float32),
        "success": np.asarray(success_list, dtype=np.float32),
    }


def accept(subtype: str, ep: dict) -> bool:
    if int(ep["stages"].max()) != 0 or float(ep["success"].max()) > 0.0:
        return False
    if float(np.linalg.norm(ep["obj_pos"] - ep["obj_pos"][:1], axis=-1).max()) >= MAX_DOOR_DISP:
        return False
    if subtype == "low_touch_closed":
        return float(np.linalg.norm(ep["hand_pos"] - ep["obj_pos"], axis=-1).min()) < TOUCH_MAX_MIN_DIST
    return True


def generate_new(split: str, env, ml1, enc, camera_name: str, count: int) -> dict:
    cfg = SPLITS[split]
    task_ids = cfg["task_ids"]
    rng = np.random.default_rng(cfg["seed"])
    out = {k: [] for k in ARRAY_KEYS}
    attempts = shifts = 0
    t0 = time.time()
    for i in range(count):
        subtype = SUBTYPES[i % len(SUBTYPES)]
        ep, chosen = None, None
        for shift in range(len(task_ids)):
            tid = int(task_ids[(i + shift) % len(task_ids)])
            for _ in range(MAX_ATTEMPTS_PER_TASK):
                attempts += 1
                cand = rollout_low_near_door(env, ml1.train_tasks[tid], subtype, rng, camera_name)
                if accept(subtype, cand):
                    ep, chosen = cand, tid
                    break
            if ep is not None:
                shifts += int(shift > 0)
                break
        if ep is None:
            raise RuntimeError(f"Failed to generate a valid {split}/{EP_TYPE}/{subtype} episode")
        chw = np.transpose(ep["frames"], (0, 3, 1, 2))
        with torch.no_grad():
            z = enc.encode_images(chw, batch_size=64).cpu().numpy().astype(np.float32)
        out["z_seq"].append(z)
        out["stages"].append(ep["stages"])
        out["ep_types"].append(EP_TYPE)
        out["ep_subtypes"].append(subtype)
        out["task_ids"].append(chosen)
        out["obj_pos"].append(ep["obj_pos"])
        out["hand_pos"].append(ep["hand_pos"])
        out["success"].append(ep["success"])
    print(f"[{split:5s}] {EP_TYPE} ({count} eps) | attempts={attempts} shifts={shifts} | {time.time() - t0:.1f}s",
          flush=True)
    return {k: np.asarray(v) if k in ("ep_types", "ep_subtypes") else np.stack(v) for k, v in out.items()}


def load_base(data_dir: Path, split: str) -> dict:
    """v1 split: the *_v1.npz backup if present, else the current file minus neg_low_near_door."""
    v1 = data_dir / f"{TASK_NAME}_{split}_v1.npz"
    cur = data_dir / f"{TASK_NAME}_{split}.npz"
    src = v1 if v1.exists() else cur
    if not src.exists():
        sys.exit(f"[error] missing {cur}\n        -> run: python prm/generate_door_open_data.py")
    d = dict(np.load(src, allow_pickle=True))
    keep = np.asarray(d["ep_types"]).astype(str) != EP_TYPE
    if not keep.all():
        print(f"  {src.name}: stripping {int((~keep).sum())} existing {EP_TYPE} episodes", flush=True)
    for k in ARRAY_KEYS:
        d[k] = d[k][keep]
    return d, src


def merge(base: dict, new: dict) -> dict:
    """Insert new episodes right after the last neg_empty_pull (same layout as the original files)."""
    et = np.asarray(base["ep_types"]).astype(str)
    pos = int(np.where(et == "neg_empty_pull")[0].max()) + 1 if (et == "neg_empty_pull").any() else len(et)
    merged = dict(base)
    for k in ARRAY_KEYS:
        a, b = np.asarray(base[k]), np.asarray(new[k])
        if a.dtype.kind in "US" or b.dtype.kind in "US":  # let numpy pick a wide-enough string dtype
            a, b = a.astype(str), b.astype(str)
        else:
            b = b.astype(a.dtype)
        merged[k] = np.concatenate([a[:pos], b, a[pos:]], axis=0)
    return merged


def report(tag: str, d: dict):
    et = np.asarray(d["ep_types"]).astype(str)
    sub = np.asarray(d["ep_subtypes"]).astype(str)
    print(f"--- {tag}: {EP_TYPE} statistics (hand - initial handle, m) ---")
    for s in SUBTYPES:
        idx = np.where((et == EP_TYPE) & (sub == s))[0]
        if len(idx) == 0:
            continue
        h, o = d["hand_pos"][idx], d["obj_pos"][idx]
        rel = h - o[:, :1]
        door = np.linalg.norm(o - o[:, :1], axis=-1).max(1)
        mind = np.linalg.norm(h - o, axis=-1).min(1)
        print(f"  {s:17s} n={len(idx):2d} | t16={rel[:, 16].mean(0).round(3)} t63={rel[:, 63].mean(0).round(3)} "
              f"| door_disp max={door.max():.3f} | min_dist={mind.mean():.3f} "
              f"| stage_max={int(d['stages'][idx].max())} success={float(d['success'][idx].max()):.0f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=Path, default=ROOT_DIR / "prm_data", help="where the v1 split npz live")
    p.add_argument("--out_dir", type=Path, default=None, help="where augmented npz are written (default: data_dir)")
    p.add_argument("--ckpt_path", type=Path, default=ROOT_DIR / "prm_ckpt" / f"{TASK_NAME}_gphi_aug.pt")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n_train", type=int, default=SPLITS["train"]["count"])
    p.add_argument("--n_val", type=int, default=SPLITS["val"]["count"])
    p.add_argument("--epochs", type=int, default=80, help="passed to train_gphi.py")
    p.add_argument("--skip_data", action="store_true", help="reuse the augmented npz in out_dir, only retrain")
    p.add_argument("--skip_train", action="store_true", help="only generate / merge data")
    p.add_argument("--report", action="store_true", help="print trajectory statistics of the new episodes")
    args = p.parse_args()
    out_dir = args.out_dir or args.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_data:
        ml1 = metaworld.ML1(TASK_NAME, seed=0)
        env = ml1.train_classes[TASK_NAME]()
        enc = CLIPViTB16Encoder(device=args.device)
        cam = TASK_SPECS[TASK_NAME].camera_name
        for split, n in (("train", args.n_train), ("val", args.n_val)):
            base, src = load_base(args.data_dir, split)
            v1_backup = out_dir / f"{TASK_NAME}_{split}_v1.npz"
            if not v1_backup.exists():
                np.savez_compressed(v1_backup, **base)
                print(f"  saved v1 backup {v1_backup} ({len(base['z_seq'])} eps)", flush=True)
            new = generate_new(split, env, ml1, enc, cam, n)
            if args.report:
                report(f"{split} (rewritten)", new)
            merged = merge(base, new)
            out_path = out_dir / f"{TASK_NAME}_{split}.npz"
            np.savez_compressed(out_path, **merged)
            print(f"Saved {out_path} ({len(merged['z_seq'])} eps = {len(base['z_seq'])} v1 + {n} {EP_TYPE})\n",
                  flush=True)
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.skip_train:
        return
    args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT_DIR / "prm" / "train_gphi.py"), "--task_name", TASK_NAME,
           "--data_dir", str(out_dir), "--ckpt_path", str(args.ckpt_path), "--epochs", str(args.epochs)]
    print("Retraining g_phi:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
