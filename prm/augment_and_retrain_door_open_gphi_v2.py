"""
door-open-v2 (v2 pointer-supervised): add `neg_low_near_door` hard negatives to the offline data
and retrain pointer-supervised v2 g_phi via prm/train_gphi_v2.py
-> prm_ckpt/door-open-v2_gphi_aug_ztk.pt.

Pure-offline v2 pipeline (repo root):
  1. python prm/generate_door_open_data.py
  2. python prm/augment_and_retrain_door_open_gphi_v2.py
  3. python prm/train_ftheta_v2.py --task_name door-open-v2 --include_neg_proj \
       --gphi_ckpt prm_ckpt/door-open-v2_gphi_aug_ztk.pt \
       --ckpt_path prm_ckpt/door-open-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \
       --use_pointer_anchors --midpoint_bins --scheduled_sampling --rewind_prob 0.5

Re-running is idempotent: the base is always the *_v1.npz backup (or the current file with
any existing neg_low_near_door episodes stripped).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import metaworld
import numpy as np
import torch

from prm.augment_and_retrain_door_open_gphi import (
    EP_TYPE,
    SPLITS,
    TASK_NAME,
    generate_new,
    load_base,
    merge,
    report,
)
from prm.clip_encoder import CLIPViTB16Encoder
from prm.task_specs import TASK_SPECS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_dir", type=Path, default=ROOT_DIR / "prm_data", help="where the v1 split npz live")
    p.add_argument("--out_dir", type=Path, default=None, help="where augmented npz are written (default: data_dir)")
    p.add_argument("--ckpt_path", type=Path, default=ROOT_DIR / "prm_ckpt" / f"{TASK_NAME}_gphi_aug_ztk.pt")
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--n_train", type=int, default=SPLITS["train"]["count"])
    p.add_argument("--n_val", type=int, default=SPLITS["val"]["count"])
    p.add_argument("--epochs", type=int, default=80, help="passed to train_gphi_v2.py")
    p.add_argument("--lambda_ptr", type=float, default=1.0, help="passed to train_gphi_v2.py")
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
            base, _ = load_base(args.data_dir, split)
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
            print(
                f"Saved {out_path} ({len(merged['z_seq'])} eps = {len(base['z_seq'])} v1 + {n} {EP_TYPE})\n",
                flush=True,
            )
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if args.skip_train:
        return
    args.ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(ROOT_DIR / "prm" / "train_gphi_v2.py"),
        "--task_name",
        TASK_NAME,
        "--data_dir",
        str(out_dir),
        "--ckpt_path",
        str(args.ckpt_path),
        "--epochs",
        str(args.epochs),
        "--lambda_ptr",
        str(args.lambda_ptr),
    ]
    print("Retraining v2 g_phi:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
