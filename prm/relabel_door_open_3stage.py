#!/usr/bin/env python3
"""Build door-open-v2-3stage_{train,val}.npz from door-open-v2_{train,val}.npz (CPU or GPU, no simulation).

Stage 0 of the 2-stage labels ("approach and grasp") is split in two; frames, latents and everything else are reused:
    0 lift hand above the door handle     until the hand is >= 0.09 m above and within 0.15 m (xy) of the handle
    1 lower hand and grasp the door handle
    2 pull the door open                  (old stage 1)
    3 done                                (old stage 2)
The split uses the same rule as DoorOpen3StageDetector in prm/eval_direct_failure_100_door3stage.py. The script that
made the original files was not kept; this one was rebuilt from that rule.

    python prm/relabel_door_open_3stage.py            # prm_data/ -> prm_data/
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np

INSTRUCTIONS = [
    "lift hand above the door handle",
    "lower hand and grasp the door handle",
    "pull the door open",
    "done",
]
LIFT_DZ, LIFT_DXY, RESET_DXY, RESET_DZ = 0.090, 0.15, 0.22, 0.06


def relabel(stages: np.ndarray, hand_pos: np.ndarray, obj_pos: np.ndarray) -> np.ndarray:
    """(N, T) 2-stage labels {0, 1, 2} -> 3-stage labels {0, 1, 2, 3}"""
    rel = hand_pos - obj_pos
    dz, dxy = rel[..., 2], np.linalg.norm(rel[..., :2], axis=-1)
    out = np.zeros_like(stages)
    for i in range(stages.shape[0]):
        lifted = False
        for t in range(stages.shape[1]):
            if stages[i, t] >= 1:
                out[i, t] = stages[i, t] + 1
                continue
            if t > 0:  # the detector's reset() always returns stage 0
                if dz[i, t] >= LIFT_DZ and dxy[i, t] <= LIFT_DXY:
                    lifted = True
                elif lifted and dxy[i, t] > RESET_DXY and dz[i, t] < RESET_DZ:
                    lifted = False
            out[i, t] = int(lifted)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", type=Path, default=ROOT_DIR / "prm_data")
    ap.add_argument("--out_dir", type=Path, default=None, help="default: --data_dir")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    from prm.clip_encoder import CLIPViTB16Encoder

    device = args.device if torch.cuda.is_available() else "cpu"
    text = CLIPViTB16Encoder(device=device, model_name="ViT-B/16").encode_texts(INSTRUCTIONS)
    text = text.detach().cpu().numpy().astype(np.float32)
    out_dir = args.out_dir or args.data_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        with np.load(args.data_dir / f"door-open-v2_{split}.npz", allow_pickle=True) as d:
            arrays = {k: d[k] for k in d.files}
        arrays["stages"] = relabel(arrays["stages"], arrays["hand_pos"], arrays["obj_pos"])
        arrays["text_embs"] = text
        arrays["instructions"] = np.array(INSTRUCTIONS)
        out = out_dir / f"door-open-v2-3stage_{split}.npz"
        np.savez_compressed(out, **arrays)
        print(f"{out}  frames per stage: {np.bincount(arrays['stages'].ravel(), minlength=4).tolist()}")


if __name__ == "__main__":
    main()
