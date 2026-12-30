#!/usr/bin/env python3
"""Turn a v2 f_theta checkpoint into "v2 architecture + v1 L/D stage weights" without retraining.

Only the stage weights that prm/rl_rewarder_v2.py reads (stage_weights_w, and stage_offsets_u to match) and the
weight metadata change; network tensors and config stay identical, which is checked after saving. f_theta itself was
still trained with the v2 weights in L_diff; use `train_ftheta_v2.py --weight_mode v1_ld` to train with v1 weights.

The v1 weights come from exactly one of:
    --v1_ckpt FILE      stage_weights_w of a v1 f_theta checkpoint (weight_mode p6_D_log_1_plus_L_over_D)
    --data FILE         computed from a <task>_train.npz with w ~ D*log(1+L/D)
    --weights W0 W1 ..  given by hand; must sum to 1 (+-1e-3)

    python prm/make_v1w_ckpt.py \
        --v2_ckpt prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \
        --v1_ckpt prm_ckpt/stick-push-v2_ftheta_with_negproj.pt
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import torch

from prm.train_ftheta_v2 import WEIGHT_MODE_LABELS, compute_difficulty_weights_p6, load_npz_split

V1_LABEL = WEIGHT_MODE_LABELS["v1_ld"]
V2_LABEL = WEIGHT_MODE_LABELS["v2_lstar"]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_ckpt(p: Path) -> dict:
    return torch.load(str(p), map_location="cpu", weights_only=True)


def v1_weights(args, v2: dict) -> tuple[list[float], str]:
    """(weights, description of where they came from)"""
    if args.v1_ckpt:
        v1 = load_ckpt(args.v1_ckpt)
        if v1.get("weight_mode") != V1_LABEL:
            raise SystemExit(f"[error] {args.v1_ckpt}: weight_mode={v1.get('weight_mode')!r}, expected {V1_LABEL!r}")
        if v1["instructions"] != v2["instructions"]:
            raise SystemExit(f"[error] stages differ: v1 {v1['instructions']} vs v2 {v2['instructions']}")
        return [float(x) for x in v1["stage_weights_w"]], f"{args.v1_ckpt.name} (sha256 {sha256(args.v1_ckpt)})"
    if args.data:
        data = load_npz_split(args.data)
        if data["instructions"] != list(v2["instructions"]):
            raise SystemExit(f"[error] stages differ: data {data['instructions']} vs v2 {v2['instructions']}")
        stats, _ = compute_difficulty_weights_p6(data, num_active=len(v2["stage_weights_w"]), weight_mode="v1_ld")
        return [float(x) for x in stats["w"]], f"D*log(1+L/D) on {args.data.name} (sha256 {sha256(args.data)})"
    return [float(x) for x in args.weights], "--weights"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2_ckpt", type=Path, required=True, help="v2 f_theta checkpoint to convert (not modified)")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--v1_ckpt", type=Path)
    src.add_argument("--data", type=Path)
    src.add_argument("--weights", type=float, nargs="+")
    ap.add_argument("--out", type=Path, default=None, help="output file (default: <v2_ckpt stem>_v1w.pt next to it)")
    ap.add_argument("--keep_v2_label", action="store_true",
                    help="keep the v2 weight_mode string (as in the checkpoints used for the paper's runs; also needed "
                         "by older versions of rl_rewarder_v2.py, which reject the v1 one)")
    args = ap.parse_args()

    out = args.out or args.v2_ckpt.with_name(f"{args.v2_ckpt.stem}_v1w.pt")
    if out.resolve() == args.v2_ckpt.resolve():
        raise SystemExit("[error] --out would overwrite --v2_ckpt")
    v2 = load_ckpt(args.v2_ckpt)
    if v2.get("weight_mode") != V2_LABEL or "stage_weights_w" not in v2:
        raise SystemExit(f"[error] {args.v2_ckpt} is not a single-task v2 f_theta checkpoint "
                         f"(weight_mode={v2.get('weight_mode')!r})")

    w, source = v1_weights(args, v2)
    if len(w) != len(v2["stage_weights_w"]) or min(w) <= 0 or abs(sum(w) - 1.0) > 1e-3:
        raise SystemExit(f"[error] need {len(v2['stage_weights_w'])} positive weights summing to 1, got {w}")
    u = [0.0]
    for x in w[:-1]:
        u.append(u[-1] + x)

    new = dict(v2)
    new.update(
        stage_weights_w=w,
        stage_offsets_u=u,
        stage_weights_source=f"v1 L/D weights from {source}; everything else from {args.v2_ckpt.name} "
                             f"(sha256 {sha256(args.v2_ckpt)})",
        stage_weights_original_w=[float(x) for x in v2["stage_weights_w"]],
    )
    if not args.keep_v2_label:
        new["weight_mode"] = V1_LABEL

    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, str(out))

    back = load_ckpt(out)
    a, b = back["model_state_dict"], v2["model_state_dict"]
    if back["stage_weights_w"] != w or a.keys() != b.keys() or not all(torch.equal(a[k], b[k]) for k in b):
        raise SystemExit(f"[error] {out} does not read back as written")
    print(f"v2 w = {[round(x, 4) for x in v2['stage_weights_w']]}  ->  v1 w = {[round(x, 4) for x in w]}")
    print(f"weight_mode = {back['weight_mode']}\n{out}  sha256 {sha256(out)}")


if __name__ == "__main__":
    main()
