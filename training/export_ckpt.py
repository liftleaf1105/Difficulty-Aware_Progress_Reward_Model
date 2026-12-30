#!/usr/bin/env python3
"""Copy training best/last checkpoint to models/ckpt/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from models.ckpt_io import copy_timerewarder_checkpoint
from models.repo_paths import timerewarder_ckpt_path, CKPT_DIR


def export_ckpt(task: str, train_out: str, *, bin_num=20, use_text=False, diff_representation=False,
                epochs=100, tag: str = "") -> Path:
    out = Path(train_out)
    for name in (f"ckpt_epoch_{epochs - 1}.pth", "best.pth"):
        src = out / name
        if src.is_file():
            break
    else:
        ckpts = sorted(out.glob("ckpt_epoch_*.pth"))
        if not ckpts:
            raise FileNotFoundError(f"No checkpoint under {train_out}")
        src = ckpts[-1]
    dst = timerewarder_ckpt_path(
        task, bin_num=bin_num, use_text=use_text,
        diff_representation=diff_representation, tag=tag or None,
    )
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    copy_timerewarder_checkpoint(src, dst, bin_num=bin_num)
    print(dst)
    return dst


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True)
    p.add_argument("--train-out", required=True)
    p.add_argument("--bin-num", type=int, default=20)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--text", action="store_true")
    p.add_argument("--diff-representation", action="store_true")
    p.add_argument("--tag", type=str, default="")
    args = p.parse_args()
    export_ckpt(args.task, args.train_out, bin_num=args.bin_num, use_text=args.text,
                diff_representation=args.diff_representation, epochs=args.epochs,
                tag=args.tag)


if __name__ == "__main__":
    main()
