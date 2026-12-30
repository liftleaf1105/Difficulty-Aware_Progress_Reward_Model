"""Shared checkpoint copy/export helpers (training + scripts)."""
from __future__ import annotations

import shutil
from pathlib import Path

import torch

from models.discretesupport import order_head_regression_dim, strip_legacy_order_head_checkpoint


def copy_timerewarder_checkpoint(src: Path, dst: Path, *, bin_num: int = 20, use_bin: bool = True) -> Path:
    """Copy checkpoint to models/ckpt/, dropping legacy order-head cls dims if present."""
    regression_dim = order_head_regression_dim(bin_num, use_bin=use_bin)
    obj = torch.load(src, map_location='cpu')
    if isinstance(obj, dict):
        strip_legacy_order_head_checkpoint(obj, regression_dim)
        dst.parent.mkdir(parents=True, exist_ok=True)
        torch.save(obj, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return dst
