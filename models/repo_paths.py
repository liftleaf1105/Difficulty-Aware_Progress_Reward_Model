"""Shared paths and TimeRewarder checkpoint naming (training + RL)."""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = REPO_ROOT / "models" / "ckpt"
TRAINING_OUTPUT_DIR = REPO_ROOT / "training_output"
RL_ROOT = REPO_ROOT / "RL"
METAWORLD_GENERATE_EXPERT = REPO_ROOT / "metaworld_generate_expert"

DEMO_ROOT = Path(os.environ["DEMO_ROOT"]) if os.environ.get("DEMO_ROOT") else None


def task_slug(task_id: str) -> str:
    """MetaWorld task id → short name, e.g. drawer-open-v2 → draweropen."""
    return re.sub(r"-v\d+$", "", task_id).replace("-", "")


MW_TASK_TO_ID: dict[str, str] = {
    "basketball": "basketball-v3",
    "disassemble": "disassemble-v2",
    "stick_push": "stick-push-v2",
    "lever_pull": "lever-pull-v2",
    "plate_slide": "plate-slide-v2",
    "window_close": "window-close-v2",
    "door_open": "door-open-v2",
    "button_press_topdown": "button-press-topdown-v2",
    "window_open": "window-open-v2",
    "drawer_open": "drawer-open-v2",
}


_MW_ID_TO_SHORT: dict[str, str] = {v: k for k, v in MW_TASK_TO_ID.items()}


def mw_task_to_id(mw_task: str) -> str:
    """Accept the short name ('drawer_open') or the env id ('drawer-open-v2'); return the env id."""
    if mw_task in MW_TASK_TO_ID:
        return MW_TASK_TO_ID[mw_task]
    if mw_task in _MW_ID_TO_SHORT:
        return mw_task
    raise KeyError(f"Unknown metaworld_task={mw_task!r}")


def mw_task_short(mw_task: str) -> str:
    """Accept either form; return the short name ('drawer_open')."""
    if mw_task in MW_TASK_TO_ID:
        return mw_task
    if mw_task in _MW_ID_TO_SHORT:
        return _MW_ID_TO_SHORT[mw_task]
    raise KeyError(f"Unknown metaworld_task={mw_task!r}")


def metaworld_data_dir(task_id: str, demo_root: Path | None = None) -> Path:
    root = demo_root or DEMO_ROOT
    if root is None:
        raise EnvironmentError("DEMO_ROOT is not set (see README)")
    return root / task_id


def metaworld_data_paths(task_id: str, demo_root: Path | None = None) -> dict[str, Path]:
    d = metaworld_data_dir(task_id, demo_root)
    return {
        "root": d / "videos",
        "train_file": d / "label.txt",
        "val_file": d / "label_val.txt",
        "label_list": d / "text.csv",
    }


def timerewarder_ckpt_basename(
    task_id: str,
    *,
    bin_num: int = 20,
    use_text: bool = False,
    diff_representation: bool = False,
    tag: str | None = None,
) -> str:
    """Checkpoint name the RL cost encoder parses: ``<task>_<N>bins`` (+ ``_text`` if
    text-conditioned, + ``_diffrep`` for the feature-difference head). bin_num / use_text /
    diff_representation set the head structure and are always encoded; ``tag`` is an optional
    free-form suffix to tell other ablations apart (e.g. tag="uniform" -> ``..._uniform``)."""
    short = mw_task_short(task_id)
    name = f"{short}_text_{bin_num}bins" if use_text else f"{short}_{bin_num}bins"
    if diff_representation:
        name = f"{name}_diffrep"
    if tag:
        name = f"{name}_{tag}"
    return name


def timerewarder_ckpt_path(task_id: str, **kwargs) -> Path:
    return CKPT_DIR / f"{timerewarder_ckpt_basename(task_id, **kwargs)}.pth"
