"""Shared CLI helpers for the offline g_phi augmentation / ablation / diagnostic scripts.

Goal: a fresh clone (no prm_ckpt/*.pt, no rl_hn.npz, no RL/exp_local) can run the
pure-offline training path, and every optional input fails with a clear message
instead of a FileNotFoundError / IndexError deep inside the script.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]

# Architecture that prm/train_gphi.py builds and stores as "config" in every *_gphi_*.pt.
# (init_temp is intentionally absent: the old scripts built StageDetectorGPhi(**ck["config"]),
#  i.e. with the class-default init_temp; keeping the same dict keeps results identical.)
DEFAULT_GPHI_CONFIG = {"embed_dim": 512, "hidden_dim": 256, "num_layers": 2, "dropout": 0.15}

# Old RL runs used only by the optional diagnostic / evaluation sections.
DEFAULT_STICK_PUSH_RL_GLOB = "RL/exp_local/*/*prm_stick_push_diff_strict"


def die(msg: str) -> None:
    print(f"[error] {msg}", file=sys.stderr, flush=True)
    sys.exit(1)


def require_file(path: str | Path, hint: str = "") -> Path:
    p = Path(path)
    if not p.exists():
        die(f"missing required file: {p}" + (f"\n        -> {hint}" if hint else ""))
    return p


def gphi_ckpt_template(base_ckpt: str | None, train_npz: str | Path, task_name: str, device="cpu") -> dict:
    """Dict that new g_phi checkpoints are saved from: {**template, "model_state_dict": ...}.

    * --base_ckpt given  -> that checkpoint as-is (the legacy behaviour; its weights are also
                            used as the "OLD" model in optional evaluation).
    * --base_ckpt absent -> DEFAULT_GPHI_CONFIG + task metadata read from the training split.
                            Training is from scratch either way, so the result is the same.
    """
    if base_ckpt:
        ck = torch.load(require_file(base_ckpt), map_location=device, weights_only=False)
        if ck.get("config") != DEFAULT_GPHI_CONFIG:
            print(f"[warn] --base_ckpt config {ck.get('config')} != default {DEFAULT_GPHI_CONFIG}", flush=True)
        return ck
    d = np.load(require_file(train_npz), allow_pickle=True)
    instructions = [str(s) for s in d["instructions"]]
    return {
        "config": dict(DEFAULT_GPHI_CONFIG),
        "task_name": task_name,
        "num_stages": len(instructions),
        "instructions": instructions,
    }


def resolve_rl_run_dirs(given: list[str] | None, n: int, pattern: str = DEFAULT_STICK_PUSH_RL_GLOB,
                        required: bool = False) -> list[Path] | None:
    """Return n RL run directories (each must contain snapshot.pt).

    given    : explicit --rl_run_dir values (validated, used as-is, in order).
    fallback : the last n matches of `pattern` (legacy auto-discovery).
    Returns None when nothing usable is found and required=False, so callers can skip
    the optional section instead of crashing with IndexError.
    """
    if given:
        if len(given) != n:
            die(f"expected {n} --rl_run_dir value(s), got {len(given)}")
        dirs = [Path(g) for g in given]
        for d in dirs:
            require_file(d / "snapshot.pt", "pass an RL run dir that was trained with save_model=true")
        return dirs
    found = [Path(p) for p in sorted(glob.glob(pattern)) if (Path(p) / "snapshot.pt").exists()]
    if len(found) < n:
        msg = (f"need {n} RL run dir(s) with snapshot.pt, found {len(found)} for pattern '{pattern}'. "
               f"Pass --rl_run_dir explicitly.")
        if required:
            die(msg)
        print(f"[skip] {msg}", flush=True)
        return None
    return found[-n:]
