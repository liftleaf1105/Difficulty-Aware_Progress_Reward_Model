"""The PRM v1 reward model behind the EpisodeRewardModel interface (RL_prm_v1/reward_models/interface.py).

Source: PRM development branch prm_timerewarder, commit 2826636 (the PRM files are unchanged up to the branch tip
e248e909). The scoring code is vendored in _vendor/ (see _vendor/VENDOR.md; only three import lines differ):

  frames [I_0 (reset), I_1, .., I_T] (cubic-resized 224 px RGB)
    -> frozen CLIP ViT-B/16 (open_clip ViT-B-16-quickgelu, OpenAI weights; fp16 autocast on CUDA, fp32 on CPU)
    -> g_phi: causal 2-layer GRU stage detector, cosine similarity to the 4 stage instructions
    -> StageStateMachine: EMA, adjacent-stage moves, hysteresis, stage anchors; reset for every episode
    -> f_theta: per-frame ResMLP, 51-bin HL-Gauss head -> local progress in the current stage
    -> global progress P_t = cumulative difficulty weights of finished stages + w_k * local progress (done = 1)
    -> raw reward r_j = reward_scale * (gamma_eff * P_{j+1} - P_j),  j = 0..T-1

This adapter only
  1. checks what the PRM was trained for: checkpoint sha256 (and that they unpickle as plain tensors), the CLIP
     backend and weight file, the 224 px resize, and the task;
  2. passes the vendored DifficultyPRMRewarder the frames its reconstruct_episode_frames builds from
     RL_prm_v1/train.py's frame stacks (the reset frame I_0 comes in as frames[0]), with suc_signal=False so that it
     returns the raw reward without a bonus;
  3. leaves the success bonus to DifficultyPRMSuccessShaper, which keeps the original bonus arithmetic and
     its min_suc_scale floor.
gamma_eff is resolved once, as DifficultyPRMRewarder.resolve_gamma_pbrs does with the run's suc_signal.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from ..interface import RewardInputSpec, SuccessShaper, TaskContext

CLIP_MODEL = "ViT-B-16-quickgelu"
CLIP_PRETRAINED = "openai"
CLIP_BACKEND = f"open_clip ({CLIP_MODEL})"   # the backend the PRM v1 checkpoints were trained with


def sha256_file(path, bs: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def clip_weights_file() -> str:
    """The weight file open_clip loads for (ViT-B-16-quickgelu, openai): the HF hub cache entry."""
    from open_clip.pretrained import download_pretrained, get_pretrained_cfg
    return download_pretrained(get_pretrained_cfg(CLIP_MODEL, CLIP_PRETRAINED))


class DifficultyPRM:
    spec = RewardInputSpec(obs_key="pixels_large", include_reset_frame=True, output="reward", causal=True)

    def __init__(self, gphi_ckpt: str, ftheta_ckpt: str, device: str = "cuda", *, gphi_sha256: str,
                 ftheta_sha256: str, task_name: str, clip_weights_sha256: Optional[str] = None,
                 ema_alpha: float = 0.7, fwd_frames: int = 1, bwd_frames: int = 2, fwd_done_frames: int = -1,
                 allow_done_regression: bool = False, gamma_rl: float = 0.9, gamma_pbrs: float = -1.0,
                 suc_signal: bool = True, reward_scale: float = 1.0, uniform_weights: bool = False,
                 p_ema_alpha: float = 1.0, large_interpolation: str = "cubic"):
        import torch
        self.provenance: Dict[str, Any] = {}
        for name, path, want in (("gphi", gphi_ckpt, gphi_sha256), ("ftheta", ftheta_ckpt, ftheta_sha256)):
            got = sha256_file(path)
            if got != want:
                raise ValueError(f"PRM {name} checkpoint {path}: sha256 {got} != expected {want}")
            # the vendored loader uses weights_only=False; make sure the file holds plain tensors/containers first
            torch.load(str(path), map_location="cpu", weights_only=True)
            self.provenance[f"{name}_ckpt"] = {"path": str(Path(path).resolve()), "sha256": got}

        # DifficultyPRMRewarder.resolve_gamma_pbrs with the run's suc_signal; handed over as an explicit override
        # because the bonus is added outside (compute_episode_rewards is called with suc_signal=False)
        self.gamma_eff = float(gamma_pbrs) if float(gamma_pbrs) >= 0.0 else (float(gamma_rl) if suc_signal else 1.0)
        fdf = None if (fwd_done_frames is None or int(fwd_done_frames) <= 0) else int(fwd_done_frames)  # as get_cost_encoder

        from ._vendor.rl_rewarder import DifficultyPRMRewarder
        self.rm = DifficultyPRMRewarder(
            gphi_ckpt=str(gphi_ckpt), ftheta_ckpt=str(ftheta_ckpt), device=device, ema_alpha=float(ema_alpha),
            fwd_frames=int(fwd_frames), bwd_frames=int(bwd_frames), gamma_rl=float(gamma_rl),
            gamma_pbrs=self.gamma_eff, reward_scale=float(reward_scale), uniform_weights=bool(uniform_weights),
            fwd_done_frames=fdf, allow_done_regression=bool(allow_done_regression), p_ema_alpha=float(p_ema_alpha))
        if self.rm.clip_enc.backend != CLIP_BACKEND:
            raise RuntimeError(f"CLIP backend {self.rm.clip_enc.backend!r}, expected {CLIP_BACKEND!r} "
                               "(an installed OpenAI `clip` package would be picked first)")
        wfile = clip_weights_file()
        wsha = sha256_file(wfile)
        if clip_weights_sha256 and wsha != clip_weights_sha256:
            raise ValueError(f"CLIP weights {wfile}: sha256 {wsha} != expected {clip_weights_sha256}")
        import open_clip
        self.provenance["clip"] = {"backend": self.rm.clip_enc.backend, "pretrained": CLIP_PRETRAINED,
                                   "weights_file": str(wfile), "sha256": wsha, "open_clip": open_clip.__version__,
                                   "device": str(self.rm.device),
                                   "autocast_fp16": self.rm.device.type == "cuda"}
        self.task_name = task_name
        self.large_interpolation = large_interpolation
        self.settings = {"ema_alpha": ema_alpha, "fwd_frames": fwd_frames, "bwd_frames": bwd_frames,
                         "fwd_done_frames": fdf, "allow_done_regression": allow_done_regression,
                         "gamma_rl": gamma_rl, "gamma_pbrs": gamma_pbrs, "suc_signal": suc_signal,
                         "gamma_eff": self.gamma_eff, "reward_scale": reward_scale,
                         "uniform_weights": uniform_weights, "p_ema_alpha": p_ema_alpha,
                         "stage_weights": [float(w) for w in self.rm.stage_weights],
                         "instructions": list(self.rm.instructions), "diff_stride": self.rm.diff_stride}
        self.last_diag: Dict[str, Any] = {}

    def setup(self, task: TaskContext) -> None:
        if task.task_name != self.task_name:
            raise ValueError(f"PRM checkpoints are for {self.task_name}, the run's task is {task.task_name}")
        interp = task.extras.get("large_interpolation")
        if interp != self.large_interpolation:
            raise ValueError(f"PRM expects {self.large_interpolation} 224 px frames, the environment makes {interp!r} "
                             f"ones (set +suite.task_make_fn.large_interpolation={self.large_interpolation})")

    def score_episode(self, frames: np.ndarray, task: Optional[TaskContext] = None) -> np.ndarray:
        frames = np.asarray(frames)
        if frames.ndim != 4 or frames.shape[1:] != (3, 224, 224) or frames.dtype != np.uint8:
            raise ValueError(f"expected (T+1, 3, 224, 224) uint8 frames, got {frames.shape} {frames.dtype}")
        t = frames.shape[0] - 1
        reward, value, raw, _ = self.rm.compute_episode_rewards(
            frames[1:], np.zeros(t, dtype=np.float32), suc_signal=False, init_frame=frames[0])
        assert np.array_equal(reward, raw)
        self.last_diag = dict(self.rm.last_diag, value=value)
        return raw


class DifficultyPRMSuccessShaper(SuccessShaper):
    """Success bonus of DifficultyPRMRewarder.compute_episode_rewards (commit 2826636), same arithmetic:
        while fewer than calib_calls calls: suc_scale = max(suc_scale, max(raw reward))
        reward = raw + float32(success) * (max(suc_scale, min_scale) * scale_factor)
    Same design as SuccessShaper (TimeRewarder) except the floor min_scale (min_suc_scale = 0.05)."""

    def __init__(self, enabled: bool = True, scale_factor: float = 10.0, calib_calls: int = 100,
                 min_scale: float = 0.05):
        super().__init__(enabled=enabled, scale_factor=scale_factor, calib_calls=calib_calls)
        self.min_scale, self.suc_scale = float(min_scale), 0.0

    def __call__(self, dense: np.ndarray, success: np.ndarray, calib_increments: int = 1) -> np.ndarray:
        reward = dense.copy()
        if self.enabled:
            for _ in range(calib_increments):
                if self.calls < self.calib_calls:
                    self.suc_scale = max(self.suc_scale, float(np.max(dense)))
                    self.calls += 1
            unit = max(self.suc_scale, self.min_scale) * self.scale_factor
            reward = reward + np.asarray(success, dtype=np.float32).reshape(-1) * unit
        return reward

    @property
    def bonus(self) -> float:
        return self.scale_factor * max(self.suc_scale, self.min_scale)

    @property
    def floor_active(self) -> bool:
        return self.suc_scale < self.min_scale


__all__ = ["DifficultyPRM", "DifficultyPRMSuccessShaper", "CLIP_BACKEND", "clip_weights_file", "sha256_file"]
