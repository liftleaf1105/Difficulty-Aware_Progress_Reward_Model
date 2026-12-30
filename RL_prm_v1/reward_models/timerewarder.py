"""The released TimeRewarder checkpoint behind the EpisodeRewardModel interface.

Reproduces RLAgent.clip_rewarder bit for bit (checked against it during development, also end to end through
train_il): the reset frame is not scored, each frame is encoded once,
reward_j = s(frame_{j-1}, frame_j) - s(frame_j, frame_{j-1}) and reward_0 = 0.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from .interface import RewardInputSpec, TaskContext

REPO_ROOT = Path(__file__).resolve().parents[2]


class TimeRewarderRM:
    spec = RewardInputSpec(obs_key="pixels_large", include_reset_frame=False, output="progress_delta", causal=True)

    def __init__(self, ckpt: str, device: str = "cuda", *, bin_num: int = 20, diff_representation: bool = False,
                 mit_layers: int = 1, parse_ckpt_hints: bool = True, use_text: bool = False, t_override: int = 0,
                 encoder=None):
        for p in (str(REPO_ROOT), str(REPO_ROOT / "RL")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import torch
        from torchvision.transforms import Normalize
        from modules.cost_encoder import get_cost_encoder, resolve_timerewarder_use_text

        self.torch, self.device = torch, device
        self.use_text = resolve_timerewarder_use_text(ckpt, use_text, parse_ckpt_hints)
        if self.use_text:
            self.spec = RewardInputSpec(obs_key="pixels_large", include_reset_frame=False, output="progress_delta",
                                        causal=True, needs_language=True)
        self.model = encoder if encoder is not None else get_cost_encoder(
            "timerewarder", device, ckpt, None, timerewarder_use_text=use_text, timerewarder_bin_num=bin_num,
            timerewarder_diff_representation=diff_representation, timerewarder_mit_layers=mit_layers,
            timerewarder_parse_ckpt_hints=parse_ckpt_hints, timerewarder_t_override=t_override)
        self.img_norm = Normalize(mean=torch.tensor([123.675, 116.28, 103.53]),
                                  std=torch.tensor([58.395, 57.12, 57.375]))   # as RLAgent.img_norm
        self.text_feature = None
        self.last_info: Dict[str, Any] = {}

    def setup(self, task: TaskContext) -> None:
        if self.use_text:
            from models.simple_tokenizer import tokenize
            if not task.instruction:
                raise ValueError("text-conditioned TimeRewarder checkpoint needs task.instruction")
            self.text_feature = self.model.encode_text(tokenize(task.instruction).to(self.device))

    def score_episode(self, frames: np.ndarray, task: Optional[TaskContext] = None) -> np.ndarray:
        torch = self.torch
        obs = torch.tensor(frames).to(self.device).float()
        n, c, h, w = obs.shape
        obs = self.img_norm(obs).view(n, 1, c, h, w)
        with torch.no_grad():
            reward = self.model.predict_progress(obs, self.text_feature)
        raw = reward.cpu().numpy()
        self.last_info = {"value": np.cumsum(raw)}
        return raw
