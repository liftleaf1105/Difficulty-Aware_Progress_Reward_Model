from __future__ import annotations

from typing import Sequence
import numpy as np
import torch
import torch.nn as nn

from .clip_encoder import CLIPViTB16Encoder
from .stage_detector import StageDetectorGPhi, StageStateMachine
from .progress_estimator import ProgressEstimatorFTheta, assemble_global_progress
from .task_specs import TASK_SPECS


class DifficultyAwarePRM(nn.Module):
    """
    End-to-end pure-vision Difficulty-aware PRM wrapper:
      frames (T+1, H, W, 3) + task instructions
        -> Frozen CLIP ViT-B/16 -> z_{0:T}, e_{0:K}
        -> g_phi (GRU + instruction matching) + StageStateMachine -> k_hat_{0:T}, z_{anc, 0:T}
        -> f_theta (3-layer ResMLP + 51-bin) -> local p_hat_{0:T} -> global P_hat_{0:T}
        -> PBRS rewards r_t = gamma * P_hat_t - P_hat_{t-1}
    """

    def __init__(
        self,
        clip_encoder: CLIPViTB16Encoder | None = None,
        g_phi: StageDetectorGPhi | None = None,
        f_theta: ProgressEstimatorFTheta | None = None,
        ema_alpha: float = 0.5,
        fwd_frames: int = 2,
        bwd_frames: int = 3,
        allow_done_regression: bool = False,
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.clip_encoder = clip_encoder
        embed_dim = clip_encoder.embed_dim if clip_encoder is not None else 512

        self.g_phi = g_phi if g_phi is not None else StageDetectorGPhi(embed_dim=embed_dim)
        self.f_theta = f_theta if f_theta is not None else ProgressEstimatorFTheta(embed_dim=embed_dim)
        self.g_phi.to(self.device)
        self.f_theta.to(self.device)

        self.ema_alpha = ema_alpha
        self.fwd_frames = fwd_frames
        self.bwd_frames = bwd_frames
        self.allow_done_regression = allow_done_regression

    @torch.no_grad()
    def infer_from_embeddings(
        self,
        z_seq: torch.Tensor,
        text_embs: torch.Tensor,
        stage_weights: Sequence[float],
        gamma: float = 0.9,
        progress_mode: str = "local_weighted",
    ) -> dict[str, torch.Tensor]:
        """
        Episode-level causal inference given precomputed CLIP embeddings.
        Args:
            z_seq:         (T+1, 512) CLIP frame embeddings
            text_embs:     (K, 512)   CLIP subtask instruction embeddings
            stage_weights: length K-1 weights summing to 1.0
            gamma:         discount factor for PBRS
            progress_mode: "local_weighted" (recommended) or "direct_global"
        """
        self.g_phi.eval()
        self.f_theta.eval()

        z_seq = z_seq.to(self.device)
        text_embs = text_embs.to(self.device)
        num_stages = text_embs.shape[0]

        # 1. Run g_phi causally over full episode
        _, raw_probs_b, _ = self.g_phi(z_seq.unsqueeze(0), text_embs)
        raw_probs = raw_probs_b.squeeze(0)  # (T+1, K)

        # 2. Run decoupled state machine to get discrete stages + anchors
        sm = StageStateMachine(
            num_stages=num_stages,
            ema_alpha=self.ema_alpha,
            fwd_frames=self.fwd_frames,
            bwd_frames=self.bwd_frames,
            allow_done_regression=self.allow_done_regression,
        )
        stages, smooth_probs, anchor_seq = sm.run_sequence(raw_probs, z_seq)

        # 3. Run f_theta conditioned on predicted stage anchor & instruction embedding
        stage_text_seq = text_embs[stages]  # (T+1, 512)
        _, bin_probs_b, pred_p_b = self.f_theta(
            z_seq.unsqueeze(0),
            anchor_seq.unsqueeze(0),
            stage_text_seq.unsqueeze(0),
        )
        pred_p = pred_p_b.squeeze(0)  # (T+1,)

        # 4. Assemble global progress P_hat_t in [0, 1]
        if progress_mode == "local_weighted":
            global_progress = assemble_global_progress(pred_p, stages, stage_weights)
        elif progress_mode == "direct_global":
            done_stage = num_stages - 1
            global_progress = torch.where(
                stages == done_stage, torch.ones_like(pred_p), pred_p.clamp(0.0, 1.0)
            )
        else:
            raise ValueError(f"Unknown progress_mode: {progress_mode}")

        # 5. PBRS reward: r_t = gamma * P_hat_t - P_hat_{t-1}  (length T)
        pbrs_rewards = gamma * global_progress[1:] - global_progress[:-1]

        return {
            "stages": stages,                    # (T+1,) int64
            "raw_probs": raw_probs,              # (T+1, K)
            "smooth_probs": smooth_probs,        # (T+1, K)
            "local_progress": pred_p,            # (T+1,)
            "global_progress": global_progress,  # (T+1,)
            "pbrs_rewards": pbrs_rewards,        # (T,)
            "bin_probs": bin_probs_b.squeeze(0), # (T+1, 51)
        }

    @torch.no_grad()
    def infer_episode(
        self,
        frames_rgb: np.ndarray | torch.Tensor,
        task_name: str = "plate-slide-v2",
        instructions: Sequence[str] | None = None,
        stage_weights: Sequence[float] | None = None,
        gamma: float = 0.9,
        progress_mode: str = "local_weighted",
    ) -> dict[str, torch.Tensor]:
        if self.clip_encoder is None:
            raise RuntimeError("clip_encoder is required for infer_episode().")
        spec = TASK_SPECS[task_name]
        inst = instructions if instructions is not None else spec.instructions
        weights = stage_weights if stage_weights is not None else spec.default_stage_weights

        z_seq = self.clip_encoder.encode_images(frames_rgb)
        text_embs = self.clip_encoder.encode_texts(inst)
        return self.infer_from_embeddings(
            z_seq=z_seq,
            text_embs=text_embs,
            stage_weights=weights,
            gamma=gamma,
            progress_mode=progress_mode,
        )
