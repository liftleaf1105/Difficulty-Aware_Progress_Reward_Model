from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage_detector import compute_delta_z


class ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


class ProgressEstimatorFTheta(nn.Module):
    """
    Causal progress estimator f_theta (3-layer ResMLP + 51-bin HL-Gauss head).

    Input at step t: [z_t, z_t - z_anchor_t, z_t - z_0, delta_z_t, e(l_{k_hat_t})]
                     (5 * embed_dim = 2560)
    Using the predicted stage's CLIP text embedding makes f_theta natively multi-task.
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        num_bins: int = 51,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_bins = num_bins

        in_dim = embed_dim * 5
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_bins)

        self.register_buffer("bin_centers", torch.linspace(0.0, 1.0, num_bins))

    def forward(
        self,
        z_seq: torch.Tensor,
        anchor_seq: torch.Tensor,
        stage_text_seq: torch.Tensor,
        z0: torch.Tensor | None = None,
        delta_z_seq: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_seq:          (B, T, D)
            anchor_seq:     (B, T, D) stage start anchor z_{T_{k_hat_t}}
            stage_text_seq: (B, T, D) text embedding e(l_{k_hat_t}) for current predicted stage
            z0:             (B, D) optional initial frame embedding; defaults to z_seq[:, 0]
            delta_z_seq:    (B, T, D) optional precomputed frame diff
        Returns:
            bin_logits: (B, T, num_bins)
            bin_probs:  (B, T, num_bins)
            expected_p: (B, T) scalar progress in [0, 1]
        """
        _, T, _ = z_seq.shape
        if z0 is None:
            z0 = z_seq[:, 0]
        z0_exp = z0.unsqueeze(1).expand(-1, T, -1)

        if delta_z_seq is None:
            delta_z_seq = compute_delta_z(z_seq)

        x = torch.cat(
            [z_seq, z_seq - anchor_seq, z_seq - z0_exp, delta_z_seq, stage_text_seq],
            dim=-1,
        )
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        bin_logits = self.head(self.out_norm(h))
        bin_probs = F.softmax(bin_logits, dim=-1)
        expected_p = torch.sum(bin_probs * self.bin_centers, dim=-1)
        return bin_logits, bin_probs, expected_p


def compute_hl_gauss_target(
    target_scalar: torch.Tensor, num_bins: int = 51, sigma: float = 0.04
) -> torch.Tensor:
    """
    Convert scalar progress target in [0, 1] into Gaussian-smoothed 51-bin distribution (HL-Gauss).
    Args:
        target_scalar: (...) tensor in [0, 1]
    Returns:
        target_probs: (..., num_bins) summing to 1.0
    """
    device = target_scalar.device
    edges = torch.linspace(0.0, 1.0, num_bins + 1, device=device)
    y = target_scalar.clamp(0.0, 1.0).unsqueeze(-1)
    cdf = 0.5 * (1.0 + torch.erf((edges - y) / (sigma * math.sqrt(2.0))))
    probs = cdf[..., 1:] - cdf[..., :-1]
    probs = probs.clamp(min=1e-8)
    return probs / probs.sum(dim=-1, keepdim=True)


def assemble_global_progress(
    local_progress: torch.Tensor,
    stages: torch.Tensor,
    stage_weights: torch.Tensor | list[float] | tuple[float, ...],
) -> torch.Tensor:
    """
    Combine active-stage local progress p_hat_t in [0, 1] with difficulty weights w_k
    into monotonic global progress P_hat_t in [0, 1].
    Guarantees Stage k cannot overshoot sum_{j<=k} w_j; Done stage (K-1) is fixed to 1.0.

    Args:
        local_progress: (...,) float tensor in [0, 1]
        stages:         (...,) int64 tensor in {0, ..., num_active_stages}
        stage_weights:  length = num_active_stages, summing to 1.0
    """
    w = torch.as_tensor(stage_weights, dtype=local_progress.dtype, device=local_progress.device)
    w = w / w.sum().clamp(min=1e-8)
    num_active = w.shape[0]

    # Cumulative base offsets: [0, w_0, w_0+w_1, ..., 1.0]
    cum = torch.cat([torch.zeros(1, dtype=w.dtype, device=w.device), torch.cumsum(w, dim=0)])
    w_pad = torch.cat([w, torch.zeros(1, dtype=w.dtype, device=w.device)])

    st = stages.clamp(0, num_active)
    base = cum[st]
    span = w_pad[st]
    global_p = base + span * local_progress.clamp(0.0, 1.0)
    global_p = torch.where(st == num_active, torch.ones_like(global_p), global_p)
    return global_p.clamp(0.0, 1.0)
