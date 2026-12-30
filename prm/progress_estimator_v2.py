from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .stage_detector_v2 import compute_delta_z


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
    Causal progress estimator f_theta compliant with the RL Final Project pipeline (Pages 6-8):
      f_theta(z_t, delta_z_t, z_0, z_{T_k}, e(l_task), (h_t)) -> distributional bins p_hat_{t, 1..B}

    Input at step t: [z_t, z_t - z_{T_k}, z_t - z_0, delta_z_t, e(l_{k_hat_t})]  (5 * embed_dim)
    Backbone:        Projection + optional Causal GRU (h_t) + ResMLP blocks
    Head:            B-bin HL-Gauss categorical distribution over [0, 1]
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_blocks: int = 3,
        num_bins: int = 51,
        dropout: float = 0.1,
        use_gru: bool = False,
        midpoint_bins: bool = False,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_bins = num_bins
        self.use_gru = use_gru
        self.midpoint_bins = midpoint_bins

        in_dim = embed_dim * 5
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gru = (
            nn.GRU(
                input_size=hidden_dim,
                hidden_size=hidden_dim,
                num_layers=1,
                batch_first=True,
            )
            if use_gru
            else None
        )
        self.blocks = nn.ModuleList([ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_blocks)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, num_bins)

        if midpoint_bins:
            # PDF p.7: B bins of width Delta = 1/B with centers c_b = (b - 0.5) / B
            edges = torch.linspace(0.0, 1.0, num_bins + 1)
            centers = 0.5 * (edges[:-1] + edges[1:])
        else:
            centers = torch.linspace(0.0, 1.0, num_bins)
        self.register_buffer("bin_centers", centers)

    def forward(
        self,
        z_seq: torch.Tensor,
        anchor_seq: torch.Tensor,
        stage_text_seq: torch.Tensor,
        z0: torch.Tensor | None = None,
        delta_z_seq: torch.Tensor | None = None,
        h_prev: torch.Tensor | None = None,
        return_hidden: bool = False,
    ):
        """
        Args:
            z_seq:          (B, T, D) current visual embeddings z_t
            anchor_seq:     (B, T, D) subtask start anchor z_{T_k} (ground-truth, annealed, or predicted)
            stage_text_seq: (B, T, D) instruction embedding e(l_{k_t})
            z0:             (B, D) optional initial trajectory embedding z_0; defaults to z_seq[:, 0]
            delta_z_seq:    (B, T, D) optional state difference delta_z_t
            h_prev:         (1, B, hidden_dim) optional GRU hidden state when use_gru=True
            return_hidden:  if True, returns (bin_logits, bin_probs, expected_p, h_next)
        Returns:
            bin_logits: (B, T, num_bins)
            bin_probs:  (B, T, num_bins)
            expected_p: (B, T) expected progress sum_b c_b * p_hat_{t, b}
            (optional) h_next: (1, B, hidden_dim) or None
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
        h_next = None
        if self.gru is not None:
            h, h_next = self.gru(h, h_prev)
        for blk in self.blocks:
            h = blk(h)
        bin_logits = self.head(self.out_norm(h))
        bin_probs = F.softmax(bin_logits, dim=-1)
        expected_p = torch.sum(bin_probs * self.bin_centers, dim=-1)

        if return_hidden:
            return bin_logits, bin_probs, expected_p, h_next
        return bin_logits, bin_probs, expected_p


def compute_hl_gauss_target(
    target_scalar: torch.Tensor, num_bins: int = 51, sigma: float = 0.04
) -> torch.Tensor:
    """
    PDF p.7 HL-Gauss target distribution:
        q_{t, b} = int_{l_b}^{u_b} (1 / (sqrt(2*pi)*sigma)) * exp(-(x - P_t*)^2 / (2*sigma^2)) dx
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


def mix_anchor_targets(
    z_tk_star: torch.Tensor,
    z_hat_tk: torch.Tensor,
    progress_frac: float,
) -> torch.Tensor:
    """
    PDF p.6 Scheduled Sampling for choosing z_{T_k} during f_theta training:
      - 0% ~ 30%:   Teacher forcing -> z_{T_k} = z_{T_k}^*
      - 30% ~ 70%:  Linear annealing p_gt: 1.0 -> 0.0, m ~ Bernoulli(p_gt),
                    z_tilde_{T_k} = m * z_{T_k}^* + (1 - m) * sg(z_hat_{T_k})
      - 70% ~ 100%: Pure predicted -> z_{T_k} = sg(z_hat_{T_k})
    """
    if progress_frac <= 0.30:
        return z_tk_star
    if progress_frac >= 0.70:
        return z_hat_tk.detach()

    p_gt = 1.0 - (progress_frac - 0.30) / 0.40
    mask_shape = z_tk_star.shape[:-1] + (1,)
    m = torch.bernoulli(torch.full(mask_shape, p_gt, device=z_tk_star.device, dtype=z_tk_star.dtype))
    return m * z_tk_star + (1.0 - m) * z_hat_tk.detach()


def apply_rewind_augmentation(
    z_seq: torch.Tensor,
    anchor_seq: torch.Tensor,
    stage_text_seq: torch.Tensor,
    p_target: torch.Tensor,
    stages: torch.Tensor,
    prog_mask: torch.Tensor,
    rewind_prob: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Preserve a forward prefix, rewind along its real history, then hold at the
    rewind endpoint to keep the batch sequence length fixed.
    """
    B, T, _ = z_seq.shape
    if T < 6 or rewind_prob <= 0.0:
        return z_seq, anchor_seq, stage_text_seq, p_target, stages, prog_mask

    z_out = z_seq.clone()
    anc_out = anchor_seq.clone()
    txt_out = stage_text_seq.clone()
    p_out = p_target.clone()
    st_out = stages.clone()
    pm_out = prog_mask.clone()

    for b in range(B):
        if torch.rand(1).item() >= rewind_prob:
            continue
        seg_len = int(torch.randint(4, max(5, T // 2), (1,)).item())
        start = int(torch.randint(1, T - seg_len, (1,)).item())
        end = start + seg_len
        forward_idx = torch.arange(end, device=z_seq.device)
        rewind_idx = torch.arange(end - 2, start - 1, -1, device=z_seq.device)
        source_idx = torch.cat([forward_idx, rewind_idx])
        if source_idx.numel() < T:
            hold_idx = torch.full(
                (T - source_idx.numel(),), start, dtype=torch.long, device=z_seq.device
            )
            source_idx = torch.cat([source_idx, hold_idx])
        else:
            source_idx = source_idx[:T]

        z_out[b] = z_seq[b, source_idx]
        anc_out[b] = anchor_seq[b, source_idx]
        txt_out[b] = stage_text_seq[b, source_idx]
        p_out[b] = p_target[b, source_idx]
        st_out[b] = stages[b, source_idx]
        pm_out[b] = prog_mask[b, source_idx]

    return z_out, anc_out, txt_out, p_out, st_out, pm_out


def assemble_global_progress(
    local_progress: torch.Tensor,
    stages: torch.Tensor,
    stage_weights: torch.Tensor | list[float] | tuple[float, ...],
) -> torch.Tensor:
    """
    Combine active-stage local progress p_hat_t in [0, 1] with difficulty weights w_k
    into monotonic global progress P_hat_t in [0, 1]:
        P_hat_t = sum_{j < k} w_j + w_k * p_hat_t(k)
    Guarantees Stage k cannot overshoot sum_{j<=k} w_j; Done stage (K-1) is fixed to 1.0.
    """
    w = torch.as_tensor(stage_weights, dtype=local_progress.dtype, device=local_progress.device)
    w = w / w.sum().clamp(min=1e-8)
    num_active = w.shape[0]

    cum = torch.cat([torch.zeros(1, dtype=w.dtype, device=w.device), torch.cumsum(w, dim=0)])
    w_pad = torch.cat([w, torch.zeros(1, dtype=w.dtype, device=w.device)])

    st = stages.clamp(0, num_active)
    base = cum[st]
    span = w_pad[st]
    global_p = base + span * local_progress.clamp(0.0, 1.0)
    global_p = torch.where(st == num_active, torch.ones_like(global_p), global_p)
    return global_p.clamp(0.0, 1.0)


def compute_pbrs_reward(
    global_progress: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """
    PDF p.8 Potential-Based Reward Shaping (PBRS):
        r_t = gamma * P_hat_{t+1} - P_hat_t
    """
    return gamma * global_progress[..., 1:] - global_progress[..., :-1]


def compute_ftheta_loss(
    f_theta: ProgressEstimatorFTheta,
    z_seq: torch.Tensor,
    anchor_seq: torch.Tensor,
    stage_text_seq: torch.Tensor,
    p_target: torch.Tensor,
    stages: torch.Tensor,
    prog_mask: torch.Tensor,
    active_mask: torch.Tensor,
    stage_weights: torch.Tensor | list[float] | np.ndarray,
    delta_z_seq: torch.Tensor | None = None,
    sigma: float = 0.04,
    lam_diff: float = 2.0,
    lam_stall: float = 1.0,
    lam_rank: float = 0.2,
    rank_delta: float = 0.05,
    rank_margin: float = 0.02,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    PDF Pages 7-8 composite objective for f_theta:
        L_total = L_value + lam_diff * L_diff + lam_stall * L_stall + lam_rank * L_rank
    """
    device = z_seq.device
    num_active = len(stage_weights)
    if delta_z_seq is None:
        delta_z_seq = compute_delta_z(z_seq)

    bin_logits, _, pred_p = f_theta(z_seq, anchor_seq, stage_text_seq, delta_z_seq=delta_z_seq)
    zero = bin_logits.sum() * 0.0

    # (1) Distributional / HL-Gauss Cross-Entropy Value Loss
    if prog_mask.any():
        log_probs = F.log_softmax(bin_logits[prog_mask], dim=-1)
        hl_tgt = compute_hl_gauss_target(p_target[prog_mask], num_bins=f_theta.num_bins, sigma=sigma)
        loss_value = -(hl_tgt * log_probs).sum(dim=-1).mean()
    else:
        loss_value = zero

    # (2) First-order Temporal Difference Loss: |(P_hat_{t+1} - P_hat_t) - (P*_{t+1} - P*_t)|
    P_hat = assemble_global_progress(pred_p, stages, stage_weights)
    P_star = assemble_global_progress(p_target, stages, stage_weights)
    diff_m = prog_mask[:, :-1] & (prog_mask[:, 1:] | (stages[:, 1:] == num_active))
    if diff_m.any():
        dP_hat = P_hat[:, 1:] - P_hat[:, :-1]
        dP_star = P_star[:, 1:] - P_star[:, :-1]
        loss_diff = torch.abs(dP_hat[diff_m] - dP_star[diff_m]).mean()
    else:
        loss_diff = zero

    # (3) Stall Contrastive Loss: |P_hat(z_t, 0, z_0, z_{T_k}) - P_hat(z_t, dz_t, z_0, z_{T_k})|
    if lam_stall > 0.0 and active_mask.any():
        _, _, pred_p_zero = f_theta(
            z_seq, anchor_seq, stage_text_seq, delta_z_seq=torch.zeros_like(z_seq)
        )
        loss_stall = torch.abs(pred_p_zero[active_mask] - pred_p[active_mask].detach()).mean()
    else:
        loss_stall = zero

    # (4) Pairwise Ranking Loss (with margin m when |P*_{t1} - P*_{t2}| > delta)
    rank_losses = []
    for b in range(pred_p.shape[0]):
        for k in range(num_active):
            m = prog_mask[b] & (stages[b] == k)
            if m.sum() < 2:
                continue
            p_hat_k = pred_p[b, m]
            p_gt_k = p_target[b, m]
            valid_pairs = (p_gt_k.unsqueeze(1) - p_gt_k.unsqueeze(0)) > rank_delta
            if valid_pairs.any():
                pred_diff = p_hat_k.unsqueeze(1) - p_hat_k.unsqueeze(0)
                rank_losses.append(F.relu(rank_margin - pred_diff[valid_pairs]).mean())
    loss_rank = torch.stack(rank_losses).mean() if rank_losses else zero

    total_loss = loss_value + lam_diff * loss_diff + lam_stall * loss_stall + lam_rank * loss_rank
    return total_loss, {
        "loss_value": float(loss_value.item()),
        "loss_diff": float(loss_diff.item()),
        "loss_stall": float(loss_stall.item()),
        "loss_rank": float(loss_rank.item()),
    }