from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_delta_z(z: torch.Tensor) -> torch.Tensor:
    """Compute causal frame difference delta_z_t = z_t - z_{t-1}, with delta_z_0 = 0."""
    dz = torch.zeros_like(z)
    if z.shape[1] > 1:
        dz[:, 1:] = z[:, 1:] - z[:, :-1]
    return dz


class StageDetectorGPhi(nn.Module):
    """
    Causal multi-task stage detector g_phi compliant with the RL Final Project pipeline:
      1. Visual + temporal encoder: [z_t, z_t - z_0, delta_z_t] -> Causal GRU (hidden state h_t).
      2. Multi-task stage logits & probabilities over candidate subtask instructions e(l_0..l_{K-1}).
      3. Causal Pointer-Attention over past frames (tau <= t) to localize subtask start anchor z_{T_k}:
           - Query: q_t from GRU state + instruction embedding e(l_k)
           - Key:   k_tau = W_key z_tau  (single-layer projection W_key in R^{d x d})
           - Value: v_tau = z_tau
           - alpha_{t, tau} = softmax_tau(<q_t, k_tau> / sqrt(d)) for tau <= t
           - z_hat_{T_k}(t) = sum_{tau=0}^t alpha_{t, tau} z_tau
    """

    def __init__(
        self,
        embed_dim: int = 512,
        hidden_dim: int = 256,
        num_layers: int = 2,
        dropout: float = 0.1,
        init_temp: float = 0.1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        in_dim = embed_dim * 3
        self.vis_in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.vis_out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Residual-like lightweight text projection preserving CLIP semantics
        self.text_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.text_skip = nn.Linear(embed_dim, hidden_dim, bias=False)

        # Pointer-attention projections (PDF Section 2: q_t in R^d, W_key in R^{d x d})
        self.query_proj = nn.Sequential(
            nn.Linear(hidden_dim * 2, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.W_key = nn.Linear(embed_dim, embed_dim, bias=False)

        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / init_temp), dtype=torch.float32))

    def encode_instructions(self, text_embs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            text_embs: (K, D) or (B, K, D) frozen CLIP text embeddings for current task.
        Returns:
            Normalized projected embeddings of shape (..., K, hidden_dim).
        """
        e = self.text_skip(text_embs) + self.text_proj(text_embs)
        return F.normalize(e, dim=-1, eps=1e-6)

    def forward(
        self,
        z_seq: torch.Tensor,
        text_embs: torch.Tensor,
        z0: torch.Tensor | None = None,
        prev_z: torch.Tensor | None = None,
        h_prev: torch.Tensor | None = None,
        past_z_cache: torch.Tensor | None = None,
        return_pointer: bool = False,
    ):
        """
        Args:
            z_seq:        (B, T, D) L2-normalized CLIP visual features.
            text_embs:    (K, D) or (B, K, D) L2-normalized CLIP subtask text features.
            z0:           (B, D) optional episode initial frame embedding; defaults to z_seq[:, 0].
            prev_z:       (B, D) optional z_{t-1} for single-step online inference.
            h_prev:       (num_layers, B, hidden_dim) optional GRU hidden state.
            past_z_cache: (B, T_past, D) optional cached past frames z_{0..t-1} for online pointer attention.
            return_pointer: if True, returns a dict with pointer attention weights and anchor estimates
                            in addition to (logits, probs, h_next).
        Returns:
            If return_pointer is False:
                (logits, probs, h_next)
            If return_pointer is True:
                (logits, probs, h_next, pointer_dict) where pointer_dict contains:
                  - "attn_logits": (B, K, T, T_mem) causal attention scores before softmax
                  - "attn_weights": (B, K, T, T_mem) alpha_{t, tau} per subtask k
                  - "z_hat_tk_all": (B, K, T, D) predicted start anchor z_hat_{T_k} for every subtask k
                  - "z_hat_tk":     (B, T, D) probability-weighted expected anchor sum_k p(k|t) z_hat_{T_k}
                  - "q_t":          (B, K, T, D) query vectors
        """
        B, T, D = z_seq.shape
        if z0 is None:
            z0 = z_seq[:, 0]
        z0_exp = z0.unsqueeze(1).expand(-1, T, -1)

        if prev_z is None:
            dz = compute_delta_z(z_seq)
        else:
            dz = torch.zeros_like(z_seq)
            dz[:, 0] = z_seq[:, 0] - prev_z
            if T > 1:
                dz[:, 1:] = z_seq[:, 1:] - z_seq[:, :-1]

        x = torch.cat([z_seq, z_seq - z0_exp, dz], dim=-1)
        x = self.vis_in_proj(x)
        gru_out, h_next = self.gru(x, h_prev)
        v = F.normalize(self.vis_out_proj(gru_out), dim=-1, eps=1e-6)  # (B, T, H)

        e = self.encode_instructions(text_embs)
        if e.ndim == 2:
            e = e.unsqueeze(0).expand(B, -1, -1)  # (B, K, H)
        K = e.shape[1]

        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = torch.einsum("bth,bkh->btk", v, e) * scale
        probs = F.softmax(logits, dim=-1)

        if not return_pointer:
            return logits, probs, h_next

        # Build memory sequence (supports both full-sequence training and cached online rollout)
        if past_z_cache is not None:
            z_mem = torch.cat([past_z_cache, z_seq], dim=1)  # (B, T_past + T, D)
            t_offset = past_z_cache.shape[1]
        else:
            z_mem = z_seq  # (B, T, D)
            t_offset = 0
        T_mem = z_mem.shape[1]

        # Keys k_tau = W_key z_tau, Values v_tau = z_tau
        keys = self.W_key(z_mem)  # (B, T_mem, D)

        # Stage-conditioned queries q_{t, k} from [gru_out_t, e(l_k)]
        gru_exp = gru_out.unsqueeze(1).expand(-1, K, -1, -1)  # (B, K, T, H)
        e_exp = e.unsqueeze(2).expand(-1, -1, T, -1)          # (B, K, T, H)
        q_t = self.query_proj(torch.cat([gru_exp, e_exp], dim=-1))  # (B, K, T, D)

        # Scaled dot-product causal attention: <q_{t,k}, W_key z_tau> / sqrt(D)
        attn_logits = torch.einsum("bktd,bmd->bktm", q_t, keys) / math.sqrt(D)

        # Causal mask: frame at index (t + t_offset) can only attend to tau <= t + t_offset
        q_idx = torch.arange(T, device=z_seq.device).unsqueeze(1) + t_offset  # (T, 1)
        m_idx = torch.arange(T_mem, device=z_seq.device).unsqueeze(0)         # (1, T_mem)
        causal_mask = m_idx <= q_idx                                          # (T, T_mem)
        attn_logits = attn_logits.masked_fill(~causal_mask.view(1, 1, T, T_mem), float("-inf"))

        attn_weights = F.softmax(attn_logits, dim=-1)  # (B, K, T, T_mem)

        # Predicted subtask start anchor: z_hat_{T_k}(t) = sum_{tau=0}^t alpha_{t, tau} z_tau
        z_hat_tk_all = torch.einsum("bktm,bmd->bktd", attn_weights, z_mem)  # (B, K, T, D)

        # Expected anchor weighted by current stage distribution p(k | t)
        z_hat_tk = torch.einsum("btk,bktd->btd", probs, z_hat_tk_all)       # (B, T, D)

        pointer_dict = {
            "attn_logits": attn_logits,
            "attn_weights": attn_weights,
            "z_hat_tk_all": z_hat_tk_all,
            "z_hat_tk": z_hat_tk,
            "q_t": q_t,
        }
        return logits, probs, h_next, pointer_dict


def compute_gphi_pointer_loss(
    attn_logits: torch.Tensor,
    z_hat_tk_all: torch.Tensor,
    z_seq: torch.Tensor,
    stages: torch.Tensor,
    beta: float = 1.0,
    lambda_anc: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Computes the PDF Section (2) Stage Detector loss:
        L = L_ptr + lambda_anc * L_anchor
    where:
        L_ptr    = -log alpha_{t, T_k^*}
        L_anchor = (1 - cos(z_hat_{T_k}, z_{T_k}^*)) + beta * || norm(z_hat_{T_k}) - norm(z_{T_k}^*) ||_2^2

    Args:
        attn_logits:  (B, K, T, T) causal masked attention logits.
        z_hat_tk_all: (B, K, T, D) predicted start anchor per subtask k.
        z_seq:        (B, T, D) ground-truth frame embeddings.
        stages:       (B, T) ground-truth subtask indices k_t in {0, ..., K-1}.
    Returns:
        total_loss, metrics_dict
    """
    B, K, T, _ = attn_logits.shape
    device = z_seq.device

    # Extract active subtask k_t at each (b, t)
    b_idx = torch.arange(B, device=device).unsqueeze(1).expand(B, T)
    t_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, T)
    active_logits = attn_logits[b_idx, stages, t_idx]          # (B, T, T)
    active_z_hat = z_hat_tk_all[b_idx, stages, t_idx]          # (B, T, D)

    # Compute ground-truth subtask start index T_k^* for each (b, t):
    # T_k^* is the first timestep of the contiguous segment of stage k_t containing t
    # (or the first occurrence of stage k_t in the episode).
    tk_star_idx = torch.zeros((B, T), dtype=torch.long, device=device)
    for b in range(B):
        curr_start = 0
        tk_star_idx[b, 0] = 0
        for t in range(1, T):
            if stages[b, t] != stages[b, t - 1]:
                curr_start = t
            tk_star_idx[b, t] = curr_start

    # 1. Pointer cross-entropy loss: -log alpha_{t, T_k^*}
    l_ptr = F.cross_entropy(active_logits.reshape(-1, T), tk_star_idx.reshape(-1))

    # 2. Anchor cosine + normalized L2 loss
    z_tk_star = z_seq[b_idx, tk_star_idx]  # (B, T, D)
    z_hat_norm = F.normalize(active_z_hat, dim=-1, eps=eps)
    z_star_norm = F.normalize(z_tk_star, dim=-1, eps=eps)

    cos_sim = (z_hat_norm * z_star_norm).sum(dim=-1)
    l_cos = (1.0 - cos_sim).mean()
    l_l2 = ((z_hat_norm - z_star_norm) ** 2).sum(dim=-1).mean()
    l_anchor = l_cos + beta * l_l2

    total_loss = l_ptr + lambda_anc * l_anchor
    return total_loss, {
        "l_ptr": float(l_ptr.item()),
        "l_anchor": float(l_anchor.item()),
        "l_cos": float(l_cos.item()),
    }


def select_stage_pointer_anchors(z_hat_tk_all: torch.Tensor, stages: torch.Tensor) -> torch.Tensor:
    """Select each frame's anchor using its hard stage index."""
    if z_hat_tk_all.ndim != 4 or stages.ndim != 2:
        raise ValueError("Expected anchors shaped (B, K, T, D) and stages shaped (B, T)")
    batch_size, num_stages, seq_len, embed_dim = z_hat_tk_all.shape
    if stages.shape != (batch_size, seq_len):
        raise ValueError("Stage labels must match the anchor batch and sequence dimensions")

    stages = stages.to(device=z_hat_tk_all.device, dtype=torch.long)
    if torch.any(stages < 0) or torch.any(stages >= num_stages):
        raise ValueError("Stage labels are outside the pointer-anchor stage range")
    gather_idx = stages[:, None, :, None].expand(batch_size, 1, seq_len, embed_dim)
    return z_hat_tk_all.gather(dim=1, index=gather_idx).squeeze(1)


def mix_anchor_targets(
    z_tk_star: torch.Tensor,
    z_hat_tk: torch.Tensor,
    progress_frac: float,
) -> torch.Tensor:
    """
    Scheduled sampling / annealing for z_{T_k} during downstream f_theta training (PDF Page 6):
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


class StageStateMachine:
    """
    Optional discrete inference-time post-processor for stage classification & anchor tracking.
    """

    def __init__(
        self,
        num_stages: int,
        ema_alpha: float = 0.5,
        fwd_frames: int = 2,
        bwd_frames: int = 3,
        allow_done_regression: bool = False,
        fwd_done_frames: int | None = None,
    ):
        self.num_stages = num_stages
        self.ema_alpha = ema_alpha
        self.fwd_frames = fwd_frames
        self.bwd_frames = bwd_frames
        self.allow_done_regression = allow_done_regression
        self.fwd_done_frames = int(fwd_frames if fwd_done_frames is None else fwd_done_frames)
        self.reset()

    def reset(self):
        self.curr_stage: int = 0
        self.ema_probs: torch.Tensor | None = None
        self.pending_stage: int | None = None
        self.pending_count: int = 0
        self.anchors: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def step(self, raw_prob_t: torch.Tensor, z_t: torch.Tensor) -> tuple[int, torch.Tensor, torch.Tensor]:
        if self.ema_probs is None:
            self.curr_stage = 0
            self.ema_probs = raw_prob_t.detach().clone()
            self.anchors = {0: z_t.detach().clone()}
            return self.curr_stage, self.ema_probs.clone(), self.anchors[0].clone()

        self.ema_probs = self.ema_alpha * raw_prob_t.detach() + (1.0 - self.ema_alpha) * self.ema_probs

        best_k = int(torch.argmax(self.ema_probs).item())
        if best_k > self.curr_stage:
            cand = min(self.curr_stage + 1, self.num_stages - 1)
        elif best_k < self.curr_stage:
            is_done = self.curr_stage == (self.num_stages - 1)
            if (not is_done) or self.allow_done_regression:
                cand = max(self.curr_stage - 1, 0)
            else:
                cand = self.curr_stage
        else:
            cand = self.curr_stage

        if cand == self.curr_stage:
            self.pending_stage = None
            self.pending_count = 0
        else:
            if cand == self.pending_stage:
                self.pending_count += 1
            else:
                self.pending_stage = cand
                self.pending_count = 1

            if cand > self.curr_stage:
                needed = self.fwd_done_frames if cand == (self.num_stages - 1) else self.fwd_frames
            else:
                needed = self.bwd_frames
            if self.pending_count >= needed:
                prev_stage = self.curr_stage
                self.curr_stage = cand
                self.pending_stage = None
                self.pending_count = 0

                if self.curr_stage > prev_stage or self.curr_stage not in self.anchors:
                    self.anchors[self.curr_stage] = z_t.detach().clone()

        anchor_z = self.anchors[self.curr_stage]
        return self.curr_stage, self.ema_probs.clone(), anchor_z.clone()

    @torch.no_grad()
    def run_sequence(
        self, raw_probs_seq: torch.Tensor, z_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.reset()
        T = raw_probs_seq.shape[0]
        stages = []
        smooth_probs = []
        anchors = []
        for t in range(T):
            st, q_t, anc_t = self.step(raw_probs_seq[t], z_seq[t])
            stages.append(st)
            smooth_probs.append(q_t)
            anchors.append(anc_t)
        return (
            torch.tensor(stages, dtype=torch.long, device=z_seq.device),
            torch.stack(smooth_probs, dim=0),
            torch.stack(anchors, dim=0),
        )