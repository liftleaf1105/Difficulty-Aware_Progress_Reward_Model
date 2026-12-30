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
    Causal multi-task stage detector g_phi (pure vision + GRU + instruction matching).

    Visual input at step t: [z_t, z_t - z_0, delta_z_t]  (3 * embed_dim = 1536)
    Temporal backbone:      2-layer Causal GRU (hidden_dim = 256)
    Multi-task head:        cosine similarity between projected visual state v_t
                            and projected candidate subtask instructions e(l_0..l_K).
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

        # Residual-like lightweight text projection so shared CLIP semantics are preserved
        self.text_proj = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.text_skip = nn.Linear(embed_dim, hidden_dim, bias=False)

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
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_seq:     (B, T, D) L2-normalized CLIP visual features.
            text_embs: (K, D) or (B, K, D) L2-normalized CLIP subtask text features.
            z0:        (B, D) optional episode initial frame embedding; defaults to z_seq[:, 0].
            prev_z:    (B, D) optional z_{t-1} for single-step online inference.
            h_prev:    (num_layers, B, hidden_dim) optional GRU hidden state.
        Returns:
            logits: (B, T, K)
            probs:  (B, T, K)
            h_next: (num_layers, B, hidden_dim)
        """
        B, T, _ = z_seq.shape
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

        scale = self.logit_scale.exp().clamp(max=50.0)
        logits = torch.einsum("bth,bkh->btk", v, e) * scale
        probs = F.softmax(logits, dim=-1)
        return logits, probs, h_next


class StageStateMachine:
    """
    Decoupled inference-time post-processor for g_phi:
      - EMA smoothing over raw stage probabilities
      - Adjacent-stage transition constraint: k_t in {k_{t-1}-1, k_{t-1}, k_{t-1}+1}
      - Asymmetric hysteresis (fwd_frames / bwd_frames)
      - Anchor tracking z_{T_k} for downstream f_theta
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
        """
        Process one frame causally.
        Args:
            raw_prob_t: (K,) raw probability from g_phi
            z_t:        (D,) CLIP embedding of current frame
        Returns:
            curr_stage: int in {0, ..., K-1}
            ema_probs:  (K,) smoothed probabilities
            anchor_z:   (D,) z_{T_{curr_stage}}
        """
        if self.ema_probs is None:
            self.curr_stage = 0
            self.ema_probs = raw_prob_t.detach().clone()
            self.anchors = {0: z_t.detach().clone()}
            return self.curr_stage, self.ema_probs.clone(), self.anchors[0].clone()

        self.ema_probs = self.ema_alpha * raw_prob_t.detach() + (1.0 - self.ema_alpha) * self.ema_probs

        # Adjacent-stage stepping guided by global argmax (prevents deadlock when
        # ema_probs jumps straight to k >= curr_stage + 2 while curr_stage + 1 is transient)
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

                # Update anchor on forward entry (or first visit); restore cached anchor on regression
                if self.curr_stage > prev_stage or self.curr_stage not in self.anchors:
                    self.anchors[self.curr_stage] = z_t.detach().clone()

        anchor_z = self.anchors[self.curr_stage]
        return self.curr_stage, self.ema_probs.clone(), anchor_z.clone()

    @torch.no_grad()
    def run_sequence(
        self, raw_probs_seq: torch.Tensor, z_seq: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Run state machine over a full episode sequence (T, K) and (T, D).
        Returns:
            stages:       (T,) int64
            smooth_probs: (T, K) float32
            anchor_seq:   (T, D) float32
        """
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
