from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

from prm.clip_encoder import CLIPViTB16Encoder
from prm.progress_estimator import ProgressEstimatorFTheta, assemble_global_progress
from prm.progress_estimator_v2 import ProgressEstimatorFTheta as ProgressEstimatorFThetaV2
from prm.stage_detector import StageDetectorGPhi, StageStateMachine
from prm.stage_detector_v2 import StageDetectorGPhi as StageDetectorGPhiV2

# Stage-weight formulas accepted for pointer-anchor f_theta checkpoints: the strings written by
# prm/train_ftheta_v2.py (WEIGHT_MODE_LABELS) and the matching --weight_mode names.
SUPPORTED_WEIGHT_MODES = (
    "p6_D_log_1_plus_L_over_L_star_p10",  # v2: D*log(1+L/L*_p10)
    "v2_lstar",
    "p6_D_log_1_plus_L_over_D",  # v1: D*log(1+L/D)
    "v1_ld",
)


def _compute_delta_z_stride(z_seq: torch.Tensor, stride: int = 1) -> torch.Tensor:
    _, T, _ = z_seq.shape
    dz = torch.zeros_like(z_seq)
    if stride <= 0 or T <= 1:
        return dz
    if stride == 1:
        dz[:, 1:] = z_seq[:, 1:] - z_seq[:, :-1]
    else:
        idx = torch.arange(T, device=z_seq.device)
        prev_idx = torch.clamp(idx - stride, min=0)
        dz[:, 1:] = z_seq[:, 1:] - z_seq[:, prev_idx[1:]]
    return dz


class DifficultyPRMRewarder:
    """
    Pure-vision, causal Difficulty-aware PRM wrapper for DrQ-v2 (TimeRewarder/RL).
    Designed to plug directly into RL/train.py episode-end reward relabeling.
    """

    def __init__(
        self,
        gphi_ckpt: str | Path,
        ftheta_ckpt: str | Path,
        device: str = "cuda",
        ema_alpha: float = 0.7,
        fwd_frames: int = 1,
        bwd_frames: int = 2,
        gamma_rl: float = 0.9,
        gamma_pbrs: float = -1.0,
        reward_scale: float = 1.0,
        uniform_weights: bool = False,
        suc_signal_scale: float = 10.0,
        suc_scale_calib_episodes: int = 100,
        min_suc_scale: float = 0.05,
        fwd_done_frames: int | None = None,
        allow_done_regression: bool = False,
        p_ema_alpha: float = 1.0,
        task_name: str | None = None,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.gamma_rl = float(gamma_rl)
        self.gamma_pbrs_override = float(gamma_pbrs)
        self.reward_scale = float(reward_scale)
        self.suc_signal_scale = float(suc_signal_scale)
        self.suc_scale_calib_episodes = int(suc_scale_calib_episodes)
        self.min_suc_scale = float(min_suc_scale)
        self.p_ema_alpha = float(p_ema_alpha)

        self.suc_scale = 0.0
        self.computed_suc_scale = 0

        # 1. Load trained g_phi
        g_ckpt = torch.load(str(gphi_ckpt), map_location=self.device, weights_only=False)
        g_state_dict = g_ckpt["model_state_dict"]
        self.g_phi_uses_pointer = "W_key.weight" in g_state_dict
        if self.g_phi_uses_pointer and g_ckpt.get("pointer_supervision_version") != 1:
            raise RuntimeError(
                f"{gphi_ckpt} has pointer-attention parameters but no supported pointer-supervision "
                "metadata. Retrain g_phi with pointer loss before using pointer anchors."
            )
        g_phi_class = StageDetectorGPhiV2 if self.g_phi_uses_pointer else StageDetectorGPhi
        self.g_phi = g_phi_class(**g_ckpt["config"]).to(self.device)
        self.g_phi.load_state_dict(g_state_dict)
        self.g_phi.eval()

        # 2. Load trained f_theta & metadata
        f_ckpt = torch.load(str(ftheta_ckpt), map_location=self.device, weights_only=False)
        f_config = f_ckpt["config"]
        self.f_theta_uses_v2 = "midpoint_bins" in f_config
        f_theta_class = ProgressEstimatorFThetaV2 if self.f_theta_uses_v2 else ProgressEstimatorFTheta
        self.f_theta = f_theta_class(**f_config).to(self.device)
        self.f_theta.load_state_dict(f_ckpt["model_state_dict"])
        self.f_theta.eval()
        self.use_pointer_anchors = self.g_phi_uses_pointer and self.f_theta_uses_v2
        if (
            self.use_pointer_anchors
            and (
                f_ckpt.get("anchor_training_mode") != "scheduled_hard_pointer_v1"
                or f_ckpt.get("weight_mode") not in SUPPORTED_WEIGHT_MODES
            )
        ):
            raise RuntimeError(
                f"{ftheta_ckpt} was not trained with scheduled hard pointer anchors, or its weight_mode "
                f"{f_ckpt.get('weight_mode')!r} is not one of {SUPPORTED_WEIGHT_MODES}. "
                "Retrain f_theta against the pointer-supervised g_phi checkpoint."
            )
        if (
            self.use_pointer_anchors
            and f_ckpt.get("pointer_supervision_version") != g_ckpt.get("pointer_supervision_version")
        ):
            raise RuntimeError(
                f"{ftheta_ckpt} and {gphi_ckpt} have incompatible pointer-supervision metadata."
            )

        if "instructions" in f_ckpt:
            self.instructions = list(f_ckpt["instructions"])
        elif task_name is not None:
            from prm.task_specs import TASK_SPECS

            if task_name not in TASK_SPECS:
                raise KeyError(f"Unknown task_name={task_name!r} for multitask checkpoint")
            self.instructions = list(TASK_SPECS[task_name].instructions)
        else:
            raise KeyError("f_ckpt is missing 'instructions' and no task_name was provided")

        self.num_stages = len(self.instructions)
        self.diff_stride = int(f_ckpt.get("diff_stride", 1))

        if uniform_weights:
            n_active = self.num_stages - 1
            self.stage_weights = np.full(n_active, 1.0 / n_active, dtype=np.float32)
        elif "stage_weights_w" in f_ckpt:
            self.stage_weights = np.asarray(f_ckpt["stage_weights_w"], dtype=np.float32)
        elif "stage_weights_by_task" in f_ckpt and task_name in f_ckpt["stage_weights_by_task"]:
            self.stage_weights = np.asarray(f_ckpt["stage_weights_by_task"][task_name], dtype=np.float32)
        else:
            raise KeyError(
                f"f_ckpt is missing 'stage_weights_w' and 'stage_weights_by_task[{task_name!r}]'"
            )

        # 3. Frozen CLIP ViT-B/16 encoder
        self.clip_enc = CLIPViTB16Encoder(device=self.device, model_name="ViT-B/16")

        # Precompute normalized stage text embeddings once
        self.text_embs = self.clip_enc.encode_texts(self.instructions)  # (K, 512)

        # State machine configuration (reset fresh per episode)
        self.sm = StageStateMachine(
            num_stages=self.num_stages,
            ema_alpha=float(ema_alpha),
            fwd_frames=int(fwd_frames),
            bwd_frames=int(bwd_frames),
            allow_done_regression=bool(allow_done_regression),
            fwd_done_frames=fwd_done_frames,
        )

    @staticmethod
    def reconstruct_episode_frames(
        pixels_large: np.ndarray, init_frame: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Reconstruct full (T+1, 3, H, W) uint8 RGB sequence [I_0, I_1, ..., I_T]
        from RL/train.py stacked observations `pixels_large` of shape (T, 3*frame_stack, H, W).
        """
        arr = np.asarray(pixels_large)
        assert arr.ndim == 4, f"Expected (T, C, H, W), got {arr.shape}"
        if init_frame is not None:
            f0 = np.asarray(init_frame)
            if f0.ndim == 3 and f0.shape[0] > 3:
                f0 = f0[-3:]
            f0 = f0[None, ...]
        elif arr.shape[1] >= 6:
            # FrameStackWrapper.reset() repeats I_0; step 1 has [I_0, ..., I_1]
            f0 = arr[0:1, :3]
        else:
            f0 = arr[0:1, -3:]
        return np.concatenate([f0, arr[:, -3:]], axis=0)

    def resolve_gamma_pbrs(self, suc_signal: bool) -> float:
        if self.gamma_pbrs_override >= 0.0:
            return self.gamma_pbrs_override
        # Strict PBRS when sparse success signal defines the task; pure delta (1.0) in reward-free mode
        return self.gamma_rl if suc_signal else 1.0

    @torch.no_grad()
    def compute_episode_rewards(
        self,
        pixels_large: np.ndarray,
        goal_achieved: np.ndarray,
        step: int = 0,
        suc_signal: bool = True,
        init_frame: np.ndarray | None = None,
        update_calib: bool = True,
    ):
        """
        Returns (reward, value_curve, raw_reward, suc_bonus_unit) matching RL/train.py's
        clip_rewarder contract, plus caches last episode diagnostics in `self.last_diag`.
        """
        gamma_eff = self.resolve_gamma_pbrs(suc_signal=suc_signal)
        if self.reward_scale == 0.0:
            T = int(pixels_large.shape[0])
            raw_reward = np.zeros(T, dtype=np.float32)
            value_curve = np.zeros(T, dtype=np.float32)
            reward = raw_reward.copy()
            suc_bonus_unit = 0.0
            if suc_signal:
                if update_calib and self.computed_suc_scale < self.suc_scale_calib_episodes:
                    self.computed_suc_scale += 1
                eff_suc_scale = max(self.suc_scale, self.min_suc_scale)
                suc_bonus_unit = eff_suc_scale * self.suc_signal_scale
                goal_arr = np.asarray(goal_achieved, dtype=np.float32).reshape(-1)
                reward = reward + goal_arr * suc_bonus_unit
            self.last_diag = {
                "stages": np.zeros(T + 1, dtype=np.int64),
                "local_p": np.zeros(T + 1, dtype=np.float32),
                "global_P": np.zeros(T + 1, dtype=np.float32),
                "raw_probs": None,
                "reward": reward.copy(),
                "raw_reward": raw_reward.copy(),
                "gamma_eff": gamma_eff,
                "max_stage": 0,
                "P_end": 0.0,
                "P_max": 0.0,
            }
            return reward, value_curve, raw_reward, suc_bonus_unit

        frames = self.reconstruct_episode_frames(pixels_large, init_frame=init_frame)  # (T+1, 3, 224, 224)
        z_seq = self.clip_enc.encode_images(frames, batch_size=64)                     # (T+1, 512)

        if self.use_pointer_anchors:
            _, raw_probs, _, pointer = self.g_phi(
                z_seq.unsqueeze(0), self.text_embs, return_pointer=True
            )
        else:
            _, raw_probs, _ = self.g_phi(z_seq.unsqueeze(0), self.text_embs)
            pointer = None
        stages, _, sm_anchors = self.sm.run_sequence(raw_probs[0], z_seq)
        if pointer is not None:
            t_idx = torch.arange(z_seq.shape[0], device=z_seq.device)
            anchors = pointer["z_hat_tk_all"][0, stages, t_idx]
        else:
            anchors = sm_anchors

        stage_text = self.text_embs[stages]
        dz_seq = _compute_delta_z_stride(z_seq.unsqueeze(0), stride=self.diff_stride)
        _, _, local_p = self.f_theta(
            z_seq.unsqueeze(0), anchors.unsqueeze(0), stage_text.unsqueeze(0), delta_z_seq=dz_seq
        )
        global_P = assemble_global_progress(local_p.squeeze(0), stages, self.stage_weights)
        if 0.0 < self.p_ema_alpha < 1.0:
            p_smooth = [global_P[0]]
            a_p = self.p_ema_alpha
            for t in range(1, global_P.shape[0]):
                p_smooth.append(a_p * global_P[t] + (1.0 - a_p) * p_smooth[-1])
            global_P = torch.stack(p_smooth, dim=0)
        raw_r_t = self.reward_scale * (gamma_eff * global_P[1:] - global_P[:-1])

        raw_reward = raw_r_t.detach().cpu().numpy().astype(np.float32)
        value_curve = global_P[1:].detach().cpu().numpy().astype(np.float32)
        reward = raw_reward.copy()

        suc_bonus_unit = 0.0
        if suc_signal:
            if update_calib and self.computed_suc_scale < self.suc_scale_calib_episodes:
                recent_scale = float(np.max(raw_reward))
                self.suc_scale = max(self.suc_scale, recent_scale)
                self.computed_suc_scale += 1
            eff_suc_scale = max(self.suc_scale, self.min_suc_scale)
            suc_bonus_unit = eff_suc_scale * self.suc_signal_scale
            goal_arr = np.asarray(goal_achieved, dtype=np.float32).reshape(-1)
            reward = reward + goal_arr * suc_bonus_unit

        self.last_diag = {
            "stages": stages.detach().cpu().numpy(),
            "local_p": local_p.squeeze(0).detach().cpu().numpy().astype(np.float32),
            "global_P": global_P.detach().cpu().numpy(),
            "raw_probs": raw_probs[0].detach().cpu().numpy().astype(np.float32),
            "reward": reward.copy(),
            "raw_reward": raw_reward.copy(),
            "gamma_eff": gamma_eff,
            "max_stage": int(stages.max().item()),
            "P_end": float(global_P[-1].item()),
            "P_max": float(global_P.max().item()),
        }
        return reward, value_curve, raw_reward, suc_bonus_unit
