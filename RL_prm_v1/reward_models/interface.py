"""Episode-level reward-model interface. Independent of DrQ-v2, of the replay buffer and of the simulator.

Boundary (what an RL loop hands a reward model and what it gets back):

  input   one episode's observations, starting with the reset observation:
              obs_0 (reset), obs_1, ..., obs_N        obs_i = observation after the i-th agent action
          The model's `spec` says which observation key it reads (`obs_key`) and whether obs_0 is passed
          (`include_reset_frame`). Image observations are reduced to the current frame of the frame stack,
          giving frames of shape (L, 3, H, W) uint8; vector observations are passed as (L, D).
  output  N per-transition rewards: rewards[j] belongs to the transition (obs_j, a_{j+1}, obs_{j+1}),
          j = 0..N-1, before success shaping. The model's raw output is converted according to
          `spec.output`:
              "reward"          N values, used as they are
              "progress_delta"  N values, a progress increment per transition (relative progress between
                                consecutive frames, as TimeRewarder); used as they are
              "progress"        N+1 values p_0..p_N, one per frame including the reset frame (absolute or
                                reference-relative progress); rewards = p[1:] - p[:-1]. Needs
                                include_reset_frame=True.
  causal  `spec.causal=True` declares that rewards[j] depends only on obs_0..obs_{j+1}. Episode-level
          scoring does not enforce it; `reward_models.checks` tests it by perturbing future frames.

How the rewards are stored is the RL algorithm's business (DrQ-v2 in RL_prm_v1/train.py: replay entry j+1 gets
rewards[j], entry 0 gets NaN).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np

OUTPUT_KINDS = ("reward", "progress_delta", "progress")


@dataclass(frozen=True)
class RewardInputSpec:
    obs_key: str = "pixels_large"       # observation key the environment must provide
    include_reset_frame: bool = False   # pass obs_0 (the reset observation) as frames[0]
    output: str = "reward"              # one of OUTPUT_KINDS
    causal: bool = True                 # rewards[j] uses only frames up to obs_{j+1}
    needs_language: bool = False        # TaskContext.instruction must be set

    def __post_init__(self):
        if self.output not in OUTPUT_KINDS:
            raise ValueError(f"spec.output={self.output!r}, expected one of {OUTPUT_KINDS}")
        if self.output == "progress" and not self.include_reset_frame:
            raise ValueError("spec.output='progress' needs include_reset_frame=True (p_0 of the reset frame)")


@dataclass
class TaskContext:
    task_name: str
    instruction: Optional[str] = None
    device: str = "cpu"
    max_episode_steps: Optional[int] = None    # agent steps per episode (after action repeat), if fixed
    extras: Dict[str, Any] = field(default_factory=dict)   # suite, action_repeat, reference frames, ...


@runtime_checkable
class EpisodeRewardModel(Protocol):
    spec: RewardInputSpec

    def setup(self, task: TaskContext) -> None:
        """Called once per run before the first episode (text encoding, reference loading, ...)."""

    def score_episode(self, frames: np.ndarray, task: TaskContext) -> np.ndarray:
        """frames: (L, ...) with L = N+1 if spec.include_reset_frame else N. Returns the raw output
        (see spec.output). Must not keep state between episodes."""


def validate_model(model) -> RewardInputSpec:
    if not isinstance(model, EpisodeRewardModel) or not isinstance(getattr(model, "spec", None), RewardInputSpec):
        raise TypeError(f"{type(model).__name__} does not implement EpisodeRewardModel (spec, setup, score_episode)")
    return model.spec


def current_frame(obs: np.ndarray, channels: int = 3) -> np.ndarray:
    """(3k, H, W) frame-stacked image -> (3, H, W) current frame; other arrays are returned unchanged."""
    return obs[-channels:] if obs.ndim == 3 else obs


def episode_frames(observations: Sequence[Dict[str, np.ndarray]], obs_key: str) -> np.ndarray:
    """[obs_0 .. obs_N] observation dicts -> (N+1, ...) current frames of obs_key (reset frame included)."""
    return np.stack([current_frame(np.asarray(o[obs_key])) for o in observations], 0)


def to_transition_rewards(values, output: str, n_transitions: int) -> np.ndarray:
    values = np.asarray(values)
    if values.ndim != 1:
        values = values.reshape(-1)
    expected = n_transitions + 1 if output == "progress" else n_transitions
    if values.shape[0] != expected:
        raise ValueError(f"reward model output has {values.shape[0]} values, spec.output={output!r} "
                         f"needs {expected} for {n_transitions} transitions")
    rewards = values[1:] - values[:-1] if output == "progress" else values
    if not np.all(np.isfinite(rewards)):
        raise ValueError("reward model returned non-finite rewards")
    return rewards


def score_transitions(model, task: TaskContext, frames: np.ndarray) -> np.ndarray:
    """frames: (N+1, ...) current frames incl. the reset frame -> (N,) per-transition rewards (unshaped)."""
    spec = model.spec
    n = frames.shape[0] - 1
    values = model.score_episode(frames if spec.include_reset_frame else frames[1:], task)
    return to_transition_rewards(values, spec.output, n)


class SuccessShaper:
    """Success bonus, identical to RLAgent.clip_rewarder / ot_rewarder:
        while fewer than `calib_calls` calibration increments: suc_scale = max(suc_scale, max(dense))
        reward = dense + success * suc_scale * scale_factor
    Legacy detail: with auto_rew_scale=True, train.py runs the legacy reward model twice in episode 1, so the
    calibration counter advances by 2 for that episode. calib_increments=2 reproduces it."""

    def __init__(self, enabled: bool = True, scale_factor: float = 10.0, calib_calls: int = 100):
        self.enabled, self.scale_factor, self.calib_calls = enabled, scale_factor, calib_calls
        self.calls, self.suc_scale = 0, 0

    def __call__(self, dense: np.ndarray, success: np.ndarray, calib_increments: int = 1) -> np.ndarray:
        reward = dense.copy()
        if self.enabled:
            for _ in range(calib_increments):
                if self.calls < self.calib_calls:
                    self.suc_scale = max(self.suc_scale, np.max(dense))
                    self.calls += 1
            reward += success * self.suc_scale * self.scale_factor   # same operation order as the original
        return reward

    @property
    def bonus(self) -> float:
        return self.scale_factor * self.suc_scale


def episode_rewards(model, task: TaskContext, observations: Sequence[Dict[str, np.ndarray]],
                    success: np.ndarray, shaper: Optional[SuccessShaper] = None,
                    calib_increments: int = 1) -> Tuple[np.ndarray, np.ndarray]:
    """One episode -> (shaped rewards (N,), dense rewards (N,)).
    observations: [obs_0 (reset), obs_1, ..., obs_N]; success: (N,) success flag of obs_1..obs_N."""
    success = np.asarray(success)
    if success.shape[0] != len(observations) - 1:
        raise ValueError(f"{len(observations)} observations but {success.shape[0]} success flags")
    dense = score_transitions(model, task, episode_frames(observations, model.spec.obs_key))
    reward = shaper(dense, success, calib_increments) if shaper is not None else dense
    return reward, dense
