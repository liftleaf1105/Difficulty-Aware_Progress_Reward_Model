"""Interchangeable episode-level reward models for the RL loop (see interface.py for the contract).

Selected in RL_prm_v1/train.py with the Hydra group `reward_model=<name>` (RL_prm_v1/cfgs/reward_model/*.yaml). Without it,
train.py runs the original cost_encoder path unchanged.
"""
from .interface import (OUTPUT_KINDS, EpisodeRewardModel, RewardInputSpec, SuccessShaper, TaskContext,
                        current_frame, episode_frames, episode_rewards, score_transitions,
                        to_transition_rewards, validate_model)

__all__ = ["OUTPUT_KINDS", "EpisodeRewardModel", "RewardInputSpec", "SuccessShaper", "TaskContext",
           "current_frame", "episode_frames", "episode_rewards", "score_transitions", "to_transition_rewards",
           "validate_model"]
