from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class TaskSpec:
    task_name: str
    camera_name: str
    max_phys_steps: int
    action_repeat: int
    instructions: tuple[str, ...]
    default_stage_weights: tuple[float, ...]  # Active stages only (sum = 1.0); last stage is Done


TASK_SPECS: dict[str, TaskSpec] = {
    "plate-slide-v2": TaskSpec(
        task_name="plate-slide-v2",
        camera_name="corner",
        max_phys_steps=125,
        action_repeat=2,
        instructions=(
            "approach behind the plate",
            "push the plate toward the target",
            "done",
        ),
        # Verified CLIP ViT-B/16 p.6 weights (32/32 PlateSlideStageDetector demos, asymmetry=1.07x)
        default_stage_weights=(0.4839, 0.5161),
    ),
    "stick-push-v2": TaskSpec(
        task_name="stick-push-v2",
        camera_name="corner",
        max_phys_steps=125,
        action_repeat=2,
        instructions=(
            "approach and grasp the stick",
            "carry the stick to the kettle",
            "push the kettle to the target with the stick",
            "done",
        ),
        # Verified CLIP ViT-B/16 p.6 weights (40/40 StickPushStageDetector demos, asymmetry=1.93x)
        default_stage_weights=(0.3774, 0.4101, 0.2125),
    ),
    "basketball-v3": TaskSpec(
        task_name="basketball-v3",
        camera_name="corner",
        max_phys_steps=175,
        action_repeat=2,
        instructions=(
            "approach and grasp the basketball",
            "lift the basketball to the hoop height",
            "move and dunk the basketball into the hoop",
            "done",
        ),
        # Verified CLIP ViT-B/16 p.6 weights (40/40 BasketballStageDetector demos, asymmetry=1.10x)
        default_stage_weights=(0.3212, 0.3243, 0.3545),
    ),
    "door-open-v2": TaskSpec(
        task_name="door-open-v2",
        camera_name="corner3",
        max_phys_steps=125,
        action_repeat=2,
        instructions=(
            "approach and grasp the door handle",
            "pull the door open",
            "done",
        ),
        # Initial 20-task CLIP ViT-B/16 p.6 probe weights (asymmetry=1.21x); recomputed on 40 train demos in train_ftheta.py
        default_stage_weights=(0.4520, 0.5480),
    ),
}


PLATE_SLIDE_PUSH_THRESH = 0.015
PLATE_SLIDE_SUCCESS_RADIUS = 0.07


class PlateSlideStageDetector:
    """
    Physical stage detector for plate-slide-v2:
      0: approach behind the plate
      1: push the plate toward the target (cumulative d0 - dt > 0.015m)
      2: done (official success: dt <= 0.07m)
    """

    def __init__(
        self,
        push_thresh: float = PLATE_SLIDE_PUSH_THRESH,
        success_radius: float = PLATE_SLIDE_SUCCESS_RADIUS,
    ):
        self.push_thresh = push_thresh
        self.success_radius = success_radius
        self.init_dist: float | None = None
        self.target_pos: np.ndarray | None = None

    def reset(self, obs0: np.ndarray, env) -> int:
        base_env = getattr(env, "unwrapped", env)
        self.target_pos = np.asarray(base_env._target_pos, dtype=np.float32).copy()
        puck_pos = np.asarray(obs0[4:7], dtype=np.float32)
        self.init_dist = float(np.linalg.norm(puck_pos - self.target_pos))
        return 0

    def get_stage(self, obs: np.ndarray, info: dict | None = None) -> int:
        if self.init_dist is None or self.target_pos is None:
            raise RuntimeError("Call reset(obs0, env) before get_stage().")
        puck_pos = np.asarray(obs[4:7], dtype=np.float32)
        curr_dist = float(np.linalg.norm(puck_pos - self.target_pos))

        if info is not None and "success" in info:
            is_success = float(info["success"]) > 0.0
        else:
            is_success = curr_dist <= self.success_radius
        if is_success:
            return 2

        if (self.init_dist - curr_dist) > self.push_thresh:
            return 1
        return 0


def compute_plate_slide_stages_offline(
    obj_pos_seq: np.ndarray,
    target_pos_seq: np.ndarray,
    success_seq: np.ndarray | None = None,
    push_thresh: float = PLATE_SLIDE_PUSH_THRESH,
    success_radius: float = PLATE_SLIDE_SUCCESS_RADIUS,
) -> np.ndarray:
    dists = np.linalg.norm(obj_pos_seq - target_pos_seq, axis=-1)
    d0 = dists[0]
    stages = np.zeros(len(dists), dtype=np.int64)
    stages[(d0 - dists) > push_thresh] = 1
    if success_seq is not None:
        stages[success_seq > 0] = 2
    else:
        stages[dists <= success_radius] = 2
    return stages



STICK_PUSH_LIFT_THRESH = 0.008
STICK_PUSH_HOLD_RADIUS = 0.055
STICK_PUSH_CONTAINER_THRESH = 0.015


class StickPushStageDetector:
    """
    Physical 4-stage detector for stick-push-v2 (aligned with sawyer_stick_push_v2.py):
      0: approach and grasp the stick (or dropped stick / bare-hand pushing)
      1: carry the stick to the kettle (stick held & lifted >= 0.8cm)
      2: push the kettle to the target with the stick (holding stick & kettle closer by > 1.5cm)
      3: done (official info["success"] > 0)
    Note: Requires active stick holding for Stage 1 & 2 to block bare-hand kettle pushing.
    """

    def __init__(
        self,
        lift_thresh: float = STICK_PUSH_LIFT_THRESH,
        hold_radius: float = STICK_PUSH_HOLD_RADIUS,
        push_thresh: float = STICK_PUSH_CONTAINER_THRESH,
    ):
        self.lift_thresh = lift_thresh
        self.hold_radius = hold_radius
        self.push_thresh = push_thresh
        self.stick_init_z: float | None = None
        self.target_pos: np.ndarray | None = None
        self.init_c_dist: float | None = None

    def reset(self, obs0: np.ndarray, env) -> int:
        base_env = getattr(env, "unwrapped", env)
        self.stick_init_z = float(obs0[6])
        self.target_pos = np.asarray(base_env._target_pos, dtype=np.float32).copy()
        container0 = np.asarray(obs0[11:14], dtype=np.float32)
        self.init_c_dist = float(np.linalg.norm(container0 - self.target_pos))
        return 0

    def get_stage(self, obs: np.ndarray, info: dict | None = None) -> int:
        if self.stick_init_z is None or self.target_pos is None or self.init_c_dist is None:
            raise RuntimeError("Call reset(obs0, env) before get_stage().")

        if info is not None and float(info.get("success", 0.0)) > 0.0:
            return 3

        hand = np.asarray(obs[:3], dtype=np.float32)
        stick = np.asarray(obs[4:7], dtype=np.float32) + np.array([0.015, 0.0, 0.0], dtype=np.float32)
        container = np.asarray(obs[11:14], dtype=np.float32)

        holding = (
            float(np.linalg.norm(stick - hand)) < self.hold_radius
            and (float(stick[2]) - self.stick_init_z) > self.lift_thresh
        )
        if not holding:
            return 0

        curr_c_dist = float(np.linalg.norm(container - self.target_pos))
        if (self.init_c_dist - curr_c_dist) > self.push_thresh:
            return 2
        return 1


BASKETBALL_LIFT_THRESH = 0.03
BASKETBALL_HOLD_RADIUS = 0.06
BASKETBALL_HOOP_Z_MARGIN = 0.02


class BasketballStageDetector:
    """
    Physical 4-stage detector for basketball-v3 (aligned with SawyerBasketballEnvV3):
      0: approach and grasp the basketball (or dropped ball / empty hand near hoop)
      1: lift the basketball to the hoop height (held & lifted > 3cm)
      2: move and dunk the basketball into the hoop (held & ball_z >= target_z - 2cm)
      3: done (official info["success"] > 0)
    """

    def __init__(
        self,
        lift_thresh: float = BASKETBALL_LIFT_THRESH,
        hold_radius: float = BASKETBALL_HOLD_RADIUS,
        hoop_z_margin: float = BASKETBALL_HOOP_Z_MARGIN,
    ):
        self.lift_thresh = lift_thresh
        self.hold_radius = hold_radius
        self.hoop_z_margin = hoop_z_margin
        self.ball_init_z: float | None = None
        self.target_pos: np.ndarray | None = None

    def reset(self, obs0: np.ndarray, env) -> int:
        base_env = getattr(env, "unwrapped", env)
        self.ball_init_z = float(obs0[6])
        self.target_pos = np.asarray(base_env._target_pos, dtype=np.float32).copy()
        return 0

    def get_stage(self, obs: np.ndarray, info: dict | None = None) -> int:
        if self.ball_init_z is None or self.target_pos is None:
            raise RuntimeError("Call reset(obs0, env) before get_stage().")

        if info is not None and float(info.get("success", 0.0)) > 0.0:
            return 3

        hand = np.asarray(obs[:3], dtype=np.float32)
        ball = np.asarray(obs[4:7], dtype=np.float32)
        holding = (
            float(np.linalg.norm(ball - hand)) < self.hold_radius
            and (float(ball[2]) - self.ball_init_z) > self.lift_thresh
        )
        if not holding:
            return 0
        if float(ball[2]) >= float(self.target_pos[2]) - self.hoop_z_margin:
            return 2
        return 1


DOOR_OPEN_PULL_THRESH = 0.015
DOOR_OPEN_SUCCESS_RADIUS = 0.08


class DoorOpenStageDetector:
    """
    Physical stage detector for door-open-v2 (K=3):
      0: approach and grasp the door handle
      1: pull the door open (progress toward target > 0.015m)
      2: done (official info["success"] > 0.5, fallback curr_dist <= 0.08m)
    """

    def __init__(
        self,
        open_thresh: float = DOOR_OPEN_PULL_THRESH,
        success_radius: float = DOOR_OPEN_SUCCESS_RADIUS,
    ):
        self.open_thresh = open_thresh
        self.success_radius = success_radius
        self.init_dist: float | None = None
        self.target_pos: np.ndarray | None = None

    def reset(self, obs0: np.ndarray, env) -> int:
        base_env = getattr(env, "unwrapped", env)
        self.target_pos = np.asarray(base_env._target_pos, dtype=np.float32).copy()
        handle_pos = np.asarray(obs0[4:7], dtype=np.float32)
        self.init_dist = float(np.linalg.norm(handle_pos - self.target_pos))
        return 0

    def get_stage(self, obs: np.ndarray, info: dict | None = None) -> int:
        if self.init_dist is None or self.target_pos is None:
            raise RuntimeError("Call reset(obs0, env) before get_stage().")
        handle_pos = np.asarray(obs[4:7], dtype=np.float32)
        curr_dist = float(np.linalg.norm(handle_pos - self.target_pos))
        is_success = (
            bool(float(info["success"]) > 0.5)
            if (info is not None and "success" in info)
            else (curr_dist <= self.success_radius)
        )
        if is_success:
            return 2
        if (self.init_dist - curr_dist) > self.open_thresh:
            return 1
        return 0
