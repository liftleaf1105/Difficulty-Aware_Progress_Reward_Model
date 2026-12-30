"""Non-invasive ground-truth stage logging for eval episodes (all cost encoders).

Reads the low-level MetaWorld state each eval step, runs the physical stage detector
from prm/task_specs.py, and writes one row per eval point to <work_dir>/eval_stages.csv.
Nothing here touches the agent, the replay buffer or any reward computation.

Definitions (per eval point, over num_eval_episodes episodes):
  stage{k}_sr     fraction of episodes whose GT stage reached >= k at any step
                  (stage0_sr is always 1.0; stage{K-1}_sr == done_sr)
  done_sr         fraction of episodes that hit the Done stage at least once
  episode_success same criterion as eval.csv success_percentage (>3 success steps)
  max_stage       highest GT stage reached by any episode
  mean_max_stage  mean over episodes of the per-episode max stage
  mean_final_stage mean over episodes of the GT stage at the last step
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _unwrap(env):
    cur = env
    for _ in range(12):
        if hasattr(cur, "_env"):
            cur = cur._env
        elif hasattr(cur, "env"):
            cur = cur.env
        else:
            break
    return cur


def _raw_obs(obs_dict, raw_env) -> np.ndarray:
    obs_dim = 39
    shape = getattr(getattr(raw_env, "observation_space", None), "shape", None)
    if shape:
        obs_dim = int(shape[0])
    feat = np.asarray(obs_dict["features"], dtype=np.float32).reshape(-1)
    return feat[-obs_dim:].copy() if feat.size >= obs_dim else feat.copy()


class GTStageEvalLogger:
    def __init__(self, work_dir, task_name: str, enabled: bool = True):
        self.path = Path(work_dir) / "eval_stages.csv"
        self.task_name = task_name
        self.det = None
        self.num_stages = 0
        self._episodes = []      # list of (max_stage, final_stage, done_hit)
        self._cur = None
        self._raw_env = None
        self._file = None
        self._writer = None
        self._warned = False
        if not enabled:
            return
        try:
            from prm.task_specs import (TASK_SPECS, BasketballStageDetector, DoorOpenStageDetector,
                                        PlateSlideStageDetector, StickPushStageDetector)
            mapping = {
                "plate-slide-v2": PlateSlideStageDetector,
                "stick-push-v2": StickPushStageDetector,
                "door-open-v2": DoorOpenStageDetector,
                "basketball-v3": BasketballStageDetector,
            }
            if task_name in mapping and task_name in TASK_SPECS:
                self.det = mapping[task_name]()
                self.num_stages = len(TASK_SPECS[task_name].instructions)
            else:
                print(f"[GT-stage] no detector for {task_name}; eval_stages.csv disabled")
        except Exception as exc:  # never break training over diagnostics
            print(f"[GT-stage] disabled: {exc}")
            self.det = None

    @property
    def enabled(self) -> bool:
        return self.det is not None

    def _warn(self, exc):
        if not self._warned:
            print(f"[GT-stage] step failed (further errors silenced): {exc}")
            self._warned = True

    def begin_episode(self, env, time_step):
        if not self.enabled:
            return
        try:
            self._raw_env = _unwrap(env)
            obs0 = _raw_obs(time_step.observation, self._raw_env)
            self._cur = [int(self.det.reset(obs0, self._raw_env))]
        except Exception as exc:
            self._warn(exc)
            self._cur = None

    def step(self, time_step):
        if not self.enabled or self._cur is None:
            return
        try:
            obs = _raw_obs(time_step.observation, self._raw_env)
            info = {"success": float(time_step.observation.get("goal_achieved", 0.0))}
            self._cur.append(int(self.det.get_stage(obs, info)))
        except Exception as exc:
            self._warn(exc)
            self._cur.append(self._cur[-1])

    def end_episode(self):
        if not self.enabled or self._cur is None:
            return
        s = np.asarray(self._cur, dtype=np.int64)
        done = self.num_stages - 1
        self._episodes.append((int(s.max()), int(s[-1]), bool((s >= done).any())))
        self._cur = None

    def columns(self):
        return (["frame", "step", "episode", "num_eval_episodes", "num_stages", "episode_success",
                 "done_sr", "max_stage", "mean_max_stage", "mean_final_stage"]
                + [f"stage{k}_sr" for k in range(self.num_stages)])

    def _open(self, frame: int):
        cols = self.columns()
        kept = []
        if self.path.exists():  # resume: drop rows at/after the current frame
            with self.path.open("r", newline="") as f:
                for row in csv.DictReader(f):
                    try:
                        if int(float(row["frame"])) < frame:
                            kept.append(row)
                    except (KeyError, ValueError):
                        pass
        self._file = self.path.open("w", newline="")
        self._writer = csv.DictWriter(self._file, fieldnames=cols, extrasaction="ignore")
        self._writer.writeheader()
        for row in kept:
            self._writer.writerow(row)
        self._file.flush()

    def dump(self, frame: int, step: int, episode: int, episode_success: float):
        if not self.enabled:
            return
        eps = self._episodes
        self._episodes = []
        if not eps:
            return
        try:
            if self._writer is None:
                self._open(frame)
            maxs = np.array([e[0] for e in eps])
            row = {
                "frame": int(frame), "step": int(step), "episode": int(episode),
                "num_eval_episodes": len(eps), "num_stages": self.num_stages,
                "episode_success": float(episode_success),
                "done_sr": float(np.mean([e[2] for e in eps])),
                "max_stage": int(maxs.max()),
                "mean_max_stage": float(maxs.mean()),
                "mean_final_stage": float(np.mean([e[1] for e in eps])),
            }
            for k in range(self.num_stages):
                row[f"stage{k}_sr"] = float(np.mean(maxs >= k))
            self._writer.writerow(row)
            self._file.flush()
        except Exception as exc:
            print(f"[GT-stage] dump failed: {exc}")


class TrainProxyLogger:
    """Per-training-episode proxy (learned) reward vs env reward/success -> train_proxy.csv."""

    COLS = ["frame", "step", "episode", "proxy_return", "proxy_return_shaping",
            "env_return", "success_steps", "success"]

    def __init__(self, work_dir, enabled: bool = True):
        self.path = Path(work_dir) / "train_proxy.csv"
        self.enabled = enabled
        self._file = None
        self._writer = None

    def log(self, frame, step, episode, proxy, shaping, env_rewards, goal_achieved):
        if not self.enabled:
            return
        try:
            if self._writer is None:
                kept = []
                if self.path.exists():
                    with self.path.open("r", newline="") as f:
                        kept = [r for r in csv.DictReader(f) if int(float(r["frame"])) < frame]
                self._file = self.path.open("w", newline="")
                self._writer = csv.DictWriter(self._file, fieldnames=self.COLS, extrasaction="ignore")
                self._writer.writeheader()
                for r in kept:
                    self._writer.writerow(r)
            goal = np.asarray(goal_achieved, dtype=np.float32).reshape(-1)
            n_suc = int((goal > 0).sum())
            self._writer.writerow({
                "frame": int(frame), "step": int(step), "episode": int(episode),
                "proxy_return": float(np.sum(proxy)),
                "proxy_return_shaping": float(np.sum(shaping)) if shaping is not None else float("nan"),
                "env_return": float(np.sum(env_rewards)),
                "success_steps": n_suc,
                "success": int(n_suc > 3),
            })
            self._file.flush()
        except Exception as exc:
            print(f"[train_proxy] log failed: {exc}")
            self.enabled = False
