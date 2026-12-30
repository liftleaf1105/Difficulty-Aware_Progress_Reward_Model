"""Architecture-agnostic checks for any EpisodeRewardModel. CPU or GPU; no RL loop needed.

  check_contract   output length/finite/deterministic; first-transition and reset-frame handling
  check_causal     rewards[:t] unchanged when frames after obs_t are replaced (spec.causal models)
  check_prefix     scoring the truncated episode obs_0..obs_t gives the same rewards[:t] as scoring the whole
                   episode: what per-step inference and truncated on-policy rollouts need
  check_stateless  scoring another episode in between does not change a result (no hidden episode state)

All take `frames`: (N+1, ...) current frames of one episode including the reset frame, as
interface.episode_frames returns them. Each returns a dict with "pass" and the numbers behind it.
"""
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

from .interface import TaskContext, score_transitions, validate_model


def _maxdiff(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _positions(n: int, ts: Optional[Iterable[int]]):
    return sorted({t for t in (ts or (1, n // 3, (2 * n) // 3, n - 1)) if 1 <= t < n})


def _perturb(x: np.ndarray) -> np.ndarray:
    if x.dtype == np.uint8:
        return (255 - x).astype(np.uint8)
    return -x + 1.0


def check_contract(model, task: TaskContext, frames: np.ndarray) -> dict:
    spec = validate_model(model)
    n = frames.shape[0] - 1
    r1 = score_transitions(model, task, frames)
    r2 = score_transitions(model, task, frames)
    out = {"n_transitions": n, "output": spec.output, "include_reset_frame": spec.include_reset_frame,
           "shape_ok": r1.shape == (n,), "finite": bool(np.all(np.isfinite(r1))),
           "deterministic_max_abs_diff": _maxdiff(r1, r2), "dtype": str(r1.dtype)}
    # informational: does obs_0 influence the rewards? (never, by construction, without include_reset_frame)
    alt = frames.copy()
    alt[0] = _perturb(frames[0])
    r_alt = score_transitions(model, task, alt)
    out["reset_frame_changes_rewards"] = _maxdiff(r1, r_alt) > 0
    out["pass"] = out["shape_ok"] and out["finite"] and out["deterministic_max_abs_diff"] == 0.0
    return out


def check_causal(model, task: TaskContext, frames: np.ndarray, ts=None, atol: float = 0.0) -> dict:
    n = frames.shape[0] - 1
    full = score_transitions(model, task, frames)
    rows = []
    for t in _positions(n, ts):
        alt = frames.copy()
        alt[t + 1:] = _perturb(frames[t + 1:])            # everything after obs_t
        r = score_transitions(model, task, alt)
        rows.append({"t": t, "past_max_abs_diff": _maxdiff(full[:t], r[:t]),
                     "future_changed": _maxdiff(full[t:], r[t:]) > 0})
    ok = all(row["past_max_abs_diff"] <= atol for row in rows)
    # a model declared causal must be; one declared non-causal is not held to it
    return {"declared_causal": model.spec.causal, "atol": atol, "rows": rows, "causal": ok,
            "pass": ok or not model.spec.causal}


def check_prefix(model, task: TaskContext, frames: np.ndarray, ts=None, atol: float = 0.0) -> dict:
    n = frames.shape[0] - 1
    full = score_transitions(model, task, frames)
    rows = [{"t": t, "max_abs_diff": _maxdiff(full[:t], score_transitions(model, task, frames[:t + 1]))}
            for t in _positions(n, ts)]
    ok = all(row["max_abs_diff"] <= atol for row in rows)
    return {"atol": atol, "rows": rows, "prefix_consistent": ok, "pass": ok or not model.spec.causal}


def check_stateless(model, task: TaskContext, frames_a: np.ndarray, frames_b: np.ndarray, atol: float = 0.0) -> dict:
    b1 = score_transitions(model, task, frames_b)
    score_transitions(model, task, frames_a)
    b2 = score_transitions(model, task, frames_b)
    d = _maxdiff(b1, b2)
    return {"max_abs_diff": d, "pass": d <= atol}


def run_all(model, task: TaskContext, frames_a: np.ndarray, frames_b: np.ndarray, atol: float = 0.0) -> dict:
    res = {"contract": check_contract(model, task, frames_a),
           "causal": check_causal(model, task, frames_a, atol=atol),
           "prefix": check_prefix(model, task, frames_a, atol=atol),
           "stateless": check_stateless(model, task, frames_a, frames_b, atol=atol)}
    res["pass"] = all(v["pass"] for v in res.values())
    return res
