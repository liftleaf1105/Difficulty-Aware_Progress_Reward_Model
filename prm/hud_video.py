from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

try:
    import imageio.v2 as imageio
except ImportError:
    import imageio


# RGB color palette (drawn directly on RGB canvas; imageio consumes RGB)
C_BG = (18, 22, 28)
C_CARD = (30, 36, 46)
C_BORDER = (62, 72, 88)
C_BAR_BG = (46, 54, 68)
C_TEXT = (240, 244, 248)
C_MUTED = (152, 164, 180)
C_GREEN = (46, 204, 113)
C_RED = (235, 87, 87)
C_CYAN = (56, 189, 248)
C_AMBER = (245, 180, 50)
C_YELLOW = (255, 224, 102)


def unwrap_metaworld_env(env):
    cur = env
    for _ in range(12):
        if hasattr(cur, "_env"):
            cur = cur._env
        elif hasattr(cur, "env"):
            cur = cur.env
        else:
            break
    return cur


def make_gt_stage_detector(task_name: str):
    from prm.task_specs import (
        BasketballStageDetector,
        DoorOpenStageDetector,
        PlateSlideStageDetector,
        StickPushStageDetector,
    )

    mapping = {
        "plate-slide-v2": PlateSlideStageDetector,
        "stick-push-v2": StickPushStageDetector,
        "door-open-v2": DoorOpenStageDetector,
        "basketball-v3": BasketballStageDetector,
    }
    cls = mapping.get(task_name)
    return cls() if cls is not None else None


def extract_raw_obs_from_step(obs_dict, raw_env) -> np.ndarray:
    obs_dim = 39
    try:
        shape = getattr(raw_env.observation_space, "shape", None)
        if shape and len(shape) >= 1:
            obs_dim = int(shape[0])
    except Exception:
        pass
    if isinstance(obs_dict, dict) and "features" in obs_dict:
        feat = np.asarray(obs_dict["features"], dtype=np.float32).reshape(-1)
        if feat.size >= obs_dim:
            return feat[-obs_dim:].copy()
        return feat.copy()
    if hasattr(raw_env, "_get_obs"):
        return np.asarray(raw_env._get_obs(), dtype=np.float32).reshape(-1)
    raise RuntimeError("Cannot extract raw state observation for GT stage detector")


def _short_label(instructions: Optional[Sequence[str]], stage_idx: int, max_len: int = 24) -> str:
    if not instructions or stage_idx < 0 or stage_idx >= len(instructions):
        return f"S{stage_idx}"
    txt = str(instructions[stage_idx]).strip()
    if len(txt) > max_len:
        txt = txt[: max_len - 2] + ".."
    return f"S{stage_idx}: {txt}"


def _draw_bar(
    canvas: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    val: float,
    fill_color: tuple[int, int, int],
    ticks: Optional[Sequence[float]] = None,
) -> None:
    cv2.rectangle(canvas, (x, y), (x + w, y + h), C_BAR_BG, -1)
    v = float(np.clip(val, 0.0, 1.0))
    fill_w = int(round(w * v))
    if fill_w > 0:
        cv2.rectangle(canvas, (x, y), (x + fill_w, y + h), fill_color, -1)
    if ticks:
        for tk in ticks:
            if 0.01 < tk < 0.99:
                tx = x + int(round(w * tk))
                cv2.line(canvas, (tx, y - 1), (tx, y + h + 1), C_TEXT, 1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), C_BORDER, 1)


def compose_hud_frame(
    frame_rgb: np.ndarray,
    t: int,
    total_frames: int,
    gphi_stage: int,
    gt_stage: Optional[int],
    local_p: float,
    global_P_seq: np.ndarray,
    reward_seq: np.ndarray,
    stage_weights: Sequence[float],
    raw_probs_t: Optional[np.ndarray] = None,
    instructions: Optional[Sequence[str]] = None,
    env_reward_cum: Optional[float] = None,
    title: str = "",
) -> np.ndarray:
    W, H = 640, 336  # multiples of 16 for libx264
    canvas = np.full((H, W, 3), C_BG, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Top header bar
    cv2.rectangle(canvas, (0, 0), (W, 32), C_CARD, -1)
    cv2.line(canvas, (0, 32), (W, 32), C_BORDER, 1)
    cv2.putText(canvas, title[:48], (10, 21), font, 0.46, C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        f"t={t:02d}/{max(0, total_frames - 1):02d}",
        (W - 92, 21),
        font,
        0.46,
        C_YELLOW,
        1,
        cv2.LINE_AA,
    )

    # Left RGB environment pane (256x256)
    img = cv2.resize(np.ascontiguousarray(frame_rgb), (256, 256), interpolation=cv2.INTER_CUBIC)
    canvas[42:298, 12:268] = img
    cv2.rectangle(canvas, (11, 41), (268, 298), C_BORDER, 1)

    w_arr = np.asarray(stage_weights, dtype=np.float32)
    w_sum = float(w_arr.sum()) if w_arr.size > 0 else 1.0
    w_norm = (w_arr / w_sum) if w_sum > 1e-6 else w_arr
    w_str = ", ".join(f"{float(v):.2f}" for v in w_norm)
    cv2.putText(canvas, f"weights w=[{w_str}]", (12, 318), font, 0.38, C_MUTED, 1, cv2.LINE_AA)

    # Right HUD panel (x=280..628)
    rx, rw = 280, 348

    # 1) Stage comparison card
    cv2.rectangle(canvas, (rx, 42), (rx + rw, 120), C_CARD, -1)
    cv2.rectangle(canvas, (rx, 42), (rx + rw, 120), C_BORDER, 1)

    gphi_lbl = _short_label(instructions, int(gphi_stage), max_len=22)
    gt_lbl = "N/A" if gt_stage is None else _short_label(instructions, int(gt_stage), max_len=22)
    cv2.putText(canvas, f"g_phi: {gphi_lbl}", (rx + 8, 62), font, 0.43, C_CYAN, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"GT   : {gt_lbl}", (rx + 8, 84), font, 0.43, C_TEXT, 1, cv2.LINE_AA)

    if gt_stage is not None:
        matched = int(gphi_stage) == int(gt_stage)
        badge_col = C_GREEN if matched else C_RED
        badge_txt = "MATCH" if matched else "MISMATCH"
        cv2.rectangle(canvas, (rx + rw - 82, 49), (rx + rw - 8, 71), badge_col, -1)
        cv2.putText(canvas, badge_txt, (rx + rw - 76, 64), font, 0.38, (15, 18, 22), 1, cv2.LINE_AA)

    # Stage probability mini-bars
    if raw_probs_t is not None and len(raw_probs_t) > 0:
        K = len(raw_probs_t)
        slot_w = (rw - 16) // K
        for k in range(K):
            px = rx + 8 + k * slot_w
            pk = float(np.clip(raw_probs_t[k], 0.0, 1.0))
            col = C_CYAN if k == int(gphi_stage) else C_MUTED
            cv2.putText(canvas, f"S{k}:{pk:.2f}", (px, 102), font, 0.35, col, 1, cv2.LINE_AA)
            _draw_bar(canvas, px, 106, max(20, slot_w - 8), 7, pk, col)

    # 2) Progress bars card (f_theta local + Global P(t))
    cv2.rectangle(canvas, (rx, 128), (rx + rw, 206), C_CARD, -1)
    cv2.rectangle(canvas, (rx, 128), (rx + rw, 206), C_BORDER, 1)

    p_cur = float(global_P_seq[t])
    cv2.putText(canvas, f"f_theta local p(t): {local_p:.3f}", (rx + 8, 146), font, 0.40, C_CYAN, 1, cv2.LINE_AA)
    _draw_bar(canvas, rx + 8, 152, rw - 16, 13, local_p, C_CYAN)

    ticks = list(np.cumsum(w_norm)[:-1]) if w_norm.size > 1 else None
    cv2.putText(canvas, f"Global Potential P(t): {p_cur:.3f}", (rx + 8, 182), font, 0.40, C_AMBER, 1, cv2.LINE_AA)
    _draw_bar(canvas, rx + 8, 188, rw - 16, 13, p_cur, C_AMBER, ticks=ticks)

    # 3) Reward text + rolling plot card
    cv2.rectangle(canvas, (rx, 214), (rx + rw, 326), C_CARD, -1)
    cv2.rectangle(canvas, (rx, 214), (rx + rw, 326), C_BORDER, 1)

    r_cur = float(reward_seq[t])
    r_cum = float(np.sum(reward_seq[: t + 1]))
    r_col = C_GREEN if r_cur >= 0.0 else C_RED
    cv2.putText(canvas, f"r_t: {r_cur:+.4f}", (rx + 8, 232), font, 0.40, r_col, 1, cv2.LINE_AA)
    cv2.putText(canvas, f"sum(r): {r_cum:+.3f}", (rx + 122, 232), font, 0.40, C_TEXT, 1, cv2.LINE_AA)
    if env_reward_cum is not None:
        cv2.putText(canvas, f"EnvR: {env_reward_cum:.0f}", (rx + 250, 232), font, 0.38, C_MUTED, 1, cv2.LINE_AA)

    # Plot box: P(t) line (cyan/amber) + r_t zero-centered bars (green/red)
    gx, gy, gw, gh = rx + 8, 240, rw - 16, 78
    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), C_BG, -1)
    cv2.rectangle(canvas, (gx, gy), (gx + gw, gy + gh), C_BORDER, 1)

    mid_y = gy + gh // 2
    cv2.line(canvas, (gx + 1, mid_y), (gx + gw - 1, mid_y), (50, 58, 70), 1)

    N = max(2, total_frames)
    # Robust r scale (ignore extreme single-step success bonus when scaling dense r bars)
    abs_r = np.abs(reward_seq)
    r_p95 = float(np.percentile(abs_r, 95)) if abs_r.size > 0 else 0.1
    r_scale = max(0.08, min(float(np.max(abs_r)) if abs_r.size > 0 else 0.1, max(r_p95 * 1.5, 0.15)))

    # Draw r_t bars up to current frame t
    for i in range(t + 1):
        xi = gx + 2 + int(round((gw - 4) * i / (N - 1)))
        ri = float(reward_seq[i])
        bar_h = int(round(np.clip(ri / r_scale, -1.0, 1.0) * (gh // 2 - 4)))
        if bar_h != 0:
            bcol = C_GREEN if bar_h > 0 else C_RED
            cv2.line(canvas, (xi, mid_y), (xi, mid_y - bar_h), bcol, 2)

    # Draw Global P(t) trajectory curve up to current frame t
    pts = []
    for i in range(t + 1):
        xi = gx + 2 + int(round((gw - 4) * i / (N - 1)))
        yi = gy + gh - 3 - int(round(np.clip(float(global_P_seq[i]), 0.0, 1.0) * (gh - 6)))
        pts.append((xi, yi))
    if len(pts) >= 2:
        cv2.polylines(canvas, [np.array(pts, dtype=np.int32)], False, C_AMBER, 2, cv2.LINE_AA)
    if pts:
        cv2.circle(canvas, pts[-1], 3, C_YELLOW, -1)

    cv2.putText(canvas, "P(t)", (gx + 4, gy + 12), font, 0.32, C_AMBER, 1, cv2.LINE_AA)
    cv2.putText(canvas, "r_t (+/-)", (gx + 34, gy + 12), font, 0.32, C_GREEN, 1, cv2.LINE_AA)
    return canvas


def render_prm_hud_video(
    frames_rgb: Sequence[np.ndarray],
    out_path: str | Path,
    gphi_stages: Sequence[int],
    local_p: Sequence[float],
    global_P: Sequence[float],
    rewards: Sequence[float],
    stage_weights: Sequence[float],
    gt_stages: Optional[Sequence[int]] = None,
    raw_probs: Optional[np.ndarray] = None,
    instructions: Optional[Sequence[str]] = None,
    env_rewards: Optional[Sequence[float]] = None,
    title: str = "",
    fps: int = 15,
) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    N = len(frames_rgb)
    if N == 0:
        return out_path

    def _align_1d(arr, target_len, pad_front=False, dtype=np.float32):
        a = np.asarray(arr, dtype=dtype).reshape(-1)
        if a.size == target_len:
            return a
        if pad_front and a.size == target_len - 1:
            return np.concatenate([np.zeros(1, dtype=dtype), a])
        if a.size > target_len:
            return a[:target_len]
        if a.size == 0:
            return np.zeros(target_len, dtype=dtype)
        pad = np.full(target_len - a.size, a[-1], dtype=dtype)
        return np.concatenate([a, pad])

    st_arr = _align_1d(gphi_stages, N, dtype=np.int64)
    lp_arr = _align_1d(local_p, N, dtype=np.float32)
    gp_arr = _align_1d(global_P, N, dtype=np.float32)
    rw_arr = _align_1d(rewards, N, pad_front=True, dtype=np.float32)

    gt_arr = None
    if gt_stages is not None and len(gt_stages) > 0:
        gt_arr = _align_1d(gt_stages, N, dtype=np.int64)

    env_r_cum = None
    if env_rewards is not None and len(env_rewards) > 0:
        er = _align_1d(env_rewards, N, pad_front=True, dtype=np.float32)
        env_r_cum = np.cumsum(er)

    probs_arr = None
    if raw_probs is not None:
        p = np.asarray(raw_probs, dtype=np.float32)
        if p.ndim == 2 and p.shape[0] > 0:
            if p.shape[0] >= N:
                probs_arr = p[:N]
            else:
                pad = np.repeat(p[-1:], N - p.shape[0], axis=0)
                probs_arr = np.concatenate([p, pad], axis=0)

    composed = []
    for t in range(N):
        composed.append(
            compose_hud_frame(
                frame_rgb=frames_rgb[t],
                t=t,
                total_frames=N,
                gphi_stage=int(st_arr[t]),
                gt_stage=None if gt_arr is None else int(gt_arr[t]),
                local_p=float(lp_arr[t]),
                global_P_seq=gp_arr,
                reward_seq=rw_arr,
                stage_weights=stage_weights,
                raw_probs_t=None if probs_arr is None else probs_arr[t],
                instructions=instructions,
                env_reward_cum=None if env_r_cum is None else float(env_r_cum[t]),
                title=title,
            )
        )

    writer = imageio.get_writer(
        str(out_path),
        fps=fps,
        format="FFMPEG",
        codec="libx264",
        quality=8,
    )
    for fr in composed:
        writer.append_data(fr)
    writer.close()
    return out_path
