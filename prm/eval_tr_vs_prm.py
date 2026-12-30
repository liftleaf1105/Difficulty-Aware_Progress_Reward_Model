#!/usr/bin/env python3
"""
Offline side-by-side comparison: Difficulty-PRM vs. TimeRewarder
on identical Expert, Wandering Stall, Regression, and Negative trajectories.
Outputs: comparison.csv, rank_metrics.csv, high-res PNG plots, and summary JSON.
"""
from __future__ import annotations

import csv
import importlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "RL")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import hydra
import metaworld
from omegaconf import DictConfig

import train as rl_train
from prm.export_diagnostic_videos import (
    TASK_CONFIGS,
    _collect_episode,
    _enumerate_task_categories,
    _make_regression_sequence,
    _rollout_wandering_stall,
    _to_rgb_224,
)
from prm.rl_rewarder import DifficultyPRMRewarder
from prm.task_specs import TASK_SPECS


def _avg_ranks(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=np.float64)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_r
        i = j + 1
    return ranks


def spearman_rho(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(len(x), len(y))
    if n < 3:
        return 0.0
    rx = _avg_ranks(x[:n])
    ry = _avg_ranks(y[:n])
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    return float(np.sum(rx * ry) / denom) if denom > 1e-12 else 0.0


def kendall_tau(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = min(len(x), len(y))
    if n < 3:
        return 0.0
    x, y = x[:n], y[:n]
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        dx = x[i + 1 :] - x[i]
        dy = y[i + 1 :] - y[i]
        sx = np.sign(dx)
        sy = np.sign(dy)
        prod = sx * sy
        concordant += int(np.sum(prod > 0))
        discordant += int(np.sum(prod < 0))
        ties_x += int(np.sum((sx == 0) & (sy != 0)))
        ties_y += int(np.sum((sy == 0) & (sx != 0)))
    denom = np.sqrt(float((concordant + discordant + ties_x) * (concordant + discordant + ties_y)))
    return float((concordant - discordant) / denom) if denom > 1e-12 else 0.0


def _score_both(
    prm_rewarder: DifficultyPRMRewarder,
    tr_clip_rewarder,
    frames_rgb: list[np.ndarray],
    success: np.ndarray,
) -> dict[str, Any]:
    arr_hwc = np.stack(frames_rgb, axis=0)          # (N, 224, 224, 3)
    arr_chw = np.transpose(arr_hwc, (0, 3, 1, 2))   # (N, 3, 224, 224)
    init_frame = np.ascontiguousarray(arr_chw[0])
    post_pixels = np.tile(arr_chw[1:], (1, 3, 1, 1))
    goal_arr = np.asarray(success[1:], dtype=np.float32)

    prm_rew, _, prm_raw, _ = prm_rewarder.compute_episode_rewards(
        post_pixels,
        goal_arr,
        step=0,
        suc_signal=False,
        init_frame=init_frame,
        update_calib=False,
    )
    diag = prm_rewarder.last_diag
    prm_P = np.asarray(diag["global_P"], dtype=np.float64).reshape(-1)
    prm_r = np.asarray(prm_raw, dtype=np.float64).reshape(-1)
    prm_st = np.asarray(diag["stages"], dtype=np.int64).reshape(-1)

    tr_rew, tr_val, tr_ori, _ = tr_clip_rewarder(
        post_pixels,
        goal_arr,
        0,
        suc_signal=False,
    )
    tr_r = np.asarray(tr_rew, dtype=np.float64).reshape(-1)
    tr_v = np.asarray(tr_val, dtype=np.float64).reshape(-1)
    tr_cum = np.cumsum(tr_r)
    # Use cumulative reward curve as TR progress trajectory (aligns with sum_r)
    tr_prog = tr_v if (len(tr_v) == len(tr_r) and np.std(tr_v) > 1e-8) else tr_cum

    return {
        "prm_P": prm_P,
        "prm_r": prm_r,
        "prm_st": prm_st,
        "tr_r": tr_r,
        "tr_prog": tr_prog,
        "tr_cum": tr_cum,
    }


def _plot_comparison(
    out_png: Path,
    title: str,
    scores: dict[str, Any],
    gt_stages: np.ndarray,
    span: tuple[int, int] | None = None,
    span_label: str = "",
):
    prm_P = scores["prm_P"]
    prm_r = scores["prm_r"]
    tr_r = scores["tr_r"]
    tr_cum = scores["tr_cum"]

    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.2), sharex=True)

    # Top: Progress / Cumulative Reward
    ax0 = axes[0]
    ax0.plot(np.arange(len(prm_P)), prm_P, color="#1f77b4", lw=2.2, label=f"PRM-Diff Progress P_t (end={prm_P[-1]:.2f})")
    ax0.plot(np.arange(1, len(tr_cum) + 1), tr_cum, color="#d62728", lw=2.0, ls="--", label=f"TimeRewarder CumSum r_t (end={tr_cum[-1]:.2f})")
    if span is not None:
        ax0.axvspan(span[0], span[1], color="#ffbf00", alpha=0.22, label=span_label)
    ax0.set_ylabel("Progress / Cum. Reward")
    ax0.set_title(title)
    ax0.grid(True, alpha=0.3)
    ax0.legend(loc="upper left", fontsize=8.5)

    # Bottom: Per-step Dense Reward
    ax1 = axes[1]
    t_r = np.arange(1, len(prm_r) + 1)
    ax1.plot(t_r, prm_r, color="#1f77b4", lw=1.8, label=f"PRM-Diff r_t (sum={prm_r.sum():+.3f})")
    ax1.plot(np.arange(1, len(tr_r) + 1), tr_r, color="#d62728", lw=1.6, ls="--", alpha=0.88, label=f"TimeRewarder r_t (sum={tr_r.sum():+.3f})")
    ax1.axhline(0.0, color="black", lw=0.8, alpha=0.5)
    if span is not None:
        ax1.axvspan(span[0], span[1], color="#ffbf00", alpha=0.22)
    ax1.set_xlabel("Decision Step (t)")
    ax1.set_ylabel("Per-Step Dense Reward")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


@hydra.main(config_path="../RL/cfgs", config_name="config")
def main(cfg: DictConfig):
    task_name = os.environ["EVAL_TASK"]
    out_root = Path(os.environ.get("EVAL_OUT_DIR", str(ROOT / "offline_tr_vs_prm")))
    n_rank_eps = int(os.environ.get("EVAL_RANK_EPS", "5"))
    seed = int(os.environ.get("EVAL_SEED", "0"))

    task_dir = out_root / task_name
    plot_dir = task_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n================ [TR vs PRM Offline] {task_name} ================")
    ws = rl_train.WorkspaceIL(cfg)
    tr_clip_rewarder = ws.agent.clip_rewarder

    tcfg = TASK_CONFIGS[task_name]
    spec = TASK_SPECS[task_name]
    gen_mod = importlib.import_module(tcfg["gen_module"])
    pol_mod = importlib.import_module(tcfg["policy_module"])
    policy = getattr(pol_mod, tcfg["policy_cls"])()

    gphi_path = ROOT / tcfg["gphi_ckpt"]
    ftheta_path = ROOT / tcfg["ftheta_ckpt"]
    prm_rewarder = DifficultyPRMRewarder(
        gphi_ckpt=str(gphi_path),
        ftheta_ckpt=str(ftheta_path),
        device=str(cfg.device),
        ema_alpha=0.5,
        fwd_frames=2,
        bwd_frames=2,
        fwd_done_frames=3,
        allow_done_regression=False,
        gamma_rl=0.9,
        gamma_pbrs=1.0,
        reward_scale=1.0,
        uniform_weights=False,
    )

    ml1 = metaworld.ML1(task_name, seed=seed)
    env = ml1.train_classes[task_name]()
    tasks = ml1.train_tasks
    rng = np.random.default_rng(seed)

    # 1) Rank metrics (VOC: Spearman rho & Kendall tau) on n_rank_eps expert_clean episodes
    rank_rows: list[dict[str, Any]] = []
    clean_experts: list[dict[str, Any]] = []
    for ep_i in range(n_rank_eps):
        ep = _collect_episode(gen_mod, env, policy, tasks, "expert_clean", "expert_clean", rng, spec.camera_name)
        frames_rgb = _to_rgb_224(ep["frames"])
        stages = np.asarray(ep["stages"], dtype=np.int64)
        success = np.asarray(ep["success"], dtype=np.float32)
        if ep_i == 0:
            clean_experts.append({"frames": frames_rgb, "stages": stages, "success": success, "task": ep.get("_task")})

        sc = _score_both(prm_rewarder, tr_clip_rewarder, frames_rgb, success)
        t_prm = np.arange(len(sc["prm_P"]))
        t_tr = np.arange(len(sc["tr_cum"]))
        prm_rho = spearman_rho(sc["prm_P"], t_prm)
        prm_tau = kendall_tau(sc["prm_P"], t_prm)
        tr_rho = spearman_rho(sc["tr_cum"], t_tr)
        tr_tau = kendall_tau(sc["tr_cum"], t_tr)

        rank_rows.append({
            "task": task_name,
            "ep": ep_i,
            "frames": len(frames_rgb),
            "prm_spearman": round(prm_rho, 4),
            "prm_kendall": round(prm_tau, 4),
            "prm_sum_r": round(float(sc["prm_r"].sum()), 4),
            "tr_spearman": round(tr_rho, 4),
            "tr_kendall": round(tr_tau, 4),
            "tr_sum_r": round(float(sc["tr_r"].sum()), 4),
        })
        if ep_i == 0:
            _plot_comparison(
                plot_dir / "expert_clean_00.png",
                f"{task_name} | Expert Clean (PRM rho={prm_rho:.3f}, TR rho={tr_rho:.3f})",
                sc,
                stages,
            )

    exp_tr_ref = float(np.mean([r["tr_sum_r"] for r in rank_rows])) if rank_rows else 1.0
    exp_prm_ref = float(np.mean([r["prm_sum_r"] for r in rank_rows])) if rank_rows else 1.0

    # 2) Stress tests (Wandering Stall + Regression) + Pure Negatives
    comp_rows: list[dict[str, Any]] = []

    def _record(cat: str, sc: dict[str, Any], gt_stages: np.ndarray, span: tuple[int, int] | None = None, note: str = ""):
        pred_st = sc["prm_st"]
        gt_st = gt_stages[: len(pred_st)]
        stage_acc = float(np.mean(pred_st == gt_st)) if len(gt_st) else 0.0

        prm_sum = float(sc["prm_r"].sum())
        tr_sum = float(sc["tr_r"].sum())
        if span is not None:
            t0, t1 = span
            prm_span = float(sc["prm_r"][t0:min(t1, len(sc["prm_r"]))].sum())
            tr_span = float(sc["tr_r"][t0:min(t1, len(sc["tr_r"]))].sum())
        else:
            prm_span = float("nan")
            tr_span = float("nan")

        row = {
            "task": task_name,
            "category": cat,
            "prm_stage_acc": round(stage_acc, 4),
            "prm_sum_r": round(prm_sum, 4),
            "prm_span_r": "" if np.isnan(prm_span) else round(prm_span, 4),
            "prm_ratio_vs_exp": round(prm_sum / max(abs(exp_prm_ref), 1e-6), 4),
            "tr_sum_r": round(tr_sum, 4),
            "tr_span_r": "" if np.isnan(tr_span) else round(tr_span, 4),
            "tr_ratio_vs_exp": round(tr_sum / max(abs(exp_tr_ref), 1e-6), 4),
            "tr_max_cum": round(float(sc["tr_cum"].max()), 4) if len(sc["tr_cum"]) else 0.0,
            "note": note,
        }
        comp_rows.append(row)
        span_str = f" | span PRM={prm_span:+.4f} TR={tr_span:+.4f}" if span is not None else ""
        print(
            f"  [{cat:28s}] PRM sum={prm_sum:+.3f} ({row['prm_ratio_vs_exp']:.2f}x) | "
            f"TR sum={tr_sum:+.3f} ({row['tr_ratio_vs_exp']:.2f}x){span_str}"
        )

    ex = clean_experts[0]
    n_active = prm_rewarder.num_stages - 1

    # 2a) Wandering Stall per active stage
    for s_idx in range(n_active):
        built_w = _rollout_wandering_stall(
            task_name, gen_mod, env, policy, ex.get("task"), ex["stages"],
            target_stage=s_idx, num_stages=prm_rewarder.num_stages,
            camera_name=spec.camera_name, rng=rng, hold_frames=24,
        )
        if built_w is None:
            continue
        s_frames, s_stages, s_suc, (t0, t1), w_meta = built_w
        sc = _score_both(prm_rewarder, tr_clip_rewarder, s_frames, s_suc)
        note = f"wander[{t0}:{t1}] r_max={w_meta['r_max_cm']:.1f}cm stay={w_meta['stay_rate']*100:.0f}%"
        _record(f"stress_stall_s{s_idx}", sc, s_stages, span=(t0, t1), note=note)
        _plot_comparison(
            plot_dir / f"stress_stall_s{s_idx}.png",
            f"{task_name} | Wandering Stall S{s_idx} ({note})",
            sc,
            s_stages,
            span=(t0, t1),
            span_label=f"Stall window [{t0}:{t1}]",
        )

    # 2b) Regression Backtrack
    reg = _make_regression_sequence(ex["frames"], ex["stages"], ex["success"], num_stages=prm_rewarder.num_stages)
    if reg is not None:
        r_frames, r_stages, r_suc, (rev0, rev1) = reg
        sc = _score_both(prm_rewarder, tr_clip_rewarder, r_frames, r_suc)
        note = f"rev[{rev0}:{rev1}]"
        _record("stress_regression", sc, r_stages, span=(rev0, rev1), note=note)
        _plot_comparison(
            plot_dir / "stress_regression.png",
            f"{task_name} | Regression Backtrack ({note})",
            sc,
            r_stages,
            span=(rev0, rev1),
            span_label=f"Backtrack [{rev0}:{rev1}]",
        )

    # 2c) All negative subtypes
    neg_plotted = 0
    for ep_type, subtype in _enumerate_task_categories(gen_mod):
        if not ep_type.startswith("neg"):
            continue
        ep = _collect_episode(gen_mod, env, policy, tasks, ep_type, subtype, rng, spec.camera_name)
        frames_rgb = _to_rgb_224(ep["frames"])
        stages = np.asarray(ep["stages"], dtype=np.int64)
        success = np.asarray(ep["success"], dtype=np.float32)
        name_tag = f"{ep_type}_{subtype}" if (subtype and subtype != ep_type) else ep_type
        sc = _score_both(prm_rewarder, tr_clip_rewarder, frames_rgb, success)
        _record(name_tag, sc, stages)
        if neg_plotted < 4:
            _plot_comparison(
                plot_dir / f"{name_tag}.png",
                f"{task_name} | Negative: {name_tag}",
                sc,
                stages,
            )
            neg_plotted += 1

    # Save CSVs & JSON summary
    with (task_dir / "rank_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rank_rows[0].keys()))
        w.writeheader()
        w.writerows(rank_rows)

    with (task_dir / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()))
        w.writeheader()
        w.writerows(comp_rows)

    summary = {
        "task": task_name,
        "expert_n": len(rank_rows),
        "prm_spearman_mean": round(float(np.mean([r["prm_spearman"] for r in rank_rows])), 4),
        "prm_kendall_mean": round(float(np.mean([r["prm_kendall"] for r in rank_rows])), 4),
        "tr_spearman_mean": round(float(np.mean([r["tr_spearman"] for r in rank_rows])), 4),
        "tr_kendall_mean": round(float(np.mean([r["tr_kendall"] for r in rank_rows])), 4),
        "exp_prm_sum_mean": round(exp_prm_ref, 4),
        "exp_tr_sum_mean": round(exp_tr_ref, 4),
    }
    (task_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE {task_name}] {json.dumps(summary)}")


if __name__ == "__main__":
    main()
