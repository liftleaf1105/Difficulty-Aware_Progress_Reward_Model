from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import torch.nn.functional as F

from prm.progress_estimator_v2 import (
    ProgressEstimatorFTheta,
    apply_rewind_augmentation,
    assemble_global_progress,
    compute_ftheta_loss,
    compute_pbrs_reward,
    mix_anchor_targets,
)
from prm.stage_detector_v2 import (
    StageDetectorGPhi,
    StageStateMachine,
    select_stage_pointer_anchors,
)

L_STAR_PERCENTILE = 10.0

# --weight_mode choice -> string stored as "weight_mode" in the checkpoint. "v1_ld" reuses the label
# prm/train_ftheta.py (v1) has always written, so one formula has one name.
WEIGHT_MODE_LABELS = {
    "v1_ld": "p6_D_log_1_plus_L_over_D",
    "v2_lstar": "p6_D_log_1_plus_L_over_L_star_p10",
}
# Local-progress target; prm/train_ftheta_v2_3stage.py overrides it together with project_onto_vec.
LABEL_MODE = "p10_proj_vec"


def load_npz_split(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    ep_types = np.asarray([str(e) for e in data["ep_types"]])
    return {
        "z_seq": data["z_seq"].astype(np.float32),          # (N, T, D)
        "stages": data["stages"].astype(np.int64),          # (N, T)
        "text_embs": data["text_embs"].astype(np.float32),  # (K, D)
        "ep_types": ep_types,                               # (N,)
        "ep_subtypes": (
            np.asarray([str(e) for e in data["ep_subtypes"]]) if "ep_subtypes" in data.files else ep_types
        ),
        "task_ids": data["task_ids"].astype(np.int64),      # (N,)
        "instructions": [str(s) for s in data["instructions"]],
    }


def ordered_ep_types(ep_types: np.ndarray) -> list[str]:
    """Unique ep_types in first-appearance order, experts first."""
    seen = list(dict.fromkeys(str(e) for e in ep_types))
    return [e for e in seen if e.startswith("expert")] + [e for e in seen if not e.startswith("expert")]


def compute_delta_z_stride(z_seq: torch.Tensor, stride: int = 1) -> torch.Tensor:
    """
    Causal visual difference:
      stride == 0 -> all zeros (ablation without delta_z_t)
      stride == 1 -> z_t - z_{t-1}
      stride >  1 -> z_t - z_{max(0, t - stride)}
    """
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


def stage_boundaries(st: np.ndarray, num_active: int) -> np.ndarray:
    """bounds[j] = first t with stage >= j + 1 (i.e. T_{j+1}), or -1 if never reached. Shape (num_active,)."""
    out = np.full(num_active, -1, dtype=np.int64)
    for j in range(num_active):
        idx = np.where(st >= j + 1)[0]
        if len(idx) > 0:
            out[j] = int(idx[0])
    return out


def compute_difficulty_weights_p6(
    train_data: dict,
    num_active: int = 2,
    eps: float = 1e-8,
    weight_mode: str = "v2_lstar",
) -> tuple[dict, dict]:
    """
    PDF Section (1) / pp. 2-3 Difficulty weights from expert demonstrations:
        L_k     = sum_{t=T_k+1}^{T_{k+1}} ||z_t - z_{t-1}||_2
        D_k     = ||z_{T_{k+1}} - z_{T_k}||_2
        L_k^*   = 10th percentile of successful-expert L_k(xi)
        tau_k   = L_k / (L_k^* + eps)      weight_mode="v2_lstar" (default)
                = L_k / max(D_k, 1e-6)     weight_mode="v1_ld" (same as prm/train_ftheta.py)
        s_k     = D_k * log(1 + tau_k)
        w_k     = s_k / sum_j s_j,    u_k = sum_{j < k} w_j
    """
    if weight_mode not in WEIGHT_MODE_LABELS:
        raise ValueError(f"weight_mode={weight_mode!r}; expected one of {sorted(WEIGHT_MODE_LABELS)}")

    z_all = train_data["z_seq"]
    st_all = train_data["stages"]
    ep_types = train_data["ep_types"]
    task_ids = train_data["task_ids"]

    stats = {k: {"D": [], "L": [], "tau": [], "s": [], "disp": [], "steps": []} for k in range(num_active)}
    task_disp_clean = {k: {} for k in range(num_active)}
    task_disp_var = {k: {} for k in range(num_active)}
    clean_segments = {k: [] for k in range(num_active)}
    all_succ_L = {k: [] for k in range(num_active)}
    n_clean_valid = 0

    # Pass 1: Collect successful-expert segment lengths for a robust L_k^* reference.
    for z, st, et, tid in zip(z_all, st_all, ep_types, task_ids):
        et_str = str(et)
        if not et_str.startswith("expert"):
            continue
        b = stage_boundaries(st, num_active)
        if np.any(b < 0):
            continue
        boundaries = [0] + b.tolist()
        is_clean = et_str == "expert_clean"
        n_clean_valid += int(is_clean)

        for k in range(num_active):
            a, e = boundaries[k], boundaries[k + 1]
            if e <= a:
                continue
            seg = z[a : e + 1]
            disp = seg[-1] - seg[0]
            L = float(np.linalg.norm(seg[1:] - seg[:-1], axis=-1).sum())
            all_succ_L[k].append(L)

            if is_clean:
                D = float(np.linalg.norm(disp))
                clean_segments[k].append((D, L, disp, e - a))
                task_disp_clean[k].setdefault(int(tid), []).append(disp)
            else:
                task_disp_var[k].setdefault(int(tid), []).append(disp)

    # A lower percentile is less sensitive to a single anomalously short path than the minimum.
    L_star = np.array(
        [np.percentile(all_succ_L[k], L_STAR_PERCENTILE) for k in range(num_active)],
        dtype=np.float32,
    )

    # Pass 2: Compute tortuosity tau_k (L_k / L_k^* or L_k / D_k) and difficulty s_k = D_k * log(1 + tau_k)
    for k in range(num_active):
        for D, L, disp, n_steps in clean_segments[k]:
            if weight_mode == "v1_ld":
                tau = L / max(D, 1e-6)
            else:
                tau = L / (float(L_star[k]) + eps)
            s = D * math.log(1.0 + tau)
            stats[k]["D"].append(D)
            stats[k]["L"].append(L)
            stats[k]["tau"].append(tau)
            stats[k]["s"].append(s)
            stats[k]["disp"].append(disp)
            stats[k]["steps"].append(n_steps)

    s_mean = np.array([np.mean(stats[k]["s"]) for k in range(num_active)], dtype=np.float32)
    w = s_mean / max(float(s_mean.sum()), 1e-8)
    u = np.concatenate([[0.0], np.cumsum(w[:-1])]).astype(np.float32)

    ref_info = {"mean_disp": {}, "task_disp": {}}
    tau_def = "L_k / D_k" if weight_mode == "v1_ld" else f"L_k / L*_k[p{L_STAR_PERCENTILE:g}]"
    print(
        f"=== Offline Difficulty Weights [{weight_mode}] (tau_k = {tau_def}, "
        f"s_k = D_k * log(1 + tau_k)) | "
        f"valid expert_clean={n_clean_valid} ==="
    )
    for k in range(num_active):
        disps = np.stack(stats[k]["disp"], axis=0)
        ref_info["mean_disp"][k] = disps.mean(axis=0).astype(np.float32)

        v_hat = disps / (np.linalg.norm(disps, axis=-1, keepdims=True) + 1e-12)
        cos_mat = v_hat @ v_hat.T
        triu = cos_mat[np.triu_indices(len(v_hat), k=1)]
        cos_mean, cos_std, cos_min, cos_p10 = (
            float(triu.mean()),
            float(triu.std()),
            float(triu.min()),
            float(np.percentile(triu, 10)),
        )

        per_task = {}
        all_tids = set(task_disp_clean[k].keys()) | set(task_disp_var[k].keys())
        for tid in all_tids:
            src = task_disp_clean[k][tid] if tid in task_disp_clean[k] else task_disp_var[k][tid]
            per_task[tid] = np.mean(src, axis=0).astype(np.float32)
        ref_info["task_disp"][k] = per_task

        print(
            f"  Stage {k} | steps={np.mean(stats[k]['steps']):4.1f} | D_{k}={np.mean(stats[k]['D']):.4f} | "
            f"L_{k}={np.mean(stats[k]['L']):.4f} | L*_{k}={L_star[k]:.4f} | "
            f"tau_{k}={np.mean(stats[k]['tau']):.3f} | s_{k}={s_mean[k]:.4f} | "
            f"w_{k}={w[k]:.4f} | u_{k}={u[k]:.4f}"
        )
        print(
            f"          | expert_clean v_hat_{k} pairwise cos: "
            f"mean={cos_mean:.3f} +/- {cos_std:.3f} (p10={cos_p10:.3f}, min={cos_min:.3f}) | "
            f"same-task lookup={len(per_task)} task_ids"
        )
    print(f"  Done    | u_{num_active}=1.0000 | asymmetry max(w)/min(w)={w.max()/max(w.min(), 1e-8):.2f}x\n")

    return {"s": s_mean, "w": w, "u": u, "L_star": L_star}, ref_info

def project_onto_vec(delta_pts: np.ndarray, disp_vec: np.ndarray) -> np.ndarray:
    """
    PDF Section (1) Subtask progress projection:
        p_t*(k) = clip( <z_t - z_{T_k}, u_k> / ||z_{T_{k+1}} - z_{T_k}||_2, 0, 1 )
    """
    denom = float(np.dot(disp_vec, disp_vec)) + 1e-12
    proj = (delta_pts @ disp_vec) / denom
    return np.clip(proj, 0.0, 1.0).astype(np.float32)


def build_p10_targets(
    data: dict,
    ref_info: dict,
    include_neg_proj: bool = False,
    neg_ref_mode: str = "same_task",
    num_active: int = 2,
) -> dict:
    """Build start-to-end vector projection targets p_t*(k) in [0, 1] for every active stage k < num_active."""
    z_all = data["z_seq"]
    st_all = data["stages"]
    task_ids = data["task_ids"]
    N, T, _ = z_all.shape

    p_target = np.zeros((N, T), dtype=np.float32)
    prog_mask = np.zeros((N, T), dtype=np.bool_)
    active_mask = st_all < num_active
    t_bounds = np.full((N, num_active), -1, dtype=np.int64)

    def get_fallback_disp(stage_k: int, tid: int) -> np.ndarray:
        if neg_ref_mode == "same_task" and tid in ref_info["task_disp"][stage_k]:
            return ref_info["task_disp"][stage_k][tid]
        return ref_info["mean_disp"][stage_k]

    for i in range(N):
        z = z_all[i]
        st = st_all[i]
        tid = int(task_ids[i])
        b = stage_boundaries(st, num_active)
        t_bounds[i] = b

        for k in range(num_active):
            start = 0 if k == 0 else int(b[k - 1])
            if start < 0:
                continue
            end = int(b[k])
            idx = np.where(st == k)[0]
            if len(idx) == 0:
                continue
            complete = end > start
            disp = (z[end] - z[start]) if complete else get_fallback_disp(k, tid)
            p_target[i, idx] = project_onto_vec(z[idx] - z[start], disp)
            if complete or include_neg_proj:
                prog_mask[i, idx] = True

    return {
        "p_target": torch.from_numpy(p_target),
        "prog_mask": torch.from_numpy(prog_mask),
        "active_mask": torch.from_numpy(active_mask),
        "t_bounds": torch.from_numpy(t_bounds),
    }


def inspect_p10_profiles(data: dict, ref_info: dict, num_active: int = 2):
    """Label sanity check: start->peak->end, TV, std(dp), neg_dp%, and same_task vs mean."""
    ep_types = data["ep_types"]
    stages = data["stages"]
    all_types = ordered_ep_types(ep_types)

    for mode in ("same_task", "mean"):
        tgt = build_p10_targets(data, ref_info, include_neg_proj=True, neg_ref_mode=mode, num_active=num_active)
        p = tgt["p_target"].numpy()
        title = (
            "Label Diagnostics (Incomplete negs use SAME-TASK expert v_k)"
            if mode == "same_task"
            else "Comparison: Incomplete negs use GLOBAL MEAN v_bar_k"
        )
        print(f"=== {title} ===")
        print(
            f"  {'ep_type':18s} | {'st':2s} | {'n':3s} | {'start->peak->end':18s} | "
            f"{'TV':6s} | {'std(dp)':7s} | {'neg_dp%':7s}"
        )
        ep_order = all_types if mode == "same_task" else [e for e in all_types if not e.startswith("expert")]
        for et in ep_order:
            mask = ep_types == et
            for k in range(num_active):
                starts, peaks, ends, tvs, stds, negs = [], [], [], [], [], []
                for i in np.where(mask)[0]:
                    idx = np.where(stages[i] == k)[0]
                    if len(idx) == 0:
                        continue
                    v = p[i, idx]
                    starts.append(v[0])
                    peaks.append(v.max())
                    ends.append(v[-1])
                    if len(v) > 1:
                        dp = np.diff(v)
                        tvs.append(float(np.abs(dp).sum()))
                        stds.append(float(np.std(dp)))
                        negs.append(float((dp < -0.005).mean() * 100.0))
                if not starts:
                    continue
                s_str = f"{np.mean(starts):.2f}->{np.mean(peaks):.2f}->{np.mean(ends):.2f}"
                tv = np.mean(tvs) if tvs else 0.0
                sd = np.mean(stds) if stds else 0.0
                ng = np.mean(negs) if negs else 0.0
                print(f"  {et:18s} | S{k} | {len(starts):3d} | {s_str:18s} | {tv:6.2f} | {sd:7.4f} | {ng:6.1f}%")
        print()


def build_anchors_batch(
    z_seq: torch.Tensor,
    stages: torch.Tensor,
    t_bounds: torch.Tensor,
    jitter: bool = False,
) -> torch.Tensor:
    """Ground-truth subtask start anchor z_{T_k} for every frame of stage k."""
    B, T, _ = z_seq.shape
    num_active = t_bounds.shape[1]
    device = z_seq.device
    t_idx = torch.arange(T, device=device).unsqueeze(0).expand(B, -1)
    anc_idx = torch.zeros((B, T), dtype=torch.long, device=device)
    tb = t_bounds.cpu().numpy()

    for b in range(B):
        for k in range(1, num_active + 1):
            t_k = int(tb[b, k - 1])
            if t_k < 0:
                continue
            if jitter and k < num_active:
                eps = int(torch.randint(-1, 3, (1,)).item())
                t_next = int(tb[b, k])
                hi = (t_next - 1) if t_next > 1 else (T - 1)
                t_eff = max(0, min(t_k + eps, hi))
            else:
                t_eff = t_k
            m = stages[b] == k
            if m.any():
                anc_idx[b, m] = torch.minimum(t_idx[b, m], torch.full_like(t_idx[b, m], t_eff))

    return z_seq[torch.arange(B, device=device).unsqueeze(1), anc_idx]


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-8 or np.std(y) < 1e-8:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


@torch.no_grad()
def eval_oracle_ftheta(
    f_theta: ProgressEstimatorFTheta,
    val_data: dict,
    val_tgt: dict,
    w_weights: np.ndarray,
    device: torch.device,
    diff_stride: int = 1,
    gamma: float = 0.9,
    anchor_seq_override: torch.Tensor | None = None,
) -> dict:
    f_theta.eval()
    num_active = len(w_weights)
    z_seq = torch.from_numpy(val_data["z_seq"]).to(device)
    stages = torch.from_numpy(val_data["stages"]).to(device)
    text_embs = torch.from_numpy(val_data["text_embs"]).to(device)

    anc_seq = (
        build_anchors_batch(z_seq, stages, val_tgt["t_bounds"], jitter=False)
        if anchor_seq_override is None
        else anchor_seq_override.to(device)
    )
    stage_text_seq = text_embs[stages]
    dz_seq = compute_delta_z_stride(z_seq, stride=diff_stride)

    _, _, pred_p = f_theta(z_seq, anc_seq, stage_text_seq, delta_z_seq=dz_seq)
    _, _, pred_p_zero = f_theta(z_seq, anc_seq, stage_text_seq, delta_z_seq=torch.zeros_like(z_seq))
    pred_global = assemble_global_progress(pred_p, stages, w_weights)

    p_hat = pred_p.cpu().numpy()
    p_zero = pred_p_zero.cpu().numpy()
    P_hat = pred_global.cpu().numpy()
    p_star = val_tgt["p_target"].numpy()
    P_star = assemble_global_progress(
        val_tgt["p_target"], torch.from_numpy(val_data["stages"]), w_weights
    ).numpy()

    prog_m = val_tgt["prog_mask"].numpy()
    active_m = val_tgt["active_mask"].numpy()
    stages_np = val_data["stages"]
    ep_types = val_data["ep_types"]

    out = {
        "local_mae": float(np.abs(p_hat[prog_m] - p_star[prog_m]).mean()),
        "global_mae": float(np.abs(P_hat[prog_m] - P_star[prog_m]).mean()),
        "cf_stall_gap": float(np.abs(p_zero[active_m] - p_hat[active_m]).mean()),
    }
    rhos = {k: [] for k in range(num_active)}
    for k in range(num_active):
        mk = prog_m & (stages_np == k)
        out[f"s{k}_mae"] = float(np.abs(p_hat[mk] - p_star[mk]).mean()) if mk.any() else float("nan")

    dp_pearsons, pbrs_pearsons = [], []
    for i in range(len(ep_types)):
        for k in range(num_active):
            m = prog_m[i] & (stages_np[i] == k)
            if m.sum() >= 4:
                r = spearman_corr(p_hat[i, m], p_star[i, m])
                if not math.isnan(r):
                    rhos[k].append(r)

        if str(ep_types[i]).startswith("expert"):
            done_idx = np.where(stages_np[i] >= num_active)[0]
            end_t = int(done_idx[0]) if len(done_idx) > 0 else (P_hat.shape[1] - 1)
            if end_t >= 4:
                dP_hat = P_hat[i, 1 : end_t + 1] - P_hat[i, :end_t]
                dP_star = P_star[i, 1 : end_t + 1] - P_star[i, :end_t]
                r_dp = pearson_corr(dP_hat, dP_star)
                if not math.isnan(r_dp):
                    dp_pearsons.append(r_dp)

                pbrs_hat = compute_pbrs_reward(torch.from_numpy(P_hat[i, : end_t + 1]), gamma=gamma).numpy()
                pbrs_star = compute_pbrs_reward(torch.from_numpy(P_star[i, : end_t + 1]), gamma=gamma).numpy()
                r_pbrs = pearson_corr(pbrs_hat, pbrs_star)
                if not math.isnan(r_pbrs):
                    pbrs_pearsons.append(r_pbrs)

    for k in range(num_active):
        out[f"rho_s{k}"] = float(np.mean(rhos[k])) if rhos[k] else float("nan")
    out["step_dp_pearson"] = float(np.mean(dp_pearsons)) if dp_pearsons else float("nan")
    out["step_pbrs_pearson"] = float(np.mean(pbrs_pearsons)) if pbrs_pearsons else float("nan")
    return out


@torch.no_grad()
def eval_end_to_end(
    g_phi: StageDetectorGPhi,
    f_theta: ProgressEstimatorFTheta,
    val_data: dict,
    val_tgt: dict,
    w_weights: np.ndarray,
    device: torch.device,
    ema_alpha: float,
    fwd_frames: int,
    bwd_frames: int,
    fwd_done_frames: int | None = None,
    diff_stride: int = 1,
    gamma: float = 0.9,
    use_pointer_anchors: bool = False,
    allow_done_regression: bool = False,
    verbose: bool = True,
):
    g_phi.eval()
    f_theta.eval()

    z_all = torch.from_numpy(val_data["z_seq"]).to(device)
    gt_stages = val_data["stages"]
    text_embs = torch.from_numpy(val_data["text_embs"]).to(device)
    ep_types = val_data["ep_types"]
    ep_subtypes = val_data["ep_subtypes"]
    N, T, _ = z_all.shape
    K = text_embs.shape[0]

    if use_pointer_anchors and hasattr(g_phi, "W_key"):
        _, raw_probs_all, _, ptr_all = g_phi(z_all, text_embs, return_pointer=True)
        ptr_z_hat_all = ptr_all["z_hat_tk_all"]  # (N, K, T, D)
    else:
        _, raw_probs_all, _ = g_phi(z_all, text_embs)
        ptr_z_hat_all = None

    sm = StageStateMachine(
        num_stages=K,
        ema_alpha=ema_alpha,
        fwd_frames=fwd_frames,
        bwd_frames=bwd_frames,
        allow_done_regression=allow_done_regression,
        fwd_done_frames=fwd_done_frames,
    )

    pred_stages_list, pred_P_list, pred_p_list, pred_p_zero_list, pbrs_sum_list = [], [], [], [], []
    t_idx = torch.arange(T, device=device)
    for i in range(N):
        st_i, _, anc_sm_i = sm.run_sequence(raw_probs_all[i], z_all[i])
        if ptr_z_hat_all is not None:
            anc_i = ptr_z_hat_all[i, st_i, t_idx]
        else:
            anc_i = anc_sm_i

        stage_text_i = text_embs[st_i]
        dz_i = compute_delta_z_stride(z_all[i].unsqueeze(0), stride=diff_stride)
        _, _, p_i = f_theta(
            z_all[i].unsqueeze(0), anc_i.unsqueeze(0), stage_text_i.unsqueeze(0), delta_z_seq=dz_i
        )
        _, _, p_i_zero = f_theta(
            z_all[i].unsqueeze(0),
            anc_i.unsqueeze(0),
            stage_text_i.unsqueeze(0),
            delta_z_seq=torch.zeros_like(z_all[i].unsqueeze(0)),
        )
        P_i = assemble_global_progress(p_i.squeeze(0), st_i, w_weights)
        pbrs_i = compute_pbrs_reward(P_i, gamma=gamma)

        pred_stages_list.append(st_i.cpu().numpy())
        pred_P_list.append(P_i.cpu().numpy())
        pred_p_list.append(p_i.squeeze(0).cpu().numpy())
        pred_p_zero_list.append(p_i_zero.squeeze(0).cpu().numpy())
        pbrs_sum_list.append(float(pbrs_i.sum().item()))

    pred_stages = np.stack(pred_stages_list, axis=0)
    pred_P = np.stack(pred_P_list, axis=0)
    pred_p = np.stack(pred_p_list, axis=0)
    pred_p_zero = np.stack(pred_p_zero_list, axis=0)
    pbrs_sum = np.asarray(pbrs_sum_list)
    net_dp = pred_P[:, -1] - pred_P[:, 0]
    gt_stages_tensor = torch.from_numpy(gt_stages).to(device)
    P_star = assemble_global_progress(
        val_tgt["p_target"].to(device), gt_stages_tensor, w_weights
    ).cpu().numpy()
    prog_mask = val_tgt["prog_mask"].cpu().numpy()
    global_mae = float(np.abs(pred_P[prog_mask] - P_star[prog_mask]).mean())
    active_pred_mask = pred_stages < len(w_weights)
    cf_stall_gap = (
        float(np.abs(pred_p_zero[active_pred_mask] - pred_p[active_pred_mask]).mean())
        if active_pred_mask.any()
        else 0.0
    )

    dp_pearsons, pbrs_pearsons = [], []
    num_active = len(w_weights)
    for i, ep_type in enumerate(ep_types):
        if not str(ep_type).startswith("expert"):
            continue
        done_idx = np.where(gt_stages[i] >= num_active)[0]
        end_t = int(done_idx[0]) if len(done_idx) else pred_P.shape[1] - 1
        if end_t < 4:
            continue
        pred_dp = np.diff(pred_P[i, : end_t + 1])
        target_dp = np.diff(P_star[i, : end_t + 1])
        dp_corr = pearson_corr(pred_dp, target_dp)
        if not math.isnan(dp_corr):
            dp_pearsons.append(dp_corr)
        pred_pbrs = compute_pbrs_reward(torch.from_numpy(pred_P[i, : end_t + 1]), gamma=gamma).numpy()
        target_pbrs = compute_pbrs_reward(torch.from_numpy(P_star[i, : end_t + 1]), gamma=gamma).numpy()
        pbrs_corr = pearson_corr(pred_pbrs, target_pbrs)
        if not math.isnan(pbrs_corr):
            pbrs_pearsons.append(pbrs_corr)

    metrics = {
        "stage_accuracy": float((pred_stages == gt_stages).mean()),
        "global_mae": global_mae,
        "cf_stall_gap": cf_stall_gap,
        "step_dp_pearson": float(np.mean(dp_pearsons)) if dp_pearsons else float("nan"),
        "step_pbrs_pearson": float(np.mean(pbrs_pearsons)) if pbrs_pearsons else float("nan"),
    }

    fd = fwd_frames if fwd_done_frames is None else fwd_done_frames
    w_str = ", ".join(f"{w:.3f}" for w in w_weights)
    anc_mode = "pointer_attn" if (use_pointer_anchors and ptr_z_hat_all is not None) else "state_machine"
    eval_label = (
        "#3 Predicted stage + pointer anchor"
        if anc_mode == "pointer_attn"
        else "State-machine cached anchor"
    )
    if verbose:
        print(
            f"\n=== {eval_label}: END-TO-END (g_phi[{anc_mode}] -> "
            f"StateMachine(ema={ema_alpha}, fwd={fwd_frames}, fwd_done={fd}, "
            f"bwd={bwd_frames}, allow_done_regression={allow_done_regression}) -> f_theta) ==="
        )
        dp_str = (
            f"{metrics['step_dp_pearson']:.3f}"
            if not math.isnan(metrics["step_dp_pearson"])
            else "nan"
        )
        pbrs_str = (
            f"{metrics['step_pbrs_pearson']:.3f}"
            if not math.isnan(metrics["step_pbrs_pearson"])
            else "nan"
        )
        print(
            f"Stage Acc: {metrics['stage_accuracy']*100:.2f}% | Global P MAE={global_mae:.4f} | "
            f"Step dP Pearson={dp_str} | Step PBRS Pearson={pbrs_str} | "
            f"CF Stall Gap={cf_stall_gap:.4f} | Weights w=[{w_str}]"
        )
        print(
            f"  {'ep_type':22s} | {'n':2s} | {'GT max':6s} | {'max_st':6s} | {'P_end':6s} | {'P_max':6s} | "
            f"{'P_end-P0':8s} | {'sum(PBRS)':9s}"
        )

    def row(label: str, m: np.ndarray):
        print(
            f"  {label:22s} | {int(m.sum()):2d} | "
            f"{gt_stages[m].max(axis=1).mean():6.2f} | "
            f"{pred_stages[m].max(axis=1).mean():6.2f} | "
            f"{pred_P[m, -1].mean():6.3f} | "
            f"{pred_P[m].max(axis=1).mean():6.3f} | "
            f"{net_dp[m].mean():+8.3f} | "
            f"{pbrs_sum[m].mean():+9.3f}"
        )

    if verbose:
        for et in ordered_ep_types(ep_types):
            m = ep_types == et
            row(et, m)
            subs = list(dict.fromkeys(ep_subtypes[m].tolist()))
            if len(subs) > 1:
                for sub in subs:
                    row(f"  - {sub}", m & (ep_subtypes == sub))
    return metrics


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task_name", type=str, default="plate-slide-v2")
    p.add_argument(
        "--weight_mode",
        choices=sorted(WEIGHT_MODE_LABELS),
        default="v2_lstar",
        help="Stage difficulty weights: v1_ld = D*log(1+L/D), v2_lstar = D*log(1+L/L*_p10) (default)",
    )
    p.add_argument("--use_v2_data", action="store_true", help="Load <task_name>_v2_{train,val}.npz generated by train_gphi_v2_miss_gate.py")
    p.add_argument("--include_neg_proj", action="store_true", help="Include projection labels of incomplete negatives in L_value")
    p.add_argument("--diff_stride", type=int, default=1, help="Frame stride for delta_z_t (0=zero ablation, 1=single-step, 4=4-frame)")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lam_diff", type=float, default=2.0)
    p.add_argument("--lam_stall", type=float, default=1.0)
    p.add_argument("--lam_rank", type=float, default=0.2)
    p.add_argument("--use_gru", action="store_true", help="Enable optional GRU hidden state (h_t) inside f_theta (PDF p.6)")
    p.add_argument("--midpoint_bins", action="store_true", help="Use exact midpoint bin centers c_b = (b - 0.5)/B (PDF p.7)")
    p.add_argument("--rewind_prob", type=float, default=0.5, help="Probability of applying Rewind Augmentation per episode (PDF p.8)")
    p.add_argument("--scheduled_sampling", action="store_true", help="Anneal anchor z_{T_k} from GT z_{T_k}* to g_phi pointer z_hat_{T_k} (PDF p.6)")
    p.add_argument(
        "--use_pointer_anchors",
        action="store_true",
        help="Require a pointer-supervised g_phi checkpoint for evaluation",
    )
    p.add_argument("--inspect_only", action="store_true", help="Only inspect p.6 weights, v_hat cosine sim, and label diagnostics")
    p.add_argument("--eval_only", action="store_true", help="Skip training; evaluate the checkpoint at --ckpt_path")
    p.add_argument("--ckpt_path", type=str, default=None, help="Output path (default: prm_ckpt/<task_name>_ftheta_best.pt)")
    p.add_argument("--gphi_ckpt", type=str, default=None, help="g_phi checkpoint path (auto-detects _gphi_ztk.pt, _gphi_v2.pt, or _gphi_best.pt)")
    p.add_argument("--sm_ema", type=float, default=0.7)
    p.add_argument("--sm_fwd", type=int, default=1)
    p.add_argument("--sm_fwd_done", type=int, default=3)
    p.add_argument("--sm_bwd", type=int, default=2)
    p.add_argument("--sm_allow_done_regression", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    print("Starting f_theta training script...", flush=True)
    task_name = args.task_name
    torch.manual_seed(42)
    np.random.seed(42)

    print("Checking compute device...", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}", flush=True)
    data_dir = ROOT_DIR / "prm_data"
    ckpt_dir = ROOT_DIR / "prm_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    data_prefix = f"{task_name}_v2" if args.use_v2_data else task_name
    print(f"Loading {data_prefix} train/validation datasets...", flush=True)
    train_data = load_npz_split(data_dir / f"{data_prefix}_train.npz")
    val_data = load_npz_split(data_dir / f"{data_prefix}_val.npz")
    K = train_data["text_embs"].shape[0]
    num_active = K - 1
    print(
        f"Task: {task_name} (data={data_prefix}) | K={K} | num_active={num_active} | "
        f"instructions={train_data['instructions']}\n",
        flush=True,
    )

    # 1. Offline difficulty weights + pairwise v_hat cosine diagnostics
    diff_stats, ref_info = compute_difficulty_weights_p6(
        train_data, num_active=num_active, weight_mode=args.weight_mode
    )
    w_weights = diff_stats["w"]

    if args.inspect_only:
        inspect_p10_profiles(train_data, ref_info, num_active=num_active)
        return

    # 2. Start-to-end vector projection targets
    train_tgt = build_p10_targets(
        train_data, ref_info, include_neg_proj=args.include_neg_proj, neg_ref_mode="same_task", num_active=num_active
    )
    val_tgt = build_p10_targets(
        val_data, ref_info, include_neg_proj=False, neg_ref_mode="mean", num_active=num_active
    )

    # Resolve g_phi checkpoint (used for scheduled sampling if enabled and for end-to-end eval)
    if args.gphi_ckpt is not None:
        gphi_path = Path(args.gphi_ckpt)
    elif (ckpt_dir / f"{task_name}_gphi_ztk.pt").exists():
        gphi_path = ckpt_dir / f"{task_name}_gphi_ztk.pt"
    elif (ckpt_dir / f"{task_name}_gphi_v2.pt").exists():
        gphi_path = ckpt_dir / f"{task_name}_gphi_v2.pt"
    else:
        gphi_path = ckpt_dir / f"{task_name}_gphi_best.pt"

    g_phi = None
    g_ckpt = None
    if gphi_path.exists():
        g_ckpt = torch.load(gphi_path, map_location=device, weights_only=False)
        g_phi = StageDetectorGPhi(**g_ckpt["config"]).to(device)
        requires_pointer = args.scheduled_sampling or args.use_pointer_anchors
        if requires_pointer and (
            not hasattr(g_phi, "W_key")
            or g_ckpt.get("pointer_supervision_version") != 1
        ):
            raise ValueError(
                f"{gphi_path} is not marked as pointer-supervised; retrain g_phi with "
                "pointer loss before scheduled sampling or pointer-anchor evaluation."
            )
        g_phi.load_state_dict(
            g_ckpt["model_state_dict"],
            strict=requires_pointer,
        )
        g_phi.eval()
        print(f"Loaded g_phi checkpoint: {gphi_path}", flush=True)
    elif args.scheduled_sampling or args.use_pointer_anchors:
        raise FileNotFoundError(
            f"Pointer-anchor training/evaluation requires a valid g_phi checkpoint, but {gphi_path} was not found."
        )

    print(
        f"Training config: use_gru={args.use_gru} | midpoint_bins={args.midpoint_bins} | "
        f"scheduled_sampling={args.scheduled_sampling} | rewind_prob={args.rewind_prob} | "
        f"include_neg_proj={args.include_neg_proj} | diff_stride={args.diff_stride} | "
        f"lam=(diff:{args.lam_diff}, stall:{args.lam_stall}, rank:{args.lam_rank})",
        flush=True,
    )
    print(
        f"Train frames: prog_mask={int(train_tgt['prog_mask'].sum())} | "
        f"active_mask(for counterfactual L_stall)={int(train_tgt['active_mask'].sum())}\n",
        flush=True,
    )

    val_pointer_anchor_seq = None
    has_supervised_pointer = (
        g_phi is not None
        and hasattr(g_phi, "W_key")
        and g_ckpt.get("pointer_supervision_version") == 1
    )
    if has_supervised_pointer:
        print("Computing validation pointer anchors...", flush=True)
        val_z = torch.from_numpy(val_data["z_seq"]).to(device)
        val_stages = torch.from_numpy(val_data["stages"]).to(device)
        val_text = torch.from_numpy(val_data["text_embs"]).to(device)
        with torch.no_grad():
            _, _, _, val_pointer = g_phi(val_z, val_text, return_pointer=True)
            val_pointer_anchor_seq = select_stage_pointer_anchors(
                val_pointer["z_hat_tk_all"], val_stages
            )
        print("Validation pointer anchors ready.", flush=True)

    embed_dim = train_data["z_seq"].shape[-1]
    model_cfg = {
        "embed_dim": embed_dim,
        "hidden_dim": 256,
        "num_blocks": 3,
        "num_bins": 51,
        "dropout": 0.15,
        "use_gru": bool(args.use_gru),
        "midpoint_bins": bool(args.midpoint_bins),
    }
    f_theta = ProgressEstimatorFTheta(**model_cfg).to(device)

    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else ckpt_dir / f"{task_name}_ftheta_best.pt"

    if not args.eval_only:
        print(f"Starting f_theta training for {args.epochs} epochs...", flush=True)
        batch_size = 16
        feature_noise_std = 0.01
        optimizer = torch.optim.AdamW(f_theta.parameters(), lr=1e-3, weight_decay=1e-2)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

        z_train_all = torch.from_numpy(train_data["z_seq"])
        st_train_all = torch.from_numpy(train_data["stages"])
        text_embs_dev = torch.from_numpy(train_data["text_embs"]).to(device)
        N_train = z_train_all.shape[0]

        best_score = -1e9
        best_epoch = -1
        t0 = time.perf_counter()

        for ep in range(1, args.epochs + 1):
            f_theta.train()
            perm = torch.randperm(N_train)
            tot_loss = tot_prog = tot_diff = tot_stall = tot_rank = 0.0
            n_b = 0

            for start in range(0, N_train, batch_size):
                idx = perm[start : start + batch_size]
                z_b = z_train_all[idx].to(device)
                st_b = st_train_all[idx].to(device)
                p_tgt_b = train_tgt["p_target"][idx].to(device)
                prog_m_b = train_tgt["prog_mask"][idx].to(device)
                tb_b = train_tgt["t_bounds"][idx]

                if feature_noise_std > 0:
                    z_b = F.normalize(z_b + torch.randn_like(z_b) * feature_noise_std, dim=-1, eps=1e-6)

                anc_b = build_anchors_batch(z_b, st_b, tb_b, jitter=True)
                stage_text_b = text_embs_dev[st_b]

                # PDF p.6: Scheduled sampling of z_{T_k} between GT z_{T_k}* and g_phi pointer z_hat_{T_k}
                if args.scheduled_sampling and g_phi is not None and hasattr(g_phi, "W_key"):
                    with torch.no_grad():
                        _, _, _, ptr_b = g_phi(z_b, text_embs_dev, return_pointer=True)
                    hard_ptr_anchors = select_stage_pointer_anchors(
                        ptr_b["z_hat_tk_all"], st_b
                    )
                    anc_b = mix_anchor_targets(
                        anc_b, hard_ptr_anchors, progress_frac=ep / args.epochs
                    )

                # PDF p.8: Rewind augmentation for regression consistency
                if args.rewind_prob > 0.0:
                    z_b, anc_b, stage_text_b, p_tgt_b, st_b, prog_m_b = apply_rewind_augmentation(
                        z_b, anc_b, stage_text_b, p_tgt_b, st_b, prog_m_b, rewind_prob=args.rewind_prob
                    )

                active_m_b = st_b < num_active
                dz_b = compute_delta_z_stride(z_b, stride=args.diff_stride)

                loss, loss_dict = compute_ftheta_loss(
                    f_theta=f_theta,
                    z_seq=z_b,
                    anchor_seq=anc_b,
                    stage_text_seq=stage_text_b,
                    p_target=p_tgt_b,
                    stages=st_b,
                    prog_mask=prog_m_b,
                    active_mask=active_m_b,
                    stage_weights=w_weights,
                    delta_z_seq=dz_b,
                    sigma=0.04,
                    lam_diff=args.lam_diff,
                    lam_stall=args.lam_stall if args.diff_stride > 0 else 0.0,
                    lam_rank=args.lam_rank,
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(f_theta.parameters(), max_norm=1.0)
                optimizer.step()

                tot_loss += loss.item()
                tot_prog += loss_dict["loss_value"]
                tot_diff += loss_dict["loss_diff"]
                tot_stall += loss_dict["loss_stall"]
                tot_rank += loss_dict["loss_rank"]
                n_b += 1

            scheduler.step()

            if ep == 1 or ep % 15 == 0 or ep == args.epochs or ep >= 30:
                val_m = eval_oracle_ftheta(
                    f_theta,
                    val_data,
                    val_tgt,
                    w_weights,
                    device,
                    diff_stride=args.diff_stride,
                    anchor_seq_override=(
                        val_pointer_anchor_seq if args.scheduled_sampling else None
                    ),
                )
                if has_supervised_pointer:
                    selection_metrics = eval_end_to_end(
                        g_phi,
                        f_theta,
                        val_data,
                        val_tgt,
                        w_weights,
                        device,
                        ema_alpha=args.sm_ema,
                        fwd_frames=args.sm_fwd,
                        bwd_frames=args.sm_bwd,
                        fwd_done_frames=args.sm_fwd_done,
                        diff_stride=args.diff_stride,
                        use_pointer_anchors=True,
                        allow_done_regression=args.sm_allow_done_regression,
                        verbose=False,
                    )
                    selection_pbrs = selection_metrics["step_pbrs_pearson"]
                    if math.isnan(selection_pbrs):
                        selection_pbrs = 0.0
                    sel = (
                        selection_pbrs
                        - 2.0 * selection_metrics["global_mae"]
                        - selection_metrics["cf_stall_gap"]
                    )
                    selection_mode = "predicted_stage_pointer_anchor_v1"
                else:
                    selection_metrics = val_m
                    selection_pbrs = val_m["step_pbrs_pearson"]
                    if math.isnan(selection_pbrs):
                        selection_pbrs = 0.0
                    sel = (
                        selection_pbrs
                        - 2.0 * val_m["local_mae"]
                        - val_m["cf_stall_gap"]
                    )
                    selection_mode = "oracle_stage_validation"
                saved = ""
                if sel > best_score:
                    best_score = sel
                    best_epoch = ep
                    torch.save(
                        {
                            "model_state_dict": f_theta.state_dict(),
                            "config": model_cfg,
                            "task_name": task_name,
                            "num_stages": K,
                            "instructions": train_data["instructions"],
                            "label_mode": LABEL_MODE,
                            "weight_mode": WEIGHT_MODE_LABELS[args.weight_mode],
                            # L*_k only enters the v2_lstar formula
                            "l_star_percentile": (
                                L_STAR_PERCENTILE if args.weight_mode == "v2_lstar" else None
                            ),
                            "difficulty_L_star": (
                                diff_stats["L_star"].tolist() if args.weight_mode == "v2_lstar" else None
                            ),
                            "anchor_training_mode": (
                                "scheduled_hard_pointer_v1"
                                if args.scheduled_sampling
                                else "ground_truth"
                            ),
                            "pointer_supervision_version": (
                                g_ckpt.get("pointer_supervision_version")
                                if g_ckpt is not None
                                else None
                            ),
                            "checkpoint_selection_mode": selection_mode,
                            "checkpoint_selection_score": float(sel),
                            "checkpoint_selection_metrics": selection_metrics,
                            "checkpoint_selection_state_machine": {
                                "ema_alpha": args.sm_ema,
                                "fwd_frames": args.sm_fwd,
                                "fwd_done_frames": args.sm_fwd_done,
                                "bwd_frames": args.sm_bwd,
                                "allow_done_regression": args.sm_allow_done_regression,
                            },
                            "include_neg_proj": bool(args.include_neg_proj),
                            "diff_stride": args.diff_stride,
                            "difficulty_s": diff_stats["s"].tolist(),
                            "stage_weights_w": diff_stats["w"].tolist(),
                            "stage_offsets_u": diff_stats["u"].tolist(),
                            "best_epoch": best_epoch,
                            "val_metrics": val_m,
                        },
                        ckpt_path,
                    )
                    saved = "  <-- BEST"

                if ep == 1 or ep % 15 == 0 or ep == args.epochs:
                    print(
                        f"Epoch {ep:03d}/{args.epochs} | loss={tot_loss/n_b:.3f} "
                        f"(prog={tot_prog/n_b:.3f}, diff={tot_diff/n_b:.4f}, stall={tot_stall/n_b:.4f}, rank={tot_rank/n_b:.4f}) | "
                        f"MAE={val_m['local_mae']:.4f} | PBRS_r={val_m['step_pbrs_pearson']:.3f} | "
                        f"dP_r={val_m['step_dp_pearson']:.3f} | cf_stall={val_m['cf_stall_gap']:.4f} | "
                        f"selection[{selection_mode}]={sel:.4f}{saved}",
                        flush=True,
                    )

        elapsed = time.perf_counter() - t0
        print(f"\nTraining finished in {elapsed:.1f}s. Best checkpoint @ epoch {best_epoch} -> {ckpt_path}")

    f_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    if args.eval_only and args.scheduled_sampling and (
        f_ckpt.get("anchor_training_mode") != "scheduled_hard_pointer_v1"
        or f_ckpt.get("weight_mode") != WEIGHT_MODE_LABELS[args.weight_mode]
    ):
        raise ValueError(
            f"{ckpt_path} (weight_mode={f_ckpt.get('weight_mode')!r}) predates scheduled hard-pointer training "
            f"or was not made with --weight_mode {args.weight_mode}. Pass the matching --weight_mode, or train a "
            "new f_theta checkpoint before evaluating this configuration."
        )
    f_theta = ProgressEstimatorFTheta(**f_ckpt["config"]).to(device)
    f_theta.load_state_dict(f_ckpt["model_state_dict"])
    best_val = eval_oracle_ftheta(
        f_theta,
        val_data,
        val_tgt,
        w_weights,
        device,
        diff_stride=args.diff_stride,
        anchor_seq_override=val_pointer_anchor_seq,
    )
    if val_pointer_anchor_seq is None:
        mae_str = ", ".join(f"S{k}={best_val[f's{k}_mae']:.4f}" for k in range(num_active))
        rho_str = ", ".join(f"S{k}:{best_val[f'rho_s{k}']:.3f}" for k in range(num_active))
        print(
            f"\n=== BEST f_theta — GROUND-TRUTH ANCHOR / ORACLE STAGE "
            f"(Val: unseen task_ids) | ckpt={ckpt_path.name} ===\n"
            f"Local MAE={best_val['local_mae']:.4f} ({mae_str}) | Global P MAE={best_val['global_mae']:.4f}\n"
            f"Spearman rho=({rho_str}) | "
            f"Step dP Pearson r={best_val['step_dp_pearson']:.3f} | "
            f"Step PBRS Pearson r={best_val['step_pbrs_pearson']:.3f} | "
            f"CF Stall Gap={best_val['cf_stall_gap']:.4f}"
        )
    else:
        gt_anchor_val = eval_oracle_ftheta(
            f_theta,
            val_data,
            val_tgt,
            w_weights,
            device,
            diff_stride=args.diff_stride,
        )
        for label, metrics in (
            ("#1 Ground-truth anchor + oracle stage", gt_anchor_val),
            ("#2 Pointer anchor + oracle stage", best_val),
        ):
            print(
                f"\n=== {label} (Val: unseen task_ids) | ckpt={ckpt_path.name} ===\n"
                f"Local MAE={metrics['local_mae']:.4f} | Global P MAE={metrics['global_mae']:.4f} | "
                f"Step dP Pearson={metrics['step_dp_pearson']:.3f} | "
                f"Step PBRS Pearson={metrics['step_pbrs_pearson']:.3f} | "
                f"CF Stall Gap={metrics['cf_stall_gap']:.4f}"
            )

    if g_phi is not None:
        print(f"\n[end-to-end] g_phi = {gphi_path.name}")
        sm_configs = [(args.sm_ema, args.sm_fwd, args.sm_bwd, args.sm_fwd_done)]
        if task_name == "plate-slide-v2":
            sm_configs = [(0.5, 2, 3, None), (0.7, 1, 2, None)] + sm_configs
        for ema, fwd, bwd, fwd_done in sm_configs:
            eval_end_to_end(
                g_phi,
                f_theta,
                val_data,
                val_tgt,
                w_weights,
                device,
                ema_alpha=ema,
                fwd_frames=fwd,
                bwd_frames=bwd,
                fwd_done_frames=fwd_done,
                diff_stride=args.diff_stride,
                use_pointer_anchors=has_supervised_pointer,
                allow_done_regression=args.sm_allow_done_regression,
            )
    else:
        print(f"\n[end-to-end] skipped: {gphi_path} not found")


if __name__ == "__main__":
    main()