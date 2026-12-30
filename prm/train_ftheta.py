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

from prm.progress_estimator import (
    ProgressEstimatorFTheta,
    assemble_global_progress,
    compute_hl_gauss_target,
)
from prm.stage_detector import StageDetectorGPhi, StageStateMachine


def load_npz_split(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    ep_types = np.asarray([str(e) for e in data["ep_types"]])
    return {
        "z_seq": data["z_seq"].astype(np.float32),         # (N, T, 512)
        "stages": data["stages"].astype(np.int64),         # (N, T)
        "text_embs": data["text_embs"].astype(np.float32), # (K, 512)
        "ep_types": ep_types,                              # (N,)
        "ep_subtypes": (
            np.asarray([str(e) for e in data["ep_subtypes"]]) if "ep_subtypes" in data.files else ep_types
        ),
        "task_ids": data["task_ids"].astype(np.int64),     # (N,)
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


def compute_difficulty_weights_p6(train_data: dict, num_active: int = 2) -> tuple[dict, dict]:
    """
    p.6 Difficulty weights from clean expert demonstrations:
        L_k   = sum_{t=T_k+1}^{T_{k+1}} ||z_t - z_{t-1}||_2
        D_k   = ||z_{T_{k+1}} - z_{T_k}||_2
        tau_k = L_k / D_k
        s_k   = D_k * log(1 + tau_k)
        w_k   = s_k / sum_j s_j,    u_k = sum_{j < k} w_j

    Also collects:
      - Pairwise cosine similarity of unit stage vectors v_hat_k across expert_clean
      - Per-task_id reference displacement vectors (preferring expert_clean, then expert_var_speed)
    """
    z_all = train_data["z_seq"]
    st_all = train_data["stages"]
    ep_types = train_data["ep_types"]
    task_ids = train_data["task_ids"]

    stats = {k: {"D": [], "L": [], "tau": [], "s": [], "disp": [], "steps": []} for k in range(num_active)}
    task_disp_clean = {k: {} for k in range(num_active)}
    task_disp_var = {k: {} for k in range(num_active)}
    n_clean_valid = 0

    for z, st, et, tid in zip(z_all, st_all, ep_types, task_ids):
        et_str = str(et)
        if not et_str.startswith("expert"):
            continue
        b = stage_boundaries(st, num_active)
        if np.any(b < 0):
            continue
        boundaries = [0] + b.tolist()
        n_clean_valid += int(et_str == "expert_clean")

        for k in range(num_active):
            a, e = boundaries[k], boundaries[k + 1]
            if e <= a:
                continue
            seg = z[a : e + 1]
            disp = seg[-1] - seg[0]
            if et_str == "expert_clean":
                L = float(np.linalg.norm(seg[1:] - seg[:-1], axis=-1).sum())
                D = float(np.linalg.norm(disp))
                tau = L / max(D, 1e-6)
                s = D * math.log(1.0 + tau)
                stats[k]["D"].append(D)
                stats[k]["L"].append(L)
                stats[k]["tau"].append(tau)
                stats[k]["s"].append(s)
                stats[k]["disp"].append(disp)
                stats[k]["steps"].append(e - a)
                task_disp_clean[k].setdefault(int(tid), []).append(disp)
            else:
                task_disp_var[k].setdefault(int(tid), []).append(disp)

    s_mean = np.array([np.mean(stats[k]["s"]) for k in range(num_active)], dtype=np.float32)
    w = s_mean / max(float(s_mean.sum()), 1e-8)
    u = np.concatenate([[0.0], np.cumsum(w[:-1])]).astype(np.float32)

    ref_info = {"mean_disp": {}, "task_disp": {}}
    print(
        f"=== Offline Difficulty Weights (p.6: tau_k = L_k / D_k, s_k = D_k * log(1 + tau_k)) | "
        f"valid expert_clean={n_clean_valid} ==="
    )
    for k in range(num_active):
        disps = np.stack(stats[k]["disp"], axis=0)  # (M, 512)
        ref_info["mean_disp"][k] = disps.mean(axis=0).astype(np.float32)

        # Pairwise cosine similarity of unit vectors v_hat_k across expert_clean
        v_hat = disps / (np.linalg.norm(disps, axis=-1, keepdims=True) + 1e-12)
        cos_mat = v_hat @ v_hat.T
        triu = cos_mat[np.triu_indices(len(v_hat), k=1)]
        cos_mean, cos_std, cos_min, cos_p10 = (
            float(triu.mean()),
            float(triu.std()),
            float(triu.min()),
            float(np.percentile(triu, 10)),
        )

        # Build per-task_id lookup (prefer expert_clean, fallback to expert_var_speed of same task_id)
        per_task = {}
        all_tids = set(task_disp_clean[k].keys()) | set(task_disp_var[k].keys())
        for tid in all_tids:
            src = task_disp_clean[k][tid] if tid in task_disp_clean[k] else task_disp_var[k][tid]
            per_task[tid] = np.mean(src, axis=0).astype(np.float32)
        ref_info["task_disp"][k] = per_task

        print(
            f"  Stage {k} | steps={np.mean(stats[k]['steps']):4.1f} | D_{k}={np.mean(stats[k]['D']):.4f} | "
            f"L_{k}={np.mean(stats[k]['L']):.4f} | tau_{k}={np.mean(stats[k]['tau']):.3f} | s_{k}={s_mean[k]:.4f} | "
            f"w_{k}={w[k]:.4f} | u_{k}={u[k]:.4f}"
        )
        print(
            f"          | expert_clean v_hat_{k} pairwise cos: "
            f"mean={cos_mean:.3f} +/- {cos_std:.3f} (p10={cos_p10:.3f}, min={cos_min:.3f}) | "
            f"same-task lookup={len(per_task)} task_ids"
        )
    print(f"  Done    | u_{num_active}=1.0000 | asymmetry max(w)/min(w)={w.max()/max(w.min(), 1e-8):.2f}x\n")

    return {"s": s_mean, "w": w, "u": u}, ref_info


def project_onto_vec(delta_pts: np.ndarray, disp_vec: np.ndarray) -> np.ndarray:
    """
    p.10 Linear projection onto stage displacement vector disp_vec = z_{T_{k+1}} - z_{T_k}:
        p_t*(k) = clip( (z_t - z_{T_k}) . disp_vec / ||disp_vec||^2, 0, 1 )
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
    """
    Build p.10 start-to-end vector projection targets p_t*(k) in [0, 1] for every active stage k < num_active.
    For incomplete segments without T_{k+1}:
      - neg_ref_mode='same_task': use same-task_id expert displacement vector (fallback to mean_disp)
      - neg_ref_mode='mean':      use global mean displacement vector across expert_clean
    """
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
            start = 0 if k == 0 else int(b[k - 1])     # T_k
            if start < 0:
                continue                                # stage k never entered
            end = int(b[k])                             # T_{k+1} (or -1)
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
    """Detailed p.10 label sanity check: start->peak->end, TV, std(dp), neg_dp%, and same_task vs mean."""
    ep_types = data["ep_types"]
    stages = data["stages"]
    all_types = ordered_ep_types(ep_types)

    for mode in ("same_task", "mean"):
        tgt = build_p10_targets(data, ref_info, include_neg_proj=True, neg_ref_mode=mode, num_active=num_active)
        p = tgt["p_target"].numpy()
        title = (
            "p.10 Label Diagnostics (Incomplete negs use SAME-TASK expert v_k)"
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
    """
    Anchor z_{T_k} for every frame of stage k (k >= 1, incl. Done = num_active).
    With jitter, intermediate boundaries k = 1..K-2 get eps in {-1, 0, +1, +2}, clipped below T_{k+1};
    the Done boundary T_{K-1} is never jittered.
    """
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
                eps = int(torch.randint(-1, 3, (1,)).item())  # {-1, 0, +1, +2}
                t_next = int(tb[b, k])
                hi = (t_next - 1) if t_next > 1 else (T - 1)
                t_eff = max(0, min(t_k + eps, hi))
            else:
                t_eff = t_k
            m = stages[b] == k
            if m.any():
                anc_idx[b, m] = torch.minimum(t_idx[b, m], torch.full_like(t_idx[b, m], t_eff))

    return z_seq[torch.arange(B, device=device).unsqueeze(1), anc_idx]


def compute_rank_loss(
    pred_p: torch.Tensor,
    p_target: torch.Tensor,
    stages: torch.Tensor,
    prog_mask: torch.Tensor,
    num_active: int = 2,
    min_gap: float = 0.05,
    margin: float = 0.02,
) -> torch.Tensor:
    """Signed pairwise ranking loss ordered by true progress p* (preserves non-monotonic regression)."""
    losses = []
    for b in range(pred_p.shape[0]):
        for k in range(num_active):
            m = prog_mask[b] & (stages[b] == k)
            if m.sum() < 2:
                continue
            p_hat_k = pred_p[b, m]
            p_gt_k = p_target[b, m]
            valid_pairs = (p_gt_k.unsqueeze(1) - p_gt_k.unsqueeze(0)) > min_gap
            if valid_pairs.any():
                pred_diff = p_hat_k.unsqueeze(1) - p_hat_k.unsqueeze(0)  # signed difference
                losses.append(F.relu(margin - pred_diff[valid_pairs]).mean())
    if not losses:
        return torch.tensor(0.0, device=pred_p.device)
    return torch.stack(losses).mean()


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
) -> dict:
    f_theta.eval()
    num_active = len(w_weights)
    z_seq = torch.from_numpy(val_data["z_seq"]).to(device)
    stages = torch.from_numpy(val_data["stages"]).to(device)
    text_embs = torch.from_numpy(val_data["text_embs"]).to(device)

    anc_seq = build_anchors_batch(z_seq, stages, val_tgt["t_bounds"], jitter=False)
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

                pbrs_hat = gamma * P_hat[i, 1 : end_t + 1] - P_hat[i, :end_t]
                pbrs_star = gamma * P_star[i, 1 : end_t + 1] - P_star[i, :end_t]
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
    w_weights: np.ndarray,
    device: torch.device,
    ema_alpha: float,
    fwd_frames: int,
    bwd_frames: int,
    fwd_done_frames: int | None = None,
    diff_stride: int = 1,
    gamma: float = 0.9,
):
    g_phi.eval()
    f_theta.eval()

    z_all = torch.from_numpy(val_data["z_seq"]).to(device)
    gt_stages = val_data["stages"]
    text_embs = torch.from_numpy(val_data["text_embs"]).to(device)
    ep_types = val_data["ep_types"]
    ep_subtypes = val_data["ep_subtypes"]
    N = z_all.shape[0]
    K = text_embs.shape[0]

    _, raw_probs_all, _ = g_phi(z_all, text_embs)
    sm = StageStateMachine(
        num_stages=K,
        ema_alpha=ema_alpha,
        fwd_frames=fwd_frames,
        bwd_frames=bwd_frames,
        allow_done_regression=False,
        fwd_done_frames=fwd_done_frames,
    )

    pred_stages_list, pred_P_list, pbrs_sum_list = [], [], []
    for i in range(N):
        st_i, _, anc_i = sm.run_sequence(raw_probs_all[i], z_all[i])
        stage_text_i = text_embs[st_i]
        dz_i = compute_delta_z_stride(z_all[i].unsqueeze(0), stride=diff_stride)
        _, _, p_i = f_theta(
            z_all[i].unsqueeze(0), anc_i.unsqueeze(0), stage_text_i.unsqueeze(0), delta_z_seq=dz_i
        )
        P_i = assemble_global_progress(p_i.squeeze(0), st_i, w_weights)
        pbrs_i = gamma * P_i[1:] - P_i[:-1]

        pred_stages_list.append(st_i.cpu().numpy())
        pred_P_list.append(P_i.cpu().numpy())
        pbrs_sum_list.append(float(pbrs_i.sum().item()))

    pred_stages = np.stack(pred_stages_list, axis=0)
    pred_P = np.stack(pred_P_list, axis=0)
    pbrs_sum = np.asarray(pbrs_sum_list)
    net_dp = pred_P[:, -1] - pred_P[:, 0]

    fd = fwd_frames if fwd_done_frames is None else fwd_done_frames
    w_str = ", ".join(f"{w:.3f}" for w in w_weights)
    print(
        f"\n=== END-TO-END (g_phi -> StateMachine(ema={ema_alpha}, fwd={fwd_frames}, fwd_done={fd}, "
        f"bwd={bwd_frames}) -> f_theta) ==="
    )
    print(f"Stage Acc: {(pred_stages == gt_stages).mean()*100:.2f}% | Weights w=[{w_str}]")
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

    for et in ordered_ep_types(ep_types):
        m = ep_types == et
        row(et, m)
        subs = list(dict.fromkeys(ep_subtypes[m].tolist()))
        if len(subs) > 1:
            for sub in subs:
                row(f"  - {sub}", m & (ep_subtypes == sub))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task_name", type=str, default="plate-slide-v2")
    p.add_argument("--include_neg_proj", action="store_true", help="Include p.10 projection labels of incomplete negatives in L_prog")
    p.add_argument("--diff_stride", type=int, default=1, help="Frame stride for delta_z_t (0=zero ablation, 1=single-step, 4=4-frame)")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--lam_diff", type=float, default=2.0)
    p.add_argument("--lam_stall", type=float, default=1.0)
    p.add_argument("--lam_rank", type=float, default=0.2)
    p.add_argument("--inspect_only", action="store_true", help="Only inspect p.6 weights, v_hat cosine sim, and p.10 TV/jitter diagnostics")
    p.add_argument("--eval_only", action="store_true", help="Skip training; evaluate the checkpoint at --ckpt_path")
    p.add_argument("--ckpt_path", type=str, default=None, help="Output path (default: prm_ckpt/<task_name>_ftheta_best.pt)")
    p.add_argument("--gphi_ckpt", type=str, default=None, help="g_phi for end-to-end eval (default: prm_ckpt/<task_name>_gphi_best.pt)")
    p.add_argument("--sm_ema", type=float, default=0.7)
    p.add_argument("--sm_fwd", type=int, default=1)
    p.add_argument("--sm_fwd_done", type=int, default=3)
    p.add_argument("--sm_bwd", type=int, default=2)
    return p.parse_args()


def main():
    args = parse_args()
    task_name = args.task_name
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT_DIR / "prm_data"
    ckpt_dir = ROOT_DIR / "prm_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_npz_split(data_dir / f"{task_name}_train.npz")
    val_data = load_npz_split(data_dir / f"{task_name}_val.npz")
    K = train_data["text_embs"].shape[0]
    num_active = K - 1
    print(f"Task: {task_name} | K={K} | num_active={num_active} | instructions={train_data['instructions']}\n")

    # 1. Offline p.6 difficulty weights + pairwise v_hat cosine diagnostics
    diff_stats, ref_info = compute_difficulty_weights_p6(train_data, num_active=num_active)
    w_weights = diff_stats["w"]

    if args.inspect_only:
        inspect_p10_profiles(train_data, ref_info, num_active=num_active)
        return

    # 2. p.10 start-to-end vector projection targets
    train_tgt = build_p10_targets(
        train_data, ref_info, include_neg_proj=args.include_neg_proj, neg_ref_mode="same_task", num_active=num_active
    )
    val_tgt = build_p10_targets(
        val_data, ref_info, include_neg_proj=False, neg_ref_mode="mean", num_active=num_active
    )
    print(
        f"Training config: p.6 weights + p.10 proj_vec | include_neg_proj={args.include_neg_proj} | "
        f"diff_stride={args.diff_stride} | lam=(diff:{args.lam_diff}, stall:{args.lam_stall}, rank:{args.lam_rank})"
    )
    print(
        f"Train frames: prog_mask={int(train_tgt['prog_mask'].sum())} | "
        f"active_mask(for counterfactual L_stall)={int(train_tgt['active_mask'].sum())}\n"
    )

    embed_dim = train_data["z_seq"].shape[-1]
    f_theta = ProgressEstimatorFTheta(
        embed_dim=embed_dim,
        hidden_dim=256,
        num_blocks=3,
        num_bins=51,
        dropout=0.15,
    ).to(device)

    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else ckpt_dir / f"{task_name}_ftheta_best.pt"

    if not args.eval_only:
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
                active_m_b = train_tgt["active_mask"][idx].to(device)
                tb_b = train_tgt["t_bounds"][idx]

                if feature_noise_std > 0:
                    z_b = F.normalize(z_b + torch.randn_like(z_b) * feature_noise_std, dim=-1, eps=1e-6)

                anc_b = build_anchors_batch(z_b, st_b, tb_b, jitter=True)
                stage_text_b = text_embs_dev[st_b]
                dz_b = compute_delta_z_stride(z_b, stride=args.diff_stride)

                bin_logits, _, pred_p = f_theta(z_b, anc_b, stage_text_b, delta_z_seq=dz_b)

                # 1) HL-Gauss Cross-Entropy
                if prog_m_b.any():
                    log_probs = F.log_softmax(bin_logits[prog_m_b], dim=-1)
                    hl_tgt = compute_hl_gauss_target(p_tgt_b[prog_m_b], num_bins=51, sigma=0.04)
                    loss_prog = -(hl_tgt * log_probs).sum(dim=-1).mean()
                else:
                    loss_prog = torch.tensor(0.0, device=device)

                # 2) L_diff (p.14): |(P_hat_{t+1} - P_hat_t) - (P*_{t+1} - P*_t)|
                P_hat = assemble_global_progress(pred_p, st_b, w_weights)
                P_star = assemble_global_progress(p_tgt_b, st_b, w_weights)
                diff_m = prog_m_b[:, :-1] & (prog_m_b[:, 1:] | (st_b[:, 1:] == num_active))
                if diff_m.any():
                    dP_hat = P_hat[:, 1:] - P_hat[:, :-1]
                    dP_star = P_star[:, 1:] - P_star[:, :-1]
                    loss_diff = torch.abs(dP_hat[diff_m] - dP_star[diff_m]).mean()
                else:
                    loss_diff = torch.tensor(0.0, device=device)

                # 3) Counterfactual L_stall (p.14): detach normal branch so only dz=0 branch updates
                if active_m_b.any() and args.diff_stride > 0:
                    _, _, pred_p_zero = f_theta(
                        z_b, anc_b, stage_text_b, delta_z_seq=torch.zeros_like(z_b)
                    )
                    loss_stall = torch.abs(pred_p_zero[active_m_b] - pred_p[active_m_b].detach()).mean()
                else:
                    loss_stall = torch.tensor(0.0, device=device)

                # 4) Signed L_rank ordered by true progress p*
                loss_rank = compute_rank_loss(pred_p, p_tgt_b, st_b, prog_m_b, num_active=num_active)

                loss = (
                    loss_prog
                    + args.lam_diff * loss_diff
                    + args.lam_stall * loss_stall
                    + args.lam_rank * loss_rank
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(f_theta.parameters(), max_norm=1.0)
                optimizer.step()

                tot_loss += loss.item()
                tot_prog += loss_prog.item()
                tot_diff += loss_diff.item()
                tot_stall += loss_stall.item()
                tot_rank += loss_rank.item()
                n_b += 1

            scheduler.step()

            if ep == 1 or ep % 15 == 0 or ep == args.epochs or ep >= 30:
                val_m = eval_oracle_ftheta(
                    f_theta, val_data, val_tgt, w_weights, device, diff_stride=args.diff_stride
                )
                r_pbrs = val_m["step_pbrs_pearson"] if not math.isnan(val_m["step_pbrs_pearson"]) else 0.0
                sel = r_pbrs - 2.0 * val_m["local_mae"] - 1.0 * val_m["cf_stall_gap"]
                saved = ""
                if sel > best_score:
                    best_score = sel
                    best_epoch = ep
                    torch.save(
                        {
                            "model_state_dict": f_theta.state_dict(),
                            "config": {
                                "embed_dim": embed_dim,
                                "hidden_dim": 256,
                                "num_blocks": 3,
                                "num_bins": 51,
                                "dropout": 0.15,
                            },
                            "task_name": task_name,
                            "num_stages": K,
                            "instructions": train_data["instructions"],
                            "label_mode": "p10_proj_vec",
                            "weight_mode": "p6_D_log_1_plus_L_over_D",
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
                        f"dP_r={val_m['step_dp_pearson']:.3f} | cf_stall={val_m['cf_stall_gap']:.4f}{saved}",
                        flush=True,
                    )

        elapsed = time.perf_counter() - t0
        print(f"\nTraining finished in {elapsed:.1f}s. Best checkpoint @ epoch {best_epoch} -> {ckpt_path}")

    f_ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    f_theta.load_state_dict(f_ckpt["model_state_dict"])
    best_val = eval_oracle_ftheta(
        f_theta, val_data, val_tgt, w_weights, device, diff_stride=args.diff_stride
    )
    mae_str = ", ".join(f"S{k}={best_val[f's{k}_mae']:.4f}" for k in range(num_active))
    rho_str = ", ".join(f"S{k}:{best_val[f'rho_s{k}']:.3f}" for k in range(num_active))
    print(
        f"\n=== BEST f_theta — ORACLE STAGE (Val: unseen task_ids) | ckpt={ckpt_path.name} ===\n"
        f"Local MAE={best_val['local_mae']:.4f} ({mae_str}) | Global P MAE={best_val['global_mae']:.4f}\n"
        f"Spearman rho=({rho_str}) | "
        f"Step dP Pearson r={best_val['step_dp_pearson']:.3f} | "
        f"Step PBRS Pearson r={best_val['step_pbrs_pearson']:.3f} | "
        f"CF Stall Gap={best_val['cf_stall_gap']:.4f}"
    )

    gphi_path = Path(args.gphi_ckpt) if args.gphi_ckpt else ckpt_dir / f"{task_name}_gphi_best.pt"
    if gphi_path.exists():
        g_ckpt = torch.load(gphi_path, map_location=device, weights_only=False)
        g_phi = StageDetectorGPhi(**g_ckpt["config"]).to(device)
        g_phi.load_state_dict(g_ckpt["model_state_dict"])
        print(f"\n[end-to-end] g_phi = {gphi_path.name}")

        sm_configs = [(args.sm_ema, args.sm_fwd, args.sm_bwd, args.sm_fwd_done)]
        if task_name == "plate-slide-v2":
            sm_configs = [(0.5, 2, 3, None), (0.7, 1, 2, None)] + sm_configs  # legacy reports kept
        for ema, fwd, bwd, fwd_done in sm_configs:
            eval_end_to_end(
                g_phi, f_theta, val_data, w_weights, device,
                ema_alpha=ema, fwd_frames=fwd, bwd_frames=bwd, fwd_done_frames=fwd_done,
                diff_stride=args.diff_stride,
            )
    else:
        print(f"\n[end-to-end] skipped: {gphi_path} not found")


if __name__ == "__main__":
    main()
