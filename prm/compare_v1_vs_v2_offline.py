"""
Same-data, same-state-machine offline comparison of v1 vs v2 Difficulty-Aware PRM.

Both versions run through their real RL inference wrappers:
    v1 -> prm.rl_rewarder.DifficultyPRMRewarder
    v2 -> prm.rl_rewarder_v2.DifficultyPRMRewarder
Pre-encoded CLIP z_seq from the val .npz is fed in place of the CLIP image encoder, so
compute_episode_rewards() runs unchanged from g_phi onward (no rendering / CLIP noise).

v1 checkpoints are only read (torch.load) from --v1_root; nothing there is written.

Usage (repo root):
    python prm/compare_v1_vs_v2_offline.py                       # all three tasks
    python prm/compare_v1_vs_v2_offline.py --tasks door-open-v2
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch

from prm.progress_estimator import assemble_global_progress
from prm.rl_rewarder import DifficultyPRMRewarder as RewarderV1
from prm.rl_rewarder_v2 import DifficultyPRMRewarder as RewarderV2
from prm.rl_rewarder_v2 import _compute_delta_z_stride
from prm.train_ftheta_v2 import (
    build_p10_targets,
    compute_difficulty_weights_p6,
    load_npz_split,
    pearson_corr,
    stage_boundaries,
)

# Strict state machine (EMA 0.5, 2 forward / 2 backward / 3 done frames, no done regression).
PRM_STRICT_SM = dict(ema_alpha=0.5, fwd_frames=2, bwd_frames=2, fwd_done_frames=3, allow_done_regression=False)

TASKS = {
    "plate-slide-v2": dict(
        v1_gphi="plate-slide-v2_gphi_best.pt",
        v1_ftheta="plate-slide-v2_ftheta_with_negproj.pt",
        v2_gphi="plate-slide-v2_gphi_ztk.pt",
        v2_ftheta="plate-slide-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt",
        train="plate-slide-v2_v2_train.npz",
        val="plate-slide-v2_v2_val.npz",
        aug_val=None,
    ),
    "door-open-v2": dict(
        v1_gphi="door-open-v2_gphi_aug.pt",
        v1_ftheta="door-open-v2_ftheta_with_negproj.pt",
        v2_gphi="door-open-v2_gphi_aug_ztk.pt",
        v2_ftheta="door-open-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt",
        train="door-open-v2_train.npz",
        val="door-open-v2_val.npz",
        aug_val=None,
    ),
    "stick-push-v2": dict(
        v1_gphi="stick-push-v2_gphi_sub0_20.pt",
        v1_ftheta="stick-push-v2_ftheta_with_negproj.pt",
        v2_gphi="stick-push-v2_gphi_sub0_20_ztk.pt",
        v2_ftheta="stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt",
        train="stick-push-v2_train.npz",
        val="stick-push-v2_val.npz",
        aug_val="stick-push-v2_offline_aug.npz",  # z_va / s_va / et_va: expert_jitter + neg_table_drag
    ),
}


# ----------------------------------------------------------------------------- inference
class ZFeeder:
    """Stands in for CLIPViTB16Encoder.encode_images: returns the pre-encoded z of the current episode."""

    def __init__(self, device):
        self.device = device
        self.z = None

    def set(self, z_np: np.ndarray):
        self.z = torch.from_numpy(np.ascontiguousarray(z_np, dtype=np.float32)).to(self.device)
        return self

    def __call__(self, frames, batch_size: int = 64):
        assert frames.shape[0] == self.z.shape[0], (frames.shape, self.z.shape)
        return self.z


def build_rewarder(cls, gphi: Path, ftheta: Path, device: str, sm: dict):
    rw = cls(
        gphi_ckpt=gphi,
        ftheta_ckpt=ftheta,
        device=device,
        gamma_pbrs=1.0,
        reward_scale=1.0,
        uniform_weights=False,
        p_ema_alpha=1.0,
        **sm,
    )
    feeder = ZFeeder(rw.device)
    rw.clip_enc.encode_images = feeder  # skip rendering + CLIP; everything after z is the real RL path
    return rw, feeder


@torch.no_grad()
def run_episode(rw, feeder: ZFeeder, z_np: np.ndarray) -> dict:
    """One episode through compute_episode_rewards(); z_np is (T, D) = [z_0 .. z_{T-1}]."""
    feeder.set(z_np)
    n_steps = z_np.shape[0] - 1
    pixels = np.zeros((n_steps, 9, 1, 1), dtype=np.uint8)  # only the shape is used once z is fed in
    rw.compute_episode_rewards(pixels, np.zeros(n_steps, np.float32), suc_signal=False, update_calib=False)
    d = rw.last_diag
    return {
        "stages": np.asarray(d["stages"], dtype=np.int64),
        "raw_stage": np.asarray(d["raw_probs"]).argmax(-1).astype(np.int64),
        "local_p": np.asarray(d["local_p"], dtype=np.float32),
        "P": np.asarray(d["global_P"], dtype=np.float32),
        "r": np.asarray(d["raw_reward"], dtype=np.float32),
    }


@torch.no_grad()
def counterfactual_local_p(rw, z_np: np.ndarray, out: dict) -> tuple[np.ndarray, float]:
    """Re-run f_theta with the same stages/anchors and delta_z = 0 (counterfactual stall).
    Also returns max |p_real - diag local_p| as a check that the replication matches the wrapper."""
    z = torch.from_numpy(z_np).float().to(rw.device)
    st = torch.from_numpy(out["stages"]).to(rw.device)
    if getattr(rw, "use_pointer_anchors", False):
        _, _, _, ptr = rw.g_phi(z.unsqueeze(0), rw.text_embs, return_pointer=True)
        anchors = ptr["z_hat_tk_all"][0, st, torch.arange(z.shape[0], device=rw.device)]
    else:
        _, raw_probs, _ = rw.g_phi(z.unsqueeze(0), rw.text_embs)
        _, _, anchors = rw.sm.run_sequence(raw_probs[0], z)
    txt = rw.text_embs[st].unsqueeze(0)
    dz = _compute_delta_z_stride(z.unsqueeze(0), stride=rw.diff_stride)
    _, _, p_real = rw.f_theta(z.unsqueeze(0), anchors.unsqueeze(0), txt, delta_z_seq=dz)
    _, _, p_zero = rw.f_theta(z.unsqueeze(0), anchors.unsqueeze(0), txt, delta_z_seq=torch.zeros_like(dz))
    err = float(np.abs(p_real[0].cpu().numpy() - out["local_p"]).max())
    return p_zero[0].cpu().numpy(), err


# ----------------------------------------------------------------------------- metrics
def macro_f1(pred: np.ndarray, gt: np.ndarray, K: int) -> float:
    f1s = []
    for k in range(K):
        tp = int(((pred == k) & (gt == k)).sum())
        fp = int(((pred == k) & (gt != k)).sum())
        fn = int(((pred != k) & (gt == k)).sum())
        f1s.append((2 * tp) / max(2 * tp + fp + fn, 1))
    return float(np.mean(f1s))


def nanmean(xs) -> float:
    xs = [x for x in xs if x is not None and not math.isnan(x)]
    return float(np.mean(xs)) if xs else float("nan")


def stage_metrics(pred: np.ndarray, gt: np.ndarray, ep_types: np.ndarray, K: int) -> dict:
    """pred/gt: (N, T). Done = K-1."""
    done = K - 1
    is_neg = np.array([not e.startswith("expert") for e in ep_types])
    out = {"acc": float((pred == gt).mean()), "macro_f1": macro_f1(pred, gt, K)}
    m_empty = np.array([e.startswith("neg_empty") for e in ep_types])
    if m_empty.any():
        out["empty_FP"] = float((pred[m_empty] > 0).mean())  # frames leaving S0 on an empty-handed episode
    m_miss = ep_types == "neg_miss_gate"
    if m_miss.any():
        out["miss_gate_Done_FP_frame"] = float((pred[m_miss] == done).mean())
        out["miss_gate_Done_FP_ep"] = float((pred[m_miss] == done).any(1).mean())
    if is_neg.any():
        out["neg_stage_leak"] = float((pred[is_neg] > gt[is_neg]).mean())  # frames predicted ahead of GT
        never_done = is_neg & ~(gt == done).any(1)
        if never_done.any():
            out["neg_false_Done_ep"] = float((pred[never_done] == done).any(1).mean())
    for et in dict.fromkeys(ep_types.tolist()):
        m = ep_types == et
        out[f"leak[{et}]"] = float((pred[m] > gt[m]).mean())
    return out


def rewind_sequence(z: np.ndarray, gt: np.ndarray, num_active: int, mode: str):
    """Forward to frame e, then replay frames e-1 .. mid backwards.
    mode='active': e = last frame before GT Done (rewind stays in active stages).
    mode='full'  : e = last frame of the episode (rewind may start from Done)."""
    T = len(z)
    if mode == "active":
        d = np.where(gt >= num_active)[0]
        e = (int(d[0]) - 1) if len(d) else T - 1
    else:
        e = T - 1
    mid = e // 2
    if e - mid < 3:
        return None
    idx = np.concatenate([np.arange(0, e + 1), np.arange(e - 1, mid - 1, -1)])
    return z[idx], e  # rewind steps are transitions e -> len(idx)-1


def difficulty_weights_variants(train: dict, num_active: int) -> dict:
    """Recompute w_k on one training split with three L reference choices.
    s_k = mean_clean(D_k * log(1 + L_k / ref_k)); v1 used ref = D_k itself (tau = L/D)."""
    succ_L = {k: [] for k in range(num_active)}
    clean = {k: [] for k in range(num_active)}
    for z, st, et in zip(train["z_seq"], train["stages"], train["ep_types"]):
        if not str(et).startswith("expert"):
            continue
        b = stage_boundaries(st, num_active)
        if np.any(b < 0):
            continue
        bounds = [0] + b.tolist()
        for k in range(num_active):
            a, e = bounds[k], bounds[k + 1]
            if e <= a:
                continue
            seg = z[a : e + 1]
            L = float(np.linalg.norm(seg[1:] - seg[:-1], axis=-1).sum())
            succ_L[k].append(L)
            if str(et) == "expert_clean":
                clean[k].append((float(np.linalg.norm(seg[-1] - seg[0])), L))

    def weights(ref_fn):
        s = np.array([np.mean([D * math.log(1 + L / max(ref_fn(k, D), 1e-8)) for D, L in clean[k]])
                      for k in range(num_active)])
        return (s / s.sum()).tolist()

    Lmin = [float(np.min(succ_L[k])) for k in range(num_active)]
    Lp10 = [float(np.percentile(succ_L[k], 10)) for k in range(num_active)]
    return {
        "L_star_min": Lmin,
        "L_star_p10": Lp10,
        "w_v1_formula_tau_L_over_D": weights(lambda k, D: D),
        "w_tau_L_over_Lstar_min": weights(lambda k, D: Lmin[k]),
        "w_tau_L_over_Lstar_p10": weights(lambda k, D: Lp10[k]),
    }


# ----------------------------------------------------------------------------- evaluation
def evaluate_version(tag, rw, feeder, val, val_tgt, aug_val, num_active, latency_cfg) -> dict:
    K = num_active + 1
    w = np.asarray(rw.stage_weights, dtype=np.float32)
    N, T, _ = val["z_seq"].shape
    ep_types = val["ep_types"]
    res: dict = {"stage_weights_w": w.tolist()}

    outs = [run_episode(rw, feeder, val["z_seq"][i]) for i in range(N)]
    sm_pred = np.stack([o["stages"] for o in outs])
    raw_pred = np.stack([o["raw_stage"] for o in outs])
    P = np.stack([o["P"] for o in outs])
    p_loc = np.stack([o["local_p"] for o in outs])
    gt = val["stages"]

    # 1. stage detection
    res["stage_raw"] = stage_metrics(raw_pred, gt, ep_types, K)
    res["stage_sm"] = stage_metrics(sm_pred, gt, ep_types, K)
    if aug_val is not None:
        a_outs = [run_episode(rw, feeder, z) for z in aug_val["z_seq"]]
        res["aug_stage_raw"] = stage_metrics(np.stack([o["raw_stage"] for o in a_outs]), aug_val["stages"], aug_val["ep_types"], K)
        res["aug_stage_sm"] = stage_metrics(np.stack([o["stages"] for o in a_outs]), aug_val["stages"], aug_val["ep_types"], K)

    # 2. end-to-end progress on expert_clean (P* uses this model's own w; p* is weight-free)
    clean = ep_types == "expert_clean"
    prog = val_tgt["prog_mask"].numpy() & clean[:, None]
    p_star = val_tgt["p_target"].numpy()
    P_star = assemble_global_progress(torch.from_numpy(p_star), torch.from_numpy(gt), w).numpy()
    res["global_P_mae"] = float(np.abs(P[prog] - P_star[prog]).mean())
    same_stage = prog & (sm_pred == gt)
    res["local_p_mae_stage_matched"] = float(np.abs(p_loc[same_stage] - p_star[same_stage]).mean())
    r_g1, r_g09 = [], []
    cf_gaps, rep_err = [], 0.0
    for i in np.where(clean)[0]:
        d = np.where(gt[i] >= num_active)[0]
        end_t = int(d[0]) if len(d) else T - 1
        if end_t >= 4:
            r_g1.append(pearson_corr(np.diff(P[i, : end_t + 1]), np.diff(P_star[i, : end_t + 1])))
            r_g09.append(pearson_corr(0.9 * P[i, 1 : end_t + 1] - P[i, :end_t],
                                      0.9 * P_star[i, 1 : end_t + 1] - P_star[i, :end_t]))
        p_zero, err = counterfactual_local_p(rw, val["z_seq"][i], outs[i])
        rep_err = max(rep_err, err)
        act = outs[i]["stages"] < num_active
        if act.any():
            cf_gaps.append(np.abs(p_zero[act] - outs[i]["local_p"][act]))
    res["step_pbrs_pearson_g1"] = nanmean(r_g1)
    res["step_pbrs_pearson_g0.9"] = nanmean(r_g09)
    res["cf_stall_gap"] = float(np.concatenate(cf_gaps).mean()) if cf_gaps else float("nan")
    res["_cf_replication_max_err"] = rep_err

    # 3. terminal progress P_T by ep_type
    pt = {}
    for et in dict.fromkeys(ep_types.tolist()):
        m = ep_types == et
        pt[et] = {"P_T": float(P[m, -1].mean()), "P_max": float(P[m].max(1).mean()), "n": int(m.sum())}
    if aug_val is not None:
        aP = np.stack([o["P"] for o in a_outs])
        for et in dict.fromkeys(aug_val["ep_types"].tolist()):
            m = aug_val["ep_types"] == et
            pt[f"aug:{et}"] = {"P_T": float(aP[m, -1].mean()), "P_max": float(aP[m].max(1).mean()), "n": int(m.sum())}
    res["P_T_by_type"] = pt
    pos = [v["P_T"] for k, v in pt.items() if k.split(":")[-1].startswith("expert")]
    neg = [v["P_T"] for k, v in pt.items() if not k.split(":")[-1].startswith("expert")]
    res["P_T_gap_min_pos_minus_max_neg"] = float(min(pos) - max(neg)) if pos and neg else float("nan")
    is_pos_ep = np.array([e.startswith("expert") for e in ep_types])
    res["P_T_gap_mean_pos_minus_mean_neg"] = float(P[is_pos_ep, -1].mean() - P[~is_pos_ep, -1].mean())

    # 4. rewind monotonicity on expert_clean
    for mode in ("active", "full"):
        dps, frac_neg, net = [], [], []
        fwd_dps = []
        for i in np.where(clean)[0]:
            rs = rewind_sequence(val["z_seq"][i], gt[i], num_active, mode)
            if rs is None:
                continue
            z_rw, e = rs
            o = run_episode(rw, feeder, z_rw)
            dP = np.diff(o["P"])
            rw_dp = dP[e:]
            dps.append(rw_dp.mean())
            frac_neg.append(float((rw_dp < 0).mean()))
            net.append(float(o["P"][-1] - o["P"][e]))
            fwd_dps.append(dP[e // 2 : e].mean())  # same frames played forwards
        res[f"rewind_{mode}"] = {
            "mean_dP_rewind": nanmean(dps),
            "frac_steps_dP_neg": nanmean(frac_neg),
            "net_P_drop": nanmean(net),
            "mean_dP_same_frames_forward": nanmean(fwd_dps),
            "n_eps": len(dps),
        }

    # 6. latency: one 100-step episode (101 frames) through compute_episode_rewards, CLIP excluded
    if latency_cfg["steps"] > 0:
        steps = latency_cfg["steps"]
        src = val["z_seq"][np.where(clean)[0][0]]
        idx = np.minimum(np.arange(steps + 1), len(src) - 1)
        z_lat = src[idx]
        for _ in range(latency_cfg["warmup"]):
            run_episode(rw, feeder, z_lat)
        times = []
        for _ in range(latency_cfg["reps"]):
            feeder.set(z_lat)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            rw.compute_episode_rewards(np.zeros((steps, 9, 1, 1), np.uint8), np.zeros(steps, np.float32),
                                       suc_signal=False, update_calib=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
        times = np.asarray(times) * 1000.0
        res["latency_ms_per_step"] = float(np.median(times) / steps)
        res["latency_ms_per_episode_median"] = float(np.median(times))
        res["latency_ms_per_episode_p90"] = float(np.percentile(times, 90))
    return res


# ----------------------------------------------------------------------------- report
# (key path, label, better): better = +1 higher is better, -1 lower is better, 0 informational
def metric_rows(task: str, r1: dict, r2: dict, K: int) -> list[dict]:
    rows = []

    def get(d, path):
        for p in path:
            if isinstance(d, dict) and p in d:
                d = d[p]
            elif isinstance(d, (list, tuple)) and isinstance(p, int) and p < len(d):
                d = d[p]
            else:
                return None
        return d

    def add(section, label, path, better, tol):
        a, b = get(r1, path), get(r2, path)
        if a is None and b is None:
            return
        rows.append(dict(task=task, section=section, metric=label, v1=a, v2=b, better=better, tol=tol))

    for lvl, key in (("Raw", "stage_raw"), ("SM", "stage_sm")):
        add("1 stage", f"{lvl} Stage Acc", (key, "acc"), +1, 0.005)
        add("1 stage", f"{lvl} Macro-F1", (key, "macro_f1"), +1, 0.005)
        for m in ("empty_FP", "miss_gate_Done_FP_frame", "miss_gate_Done_FP_ep", "neg_stage_leak", "neg_false_Done_ep"):
            add("1 stage", f"{lvl} {m}", (key, m), -1, 0.005)
    for lvl, key in (("Raw", "aug_stage_raw"), ("SM", "aug_stage_sm")):
        add("1 stage", f"{lvl} aug-val Acc", (key, "acc"), +1, 0.005)
        add("1 stage", f"{lvl} aug-val neg_stage_leak", (key, "neg_stage_leak"), -1, 0.005)
        add("1 stage", f"{lvl} aug-val leak[neg_table_drag]", (key, "leak[neg_table_drag]"), -1, 0.005)
    add("2 progress", "Global P MAE (own w)", ("global_P_mae",), -1, 0.003)
    add("2 progress", "Local p MAE (stage-matched)", ("local_p_mae_stage_matched",), -1, 0.003)
    add("2 progress", "Step PBRS Pearson r (γ=1, RL)", ("step_pbrs_pearson_g1",), +1, 0.01)
    add("2 progress", "Step PBRS Pearson r (γ=0.9)", ("step_pbrs_pearson_g0.9",), +1, 0.01)
    add("2 progress", "CF Stall Gap", ("cf_stall_gap",), 0, 0.0)
    types = list(dict.fromkeys(list(r1["P_T_by_type"]) + list(r2["P_T_by_type"])))
    for et in types:
        pos = et.split(":")[-1].startswith("expert")
        add("3 P_T", f"P_T [{et}]", ("P_T_by_type", et, "P_T"), +1 if pos else -1, 0.01)
    add("3 P_T", "P_T gap: min(pos) - max(neg)", ("P_T_gap_min_pos_minus_max_neg",), +1, 0.01)
    add("3 P_T", "P_T gap: mean(pos) - mean(neg)", ("P_T_gap_mean_pos_minus_mean_neg",), +1, 0.01)
    for mode in ("active", "full"):
        add("4 rewind", f"rewind[{mode}] mean ΔP/step", (f"rewind_{mode}", "mean_dP_rewind"), -1, 0.001)
        add("4 rewind", f"rewind[{mode}] frac ΔP<0", (f"rewind_{mode}", "frac_steps_dP_neg"), +1, 0.02)
        add("4 rewind", f"rewind[{mode}] net P drop", (f"rewind_{mode}", "net_P_drop"), -1, 0.01)
    for k in range(K - 1):
        add("5 weights", f"ckpt stage_weights_w[{k}]", ("ckpt_meta", "stage_weights_w", k), 0, 0.0)
    add("6 latency", "ms/step (100-step ep, no CLIP)", ("latency_ms_per_step",), -1, None)
    return rows


def verdict(row: dict) -> tuple[float | None, str]:
    a, b = row["v1"], row["v2"]
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or math.isnan(a) or math.isnan(b):
        return None, "n/a"
    d = float(b) - float(a)
    if row["better"] == 0:
        return d, "info"
    tol = row["tol"] if row["tol"] is not None else 0.10 * abs(a)  # latency: ±10% relative
    if abs(d) <= tol:
        return d, "same"
    return d, ("better" if d * row["better"] > 0 else "worse")


def fmt(x) -> str:
    if x is None:
        return "-"
    if isinstance(x, float):
        return "nan" if math.isnan(x) else f"{x:.4f}"
    return str(x)


def print_table(rows: list[dict]):
    cur = None
    hdr = f"  {'metric':40s} {'v1':>9s} {'v2':>9s} {'Δ=v2-v1':>9s}  verdict"
    for r in rows:
        key = (r["task"], r["section"])
        if key != cur:
            if r["task"] != (cur or (None,))[0]:
                print(f"\n{'=' * 80}\n {r['task']}\n{'=' * 80}\n{hdr}")
            print(f" -- {r['section']}")
            cur = key
        print(f"  {r['metric']:40s} {fmt(r['v1']):>9s} {fmt(r['v2']):>9s} {fmt(r['delta']):>9s}  {r['verdict']}")


def ckpt_meta(path: Path) -> dict:
    ck = torch.load(str(path), map_location="cpu", weights_only=False)
    keep = ("weight_mode", "stage_weights_w", "difficulty_s", "difficulty_L_star", "l_star_percentile",
            "anchor_training_mode", "best_epoch", "include_neg_proj")
    return {k: ck[k] for k in keep if k in ck}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    ap.add_argument("--v1_root", type=Path, default=ROOT_DIR, help="repo root whose prm_ckpt/ holds the v1 ckpts (read-only)")
    ap.add_argument("--data_dir", type=Path, default=ROOT_DIR / "prm_data")
    ap.add_argument("--ckpt_dir", type=Path, default=ROOT_DIR / "prm_ckpt")
    ap.add_argument("--out_dir", type=Path, default=ROOT_DIR / "prm_eval_v1_vs_v2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--latency_steps", type=int, default=100)
    ap.add_argument("--latency_warmup", type=int, default=10)
    ap.add_argument("--latency_reps", type=int, default=50)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    lat = dict(steps=args.latency_steps, warmup=args.latency_warmup, reps=args.latency_reps)

    report = {"state_machine": PRM_STRICT_SM, "gamma_pbrs": 1.0, "tasks": {}}
    all_rows = []
    for task in args.tasks:
        cfg = TASKS[task]
        paths = {
            "v1_gphi": args.v1_root / "prm_ckpt" / cfg["v1_gphi"],
            "v1_ftheta": args.v1_root / "prm_ckpt" / cfg["v1_ftheta"],
            "v2_gphi": args.ckpt_dir / cfg["v2_gphi"],
            "v2_ftheta": args.ckpt_dir / cfg["v2_ftheta"],
            "train": args.data_dir / cfg["train"],
            "val": args.data_dir / cfg["val"],
        }
        for p in paths.values():
            if not p.exists():
                raise FileNotFoundError(p)
        print(f"\n##### {task} #####", flush=True)
        for k, p in paths.items():
            print(f"  {k:10s} {p}")
        train = load_npz_split(paths["train"])
        val = load_npz_split(paths["val"])
        K = val["text_embs"].shape[0]
        num_active = K - 1
        _, ref_info = compute_difficulty_weights_p6(train, num_active=num_active)
        val_tgt = build_p10_targets(val, ref_info, include_neg_proj=False, neg_ref_mode="mean", num_active=num_active)
        aug_val = None
        if cfg["aug_val"]:
            a = np.load(args.data_dir / cfg["aug_val"], allow_pickle=True)
            aug_val = {"z_seq": a["z_va"].astype(np.float32), "stages": a["s_va"].astype(np.int64),
                       "ep_types": a["et_va"].astype(str)}

        per = {}
        for tag, cls in (("v1", RewarderV1), ("v2", RewarderV2)):
            rw, feeder = build_rewarder(cls, paths[f"{tag}_gphi"], paths[f"{tag}_ftheta"], args.device, PRM_STRICT_SM)
            if tag == "v2":
                assert rw.use_pointer_anchors, "v2 rewarder did not enable pointer anchors"
            t0 = time.perf_counter()
            per[tag] = evaluate_version(tag, rw, feeder, val, val_tgt, aug_val, num_active, lat)
            per[tag]["ckpt_meta"] = ckpt_meta(paths[f"{tag}_ftheta"])
            per[tag]["rewarder"] = f"{cls.__module__}.{cls.__name__}"
            print(f"  [{tag}] evaluated in {time.perf_counter() - t0:.1f}s "
                  f"(cf replication err={per[tag]['_cf_replication_max_err']:.2e})", flush=True)
            del rw
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        weights = difficulty_weights_variants(train, num_active)
        report["tasks"][task] = {
            "paths": {k: str(v) for k, v in paths.items()},
            "n_val_eps": int(len(val["ep_types"])),
            "n_aug_val_eps": int(len(aug_val["ep_types"])) if aug_val else 0,
            "v1": per["v1"],
            "v2": per["v2"],
            "difficulty_weights_recomputed_on_train": weights,
        }
        rows = metric_rows(task, per["v1"], per["v2"], K)
        for r in rows:
            r["delta"], r["verdict"] = verdict(r)
        all_rows += rows

        print(f"\n  stage_weights_w  v1 ckpt ({per['v1']['ckpt_meta'].get('weight_mode')}): "
              f"{np.round(per['v1']['ckpt_meta']['stage_weights_w'], 4).tolist()}")
        print(f"                   v2 ckpt ({per['v2']['ckpt_meta'].get('weight_mode')}): "
              f"{np.round(per['v2']['ckpt_meta']['stage_weights_w'], 4).tolist()}")
        print(f"  recomputed on {paths['train'].name}: L*min={np.round(weights['L_star_min'], 3).tolist()} "
              f"L*p10={np.round(weights['L_star_p10'], 3).tolist()}")
        for k in ("w_v1_formula_tau_L_over_D", "w_tau_L_over_Lstar_min", "w_tau_L_over_Lstar_p10"):
            print(f"    {k:28s} {np.round(weights[k], 4).tolist()}")

    with open(args.out_dir / "comparison.json", "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    with open(args.out_dir / "comparison.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["task", "section", "metric", "v1", "v2", "delta", "verdict", "better"])
        wr.writeheader()
        for r in all_rows:
            wr.writerow({k: r[k] for k in wr.fieldnames})

    print_table(all_rows)
    print(f"\nState machine (both versions): {PRM_STRICT_SM}, gamma_pbrs=1.0")
    print(f"Saved {args.out_dir / 'comparison.json'} and {args.out_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
