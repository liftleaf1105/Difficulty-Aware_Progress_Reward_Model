"""
Re-evaluate 100-episode isolated & full-episode conditional failure rates for 3-stage door-open-v2
(CPU only, reusing existing stick-push-v2 and plate-slide-v2 from direct_failure_100.json),
and plot all 3 tasks side-by-side comparing PRM v1 L/D weights vs. conditional failure rates.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "RL")]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import prm.eval_direct_failure_100 as D
import prm.eval_objective_difficulty as E
import prm.task_specs as TS

DOOR_3STAGE_CKPT = ROOT_DIR / "prm_ckpt" / "door-open-v2-3stage_ftheta_v2arch_v1w_dist.pt"
FALLBACK_W = [0.2018, 0.3290, 0.4692]
DOOR_TASK = "door-open-v2"
K_DOOR3 = 4
OUT_DIR = E.OUT_DIR


class DoorOpen3StageDetector:
    """Matches door-open-v2-3stage relabeling: S0 lift -> S1 lower/grasp -> S2 pull -> S3 done."""

    def __init__(
        self,
        open_thresh: float = TS.DOOR_OPEN_PULL_THRESH,
        success_radius: float = TS.DOOR_OPEN_SUCCESS_RADIUS,
        lift_dz: float = 0.090,
        lift_dxy: float = 0.15,
        reset_dxy: float = 0.22,
        reset_dz: float = 0.06,
    ):
        self.base = TS.DoorOpenStageDetector(open_thresh=open_thresh, success_radius=success_radius)
        self.lift_dz = lift_dz
        self.lift_dxy = lift_dxy
        self.reset_dxy = reset_dxy
        self.reset_dz = reset_dz
        self.reached_lift = False

    def reset(self, obs0: np.ndarray, env) -> int:
        self.base.reset(obs0, env)
        self.reached_lift = False
        return 0

    def get_stage(self, obs: np.ndarray, info: dict | None = None) -> int:
        old_st = self.base.get_stage(obs, info)
        if old_st >= 2:
            return 3
        if old_st == 1:
            return 2
        hand_pos = np.asarray(obs[0:3], dtype=np.float32)
        handle_pos = np.asarray(obs[4:7], dtype=np.float32)
        dz = float(hand_pos[2] - handle_pos[2])
        dxy = float(np.linalg.norm(hand_pos[:2] - handle_pos[:2]))
        if dz >= self.lift_dz and dxy <= self.lift_dxy:
            self.reached_lift = True
        elif self.reached_lift and (dxy > self.reset_dxy and dz < self.reset_dz):
            self.reached_lift = False
        return 1 if self.reached_lift else 0


_DOOR_CACHE = None


def _get_door():
    global _DOOR_CACHE
    if _DOOR_CACHE is None:
        import metaworld
        import metaworld.policies as P
        ml1 = metaworld.ML1(DOOR_TASK, seed=0)
        env = ml1.train_classes[DOOR_TASK]()
        pol = P.SawyerDoorOpenV2Policy()
        _DOOR_CACHE = (ml1, env, pol)
    return _DOOR_CACHE


def _reset_door3(tid: int):
    ml1, env, policy = _get_door()
    env.set_task(ml1.train_tasks[tid])
    obs = env.reset()
    obs = (obs[0] if isinstance(obs, tuple) else obs).copy()
    det = DoorOpen3StageDetector()
    stage = det.reset(obs, env)
    return env, policy, det, obs, stage


def _clean_door3(tid: int):
    env, policy, det, obs, stage = _reset_door3(tid)
    stages = [stage]
    for _ in range(E.MAX_RL_STEPS):
        obs, info = E._step(env, E._expert(policy, obs))
        stage = det.get_stage(obs, info)
        stages.append(stage)
        if stage == K_DOOR3 - 1:
            break
    return {"tid": tid, "stages": stages}


def _isolated_door3(args):
    tid, k, kind, level, budget, seed = args
    env, policy, det, obs, stage = _reset_door3(tid)
    t = 0
    while stage < k and t < E.MAX_RL_STEPS:
        obs, info = E._step(env, E._expert(policy, obs))
        stage = det.get_stage(obs, info)
        t += 1
    if stage < k:
        return {"status": "not_entered"}
    if stage > k:
        return {"status": "skipped"}
    noise = D.Noise(kind, level, np.random.default_rng(seed))
    ever_regress = False
    for n in range(1, min(budget, E.MAX_RL_STEPS - t) + 1):
        obs, info = E._step(env, noise(E._expert(policy, obs)))
        stage = det.get_stage(obs, info)
        ever_regress |= stage < k
        if stage > k:
            return {"status": "pass", "steps": n, "ever_regress": ever_regress}
    return {"status": "regress" if stage < k else "timeout", "ever_regress": ever_regress, "final_stage": int(stage)}


def _full_door3(args):
    tid, kind, level, horizon, seed = args
    env, policy, det, obs, stage = _reset_door3(tid)
    noise = D.Noise(kind, level, np.random.default_rng(seed))
    max_stage = stage
    for _ in range(horizon):
        obs, info = E._step(env, noise(E._expert(policy, obs)))
        stage = det.get_stage(obs, info)
        max_stage = max(max_stage, stage)
        if stage == K_DOOR3 - 1:
            break
    return {"max_stage": int(max_stage), "final_stage": int(stage)}


def load_door3_weights():
    if DOOR_3STAGE_CKPT.exists():
        import torch
        ck = torch.load(DOOR_3STAGE_CKPT, map_location="cpu", weights_only=False)
        return [float(x) for x in ck["stage_weights_w"]]
    return list(FALLBACK_W)


def norm_share(vals):
    arr = np.asarray(vals, dtype=float)
    s = np.nansum(arr)
    return (arr / s) if s > 1e-12 else np.zeros_like(arr)


def plot_three_tasks(res: dict):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.8, "axes.titlesize": 10.2,
        "axes.labelsize": 8.8, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })

    task_specs = [
        ("stick-push-v2", "stick-push (3 stages)", ["S0\ngrasp stick", "S1\ncarry to kettle", "S2\npush kettle"]),
        ("plate-slide-v2", "plate-slide (2 stages)", ["S0\napproach", "S1\npush plate"]),
        ("door-open-v2", "door-open (new 3 stages)", ["S0\nlift above", "S1\nlower & grasp", "S2\npull open"]),
    ]

    # Colors (high-contrast, CVD-safe)
    c_w = "#6a4ce2"       # PRM weight w_k
    c_f_ou = "#008a17"    # Full-ep cond fail (OU 0.6)
    c_f_ep = "#e67e22"    # Full-ep cond fail (eps 0.5)
    c_iso = "#257de0"     # Isolated noisy mean fail

    iso_noisy_conds = ["ou_0.3", "ou_0.6", "ou_1.0", "oufull_0.6", "eps_0.3", "eps_0.5", "eps_0.7"]

    def extract_task(task: str, n_st: int):
        w = [res["isolated"][f"{task}|{k}|clean"]["w_prm"] for k in range(n_st)]
        f_ou = res["full_episode"][f"{task}|full_ou_0.6"]["stages"]
        f_ep = res["full_episode"][f"{task}|full_eps_0.5"]["stages"]
        cond_ou = [f_ou[k]["cond_fail"] for k in range(n_st)]
        cond_ou_ci = [(f_ou[k]["ci_lo"], f_ou[k]["ci_hi"]) for k in range(n_st)]
        cond_ep = [f_ep[k]["cond_fail"] for k in range(n_st)]
        cond_ep_ci = [(f_ep[k]["ci_lo"], f_ep[k]["ci_hi"]) for k in range(n_st)]
        iso_mean = [
            float(np.mean([res["isolated"][f"{task}|{k}|{c}"]["rate"] for c in iso_noisy_conds]))
            for k in range(n_st)
        ]
        iso_ou06 = [res["isolated"][f"{task}|{k}|ou_0.6"]["rate"] for k in range(n_st)]
        iso_ou06_ci = [(res["isolated"][f"{task}|{k}|ou_0.6"]["ci_lo"], res["isolated"][f"{task}|{k}|ou_0.6"]["ci_hi"]) for k in range(n_st)]
        iso_ep05 = [res["isolated"][f"{task}|{k}|eps_0.5"]["rate"] for k in range(n_st)]
        iso_ep05_ci = [(res["isolated"][f"{task}|{k}|eps_0.5"]["ci_lo"], res["isolated"][f"{task}|{k}|eps_0.5"]["ci_hi"]) for k in range(n_st)]
        iso_ou10 = [res["isolated"][f"{task}|{k}|ou_1.0"]["rate"] for k in range(n_st)]
        iso_ou10_ci = [(res["isolated"][f"{task}|{k}|ou_1.0"]["ci_lo"], res["isolated"][f"{task}|{k}|ou_1.0"]["ci_hi"]) for k in range(n_st)]
        return {
            "w": w, "cond_ou": cond_ou, "cond_ou_ci": cond_ou_ci,
            "cond_ep": cond_ep, "cond_ep_ci": cond_ep_ci,
            "iso_mean": iso_mean, "iso_ou06": iso_ou06, "iso_ou06_ci": iso_ou06_ci,
            "iso_ep05": iso_ep05, "iso_ep05_ci": iso_ep05_ci,
            "iso_ou10": iso_ou10, "iso_ou10_ci": iso_ou10_ci,
            "f_ou_raw": f_ou, "f_ep_raw": f_ep,
        }

    # ---- Figure A: 1x3 Compact (Normalized Share: w_k vs Conditional Failure vs Isolated Failure) ----
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    for ax, (task, title, labels) in zip(axes, task_specs):
        n_st = len(labels)
        d = extract_task(task, n_st)
        x = np.arange(n_st)
        bw = 0.20
        series = [
            (d["w"], "PRM weight $w_k$ (v1 $L/D$)", c_w),
            (norm_share(d["cond_ou"]), "Full-ep Cond. Fail (OU 0.6)", c_f_ou),
            (norm_share(d["cond_ep"]), "Full-ep Cond. Fail (eps 0.5)", c_f_ep),
            (norm_share(d["iso_mean"]), "Isolated Fail (7-cond mean)", c_iso),
        ]
        for idx, (vals, lab, col) in enumerate(series):
            offs = (idx - 1.5) * bw
            bars = ax.bar(x + offs, vals, width=bw * 0.92, color=col, label=lab, zorder=3)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                        ha="center", va="bottom", fontsize=7.0, color="#222222")
        ax.axhline(1.0 / n_st, color="#666666", linestyle="--", linewidth=0.9, label="Uniform $1/K$", zorder=2)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color="#e6e6e6", linewidth=0.7)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Normalized per-stage share (sum = 1)")
    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=5, fontsize=8.5)
    fig.suptitle("PRM Difficulty Weight ($w_k$, v1 $L/D$) vs. Objective Conditional Failure Share (3 Tasks)",
                 y=1.07, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in (".png", ".pdf"):
        p = OUT_DIR / f"weight_vs_cond_failure_3tasks_compact{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"[plot] saved {p}")
    plt.close(fig)

    # ---- Figure B: 2x3 Full (Top: Normalized Share | Bottom: Raw Failure Rates % with 95% Wilson CI) ----
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 7.6), sharey="row")
    for col_i, (task, title, labels) in enumerate(task_specs):
        n_st = len(labels)
        d = extract_task(task, n_st)
        x = np.arange(n_st)

        # Row 0: Normalized Share
        ax0 = axes[0, col_i]
        bw = 0.20
        top_series = [
            (d["w"], "PRM $w_k$ (v1 $L/D$)", c_w),
            (norm_share(d["cond_ou"]), "Full-ep Cond. Fail (OU 0.6)", c_f_ou),
            (norm_share(d["cond_ep"]), "Full-ep Cond. Fail (eps 0.5)", c_f_ep),
            (norm_share(d["iso_mean"]), "Isolated Fail (7-cond mean)", c_iso),
        ]
        for idx, (vals, lab, col) in enumerate(top_series):
            offs = (idx - 1.5) * bw
            bars = ax0.bar(x + offs, vals, width=bw * 0.92, color=col, label=lab, zorder=3)
            for b, v in zip(bars, vals):
                ax0.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.2f}",
                         ha="center", va="bottom", fontsize=7.0, color="#222222")
        ax0.axhline(1.0 / n_st, color="#666666", linestyle="--", linewidth=0.9, label="Uniform $1/K$", zorder=2)
        ax0.set_xticks(x)
        ax0.set_xticklabels([f"{l}\n($w$={w:.2f})" for l, w in zip(labels, d["w"])], fontsize=8.0)
        ax0.set_title(title, fontweight="bold", pad=8)
        ax0.set_ylim(0, 1.08)
        ax0.grid(axis="y", color="#e6e6e6", linewidth=0.7)
        ax0.set_axisbelow(True)

        # Row 1: Raw Failure Rates (%) with 95% Wilson CI
        ax1 = axes[1, col_i]
        bot_series = [
            (d["cond_ou"], d["cond_ou_ci"], "Full-ep Cond. (OU 0.6)", c_f_ou),
            (d["cond_ep"], d["cond_ep_ci"], "Full-ep Cond. (eps 0.5)", c_f_ep),
            (d["iso_ou06"], d["iso_ou06_ci"], "Isolated (OU 0.6)", "#257de0"),
            (d["iso_ou10"], d["iso_ou10_ci"], "Isolated (OU 1.0)", "#d63031"),
        ]
        for idx, (vals, cis, lab, col) in enumerate(bot_series):
            offs = (idx - 1.5) * bw
            yp = np.asarray(vals) * 100.0
            yerr_lo = np.clip(yp - np.asarray([c[0] for c in cis]) * 100.0, 0, None)
            yerr_hi = np.clip(np.asarray([c[1] for c in cis]) * 100.0 - yp, 0, None)
            bars = ax1.bar(x + offs, yp, width=bw * 0.92, color=col, label=lab, zorder=3,
                           yerr=[yerr_lo, yerr_hi], capsize=2.2, error_kw={"lw": 0.9, "ecolor": "#333333"})
            for b, v, hi in zip(bars, yp, yerr_hi):
                ax1.text(b.get_x() + b.get_width() / 2, min(v + hi + 2.0, 104), f"{v:.0f}%",
                         ha="center", va="bottom", fontsize=6.8, color="#222222")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, fontsize=8.2)
        ax1.set_ylim(0, 112)
        ax1.grid(axis="y", color="#e6e6e6", linewidth=0.7)
        ax1.set_axisbelow(True)

    axes[0, 0].set_ylabel("Normalized share (sum = 1)")
    axes[1, 0].set_ylabel("Raw failure rate (%) ± 95% Wilson CI")
    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[1, 0].get_legend_handles_labels()
    axes[0, 1].legend(h0, l0, loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=5, fontsize=8.3)
    axes[1, 1].legend(h1, l1, loc="upper center", bbox_to_anchor=(0.5, 1.18), ncol=4, fontsize=8.3)
    fig.suptitle("Three-Task Objective Difficulty Audit: PRM $w_k$ (v1 $L/D$) vs. Conditional & Isolated Failure Rates",
                 y=1.01, fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96), h_pad=2.6)
    for ext in (".png", ".pdf"):
        p = OUT_DIR / f"weight_vs_cond_failure_3tasks{ext}"
        fig.savefig(p, dpi=300, bbox_inches="tight")
        print(f"[plot] saved {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    base_json = OUT_DIR / "direct_failure_100.json"
    res = json.loads(base_json.read_text())
    w_door3 = load_door3_weights()
    print(f"[info] door-open 3-stage weights (v1 L/D): {np.round(w_door3, 4).tolist()}", flush=True)

    t0 = time.time()
    with Pool(args.workers) as pool:
        clean = pool.map(_clean_door3, list(range(D.N_TASKS)))
        bud_door3 = {}
        for k in range(K_DOOR3 - 1):
            durs = []
            for c in clean:
                seq = np.asarray(c["stages"])
                ge = np.where(seq >= k)[0]
                if len(ge):
                    gt = np.where(seq[ge[0]:] > k)[0]
                    if len(gt):
                        durs.append(int(gt[0]))
            T = float(np.mean(durs))
            bud_door3[str(k)] = {"T_k": T, "budget": int(math.ceil(max(E.BUDGET_MULT * T, T + E.BUDGET_MIN_EXTRA)))}
        print("[clean] door-open 3-stage budgets:", bud_door3, flush=True)

        iso_jobs, iso_keys = [], []
        ti = 2
        for k in range(K_DOOR3 - 1):
            for ci, (name, kind, lvl) in enumerate(D.ISO_CONDS):
                for tid in range(D.N_TASKS):
                    for rep in range(D.N_REPS):
                        seed = int(np.random.SeedSequence([D.BASE_SEED, 0, ti, k, ci, tid, rep]).generate_state(1)[0])
                        iso_jobs.append((tid, k, kind, lvl, bud_door3[str(k)]["budget"], seed))
                        iso_keys.append((k, name))

        horizon = min(E.MAX_RL_STEPS, sum(v["budget"] for v in bud_door3.values()))
        full_jobs, full_keys = [], []
        for ci, (name, kind, lvl) in enumerate(D.FULL_CONDS):
            for tid in range(D.N_TASKS):
                for rep in range(D.N_REPS):
                    seed = int(np.random.SeedSequence([D.BASE_SEED, 1, ti, ci, tid, rep]).generate_state(1)[0])
                    full_jobs.append((tid, kind, lvl, horizon, seed))
                    full_keys.append((name, horizon))

        print(f"[run] door-open 3-stage: {len(iso_jobs)} isolated + {len(full_jobs)} full on {args.workers} CPU workers", flush=True)
        iso_res = pool.map(_isolated_door3, iso_jobs, chunksize=16)
        full_res = pool.map(_full_door3, full_jobs, chunksize=16)

    print(f"[run] finished in {time.time() - t0:.1f}s", flush=True)

    # Replace ONLY door-open-v2 entries in copied result dict
    res["budgets"][DOOR_TASK] = bud_door3
    for k in list(res["isolated"].keys()):
        if k.startswith(f"{DOOR_TASK}|"):
            del res["isolated"][k]
    for k in list(res["full_episode"].keys()):
        if k.startswith(f"{DOOR_TASK}|"):
            del res["full_episode"][k]

    for (k, name), r in zip(iso_keys, iso_res):
        d = res["isolated"].setdefault(
            f"{DOOR_TASK}|{k}|{name}",
            {"task": DOOR_TASK, "stage": k, "cond": name, "n": 0, "fail": 0, "timeout": 0,
             "regress": 0, "ever_regress_fail": 0, "ever_regress_pass": 0, "skipped": 0, "not_entered": 0},
        )
        st = r["status"]
        if st in ("skipped", "not_entered"):
            d[st] += 1
            continue
        d["n"] += 1
        if st == "pass":
            d["ever_regress_pass"] += int(r["ever_regress"])
        else:
            d["fail"] += 1
            d[st] += 1
            d["ever_regress_fail"] += int(r["ever_regress"])

    for key, d in res["isolated"].items():
        if not key.startswith(f"{DOOR_TASK}|"):
            continue
        k = d["stage"]
        d["rate"] = d["fail"] / d["n"] if d["n"] else float("nan")
        d["ci_lo"], d["ci_hi"] = E.wilson(d["fail"], d["n"])
        d["w_prm"] = w_door3[k]
        d["T_k"] = bud_door3[str(k)]["T_k"]
        d["budget"] = bud_door3[str(k)]["budget"]

    for (name, horizon), r in zip(full_keys, full_res):
        d = res["full_episode"].setdefault(
            f"{DOOR_TASK}|{name}",
            {"task": DOOR_TASK, "cond": name, "horizon": horizon, "n": 0, "max_stage_hist": [0] * K_DOOR3},
        )
        d["n"] += 1
        d["max_stage_hist"][r["max_stage"]] += 1

    for key, d in res["full_episode"].items():
        if not key.startswith(f"{DOOR_TASK}|"):
            continue
        h = np.asarray(d["max_stage_hist"])
        d["success"] = int(h[K_DOOR3 - 1])
        d["stages"] = []
        for k in range(K_DOOR3 - 1):
            reached, passed = int(h[k:].sum()), int(h[k + 1:].sum())
            lo, hi = E.wilson(reached - passed, reached)
            d["stages"].append({
                "stage": k, "reached": reached, "passed": passed, "fail_at": reached - passed,
                "cond_fail": (reached - passed) / reached if reached else float("nan"),
                "ci_lo": lo, "ci_hi": hi, "w_prm": w_door3[k],
            })

    out_json = OUT_DIR / "direct_failure_100_door3stage.json"
    out_json.write_text(json.dumps(res, indent=1))
    print(f"[save] {out_json}")

    # Save CSV
    out_csv = OUT_DIR / "direct_failure_100_door3stage.csv"
    with open(out_csv, "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["table", "task", "stage", "condition", "w_prm", "n", "fail", "fail_rate", "ci_lo", "ci_hi",
                     "reached", "passed", "T_k", "budget_or_horizon"])
        for d in res["isolated"].values():
            wr.writerow(["isolated", d["task"], d["stage"], d["cond"], round(d["w_prm"], 4), d["n"], d["fail"],
                         round(d["rate"], 4), round(d["ci_lo"], 4), round(d["ci_hi"], 4), "", "",
                         round(d["T_k"], 2), d["budget"]])
        for d in res["full_episode"].values():
            for s in d["stages"]:
                wr.writerow(["full_episode", d["task"], s["stage"], d["cond"], round(s["w_prm"], 4), d["n"], s["fail_at"],
                             round(s["cond_fail"], 4), round(s["ci_lo"], 4), round(s["ci_hi"], 4),
                             s["reached"], s["passed"], "", d["horizon"]])
    print(f"[save] {out_csv}")

    # Print crisp summary table
    print("\n=== 3-Stage door-open-v2 Summary (100 episodes) ===")
    print("Isolated failure rates:")
    print(f"  {'Stage':5s} | {'w_prm':6s} | {'T_k':5s} | {'clean':6s} | {'ou0.3':6s} | {'ou0.6':6s} | {'ou1.0':6s} | {'eps0.3':6s} | {'eps0.5':6s} | {'eps0.7':6s}")
    for k in range(K_DOOR3 - 1):
        vals = [res["isolated"][f"{DOOR_TASK}|{k}|{c}"]["rate"] * 100 for c in
                ["clean", "ou_0.3", "ou_0.6", "ou_1.0", "eps_0.3", "eps_0.5", "eps_0.7"]]
        tk = bud_door3[str(k)]["T_k"]
        print(f"  S{k:<4d} | {w_door3[k]:.4f} | {tk:5.1f} | " + " | ".join(f"{v:5.1f}%" for v in vals))

    print("\nFull-episode conditional failure rates (fail_at / reached):")
    for cname in ["full_clean", "full_ou_0.6", "full_eps_0.5"]:
        d = res["full_episode"][f"{DOOR_TASK}|{cname}"]
        parts = [f"S{s['stage']}: {s['fail_at']}/{s['reached']} ({s['cond_fail']*100:.1f}%)" for s in d["stages"]]
        print(f"  {cname:12s} (succ={d['success']:3d}/100): " + " | ".join(parts))

    plot_three_tasks(res)


if __name__ == "__main__":
    main()
