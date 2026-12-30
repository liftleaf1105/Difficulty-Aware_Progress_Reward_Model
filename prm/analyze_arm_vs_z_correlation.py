"""Calculate the distance travelled by the robot's arm (hand_pos) vs. the length of
the corresponding CLIP latent difference (||delta z_t||_2), and evaluate their
Pearson & Spearman correlation at both step-level and episode-level.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def pearson_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    return float(np.corrcoef(rx, ry)[0, 1])


def concordance_index(x: np.ndarray, y: np.ndarray) -> float:
    """Pairwise order agreement / Concordance Index: P(y_i > y_j | x_i > x_j)."""
    n = len(x)
    if n < 3 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    iu = np.triu_indices(n, k=1)
    sx = np.sign(x[iu[0]] - x[iu[1]])
    sy = np.sign(y[iu[0]] - y[iu[1]])
    valid = sx != 0
    if not np.any(valid):
        return float("nan")
    prod = sx[valid] * sy[valid]
    c = float(np.sum(prod > 0))
    ties_y = float(np.sum(sy[valid] == 0))
    return float((c + 0.5 * ties_y) / float(np.sum(valid)))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--npz-path", type=str, default=None, help="Dataset .npz containing hand_pos and z_seq")
    p.add_argument(
        "--task-name",
        type=str,
        default="plate-slide-v2",
        help="Used when --npz-path is omitted (default: plate-slide-v2)",
    )
    p.add_argument("--out-dir", type=str, default="prm_vis")
    p.add_argument("--ftheta-ckpt", type=str, default=None, help="Optional f_theta .pt checkpoint to read saved stage_weights_w")
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    default_map = {
        "plate-slide-v2": "prm_data/plate-slide-v2_v2_val.npz",
        "door-open-v2": "prm_data/door-open-v2_val.npz",
        "stick-push-v2": "prm_data/stick-push-v2_val.npz",
        "basketball-v3": "prm_data/basketball-v3_val.npz",
    }
    npz_path = Path(args.npz_path or default_map.get(args.task_name, f"prm_data/{args.task_name}_val.npz"))
    data = np.load(npz_path, allow_pickle=True)
    if "hand_pos" not in data.files or "z_seq" not in data.files:
        raise KeyError(f"{npz_path} must contain 'hand_pos' and 'z_seq' (has {data.files})")

    hand = data["hand_pos"].astype(np.float64)  # (N, T, 3)
    z = data["z_seq"].astype(np.float64)        # (N, T, D)
    ep_types = np.asarray([str(e) for e in data["ep_types"]]) if "ep_types" in data.files else np.array(["all"] * len(z))
    stages = data["stages"].astype(np.int64) if "stages" in data.files else None

    # Step-level differences: (N, T-1)
    d_arm_step = np.linalg.norm(hand[:, 1:, :] - hand[:, :-1, :], axis=-1)
    d_z_step = np.linalg.norm(z[:, 1:, :] - z[:, :-1, :], axis=-1)

    # Episode-level cumulative path length: (N,)
    arm_ep_len = d_arm_step.sum(axis=1)
    z_ep_len = d_z_step.sum(axis=1)

    # Episode-level net displacement: (N,)
    arm_ep_disp = np.linalg.norm(hand[:, -1, :] - hand[:, 0, :], axis=-1)
    z_ep_disp = np.linalg.norm(z[:, -1, :] - z[:, 0, :], axis=-1)

    all_arm_s = d_arm_step.reshape(-1)
    all_z_s = d_z_step.reshape(-1)

    print(f"=== Arm Distance vs. ||delta z|| Analysis ({npz_path.name}, N={len(z)}, T={z.shape[1]}) ===")
    print(
        f"  [Step-level]    mean_arm={all_arm_s.mean():.5f} m | mean_dz={all_z_s.mean():.5f} | "
        f"Pearson r={pearson_corr(all_arm_s, all_z_s):.4f} | Spearman rho={spearman_corr(all_arm_s, all_z_s):.4f}"
    )
    print(
        f"  [Episode path]  mean_arm={arm_ep_len.mean():.4f} m | mean_Lz={z_ep_len.mean():.4f} | "
        f"Pearson r={pearson_corr(arm_ep_len, z_ep_len):.4f} | Spearman rho={spearman_corr(arm_ep_len, z_ep_len):.4f}"
    )
    print(
        f"  [Episode disp]  mean_arm={arm_ep_disp.mean():.4f} m | mean_Dz={z_ep_disp.mean():.4f} | "
        f"Pearson r={pearson_corr(arm_ep_disp, z_ep_disp):.4f} | Spearman rho={spearman_corr(arm_ep_disp, z_ep_disp):.4f}"
    )

    stats_rows = [
        ("ALL", "step", len(all_arm_s), all_arm_s.mean(), all_z_s.mean(), pearson_corr(all_arm_s, all_z_s), spearman_corr(all_arm_s, all_z_s)),
        ("ALL", "episode_path", len(arm_ep_len), arm_ep_len.mean(), z_ep_len.mean(), pearson_corr(arm_ep_len, z_ep_len), spearman_corr(arm_ep_len, z_ep_len)),
        ("ALL", "episode_disp", len(arm_ep_disp), arm_ep_disp.mean(), z_ep_disp.mean(), pearson_corr(arm_ep_disp, z_ep_disp), spearman_corr(arm_ep_disp, z_ep_disp)),
    ]

    print("\n  --- By episode type (step-level & episode path) ---")
    for et in list(dict.fromkeys(ep_types.tolist())):
        m = ep_types == et
        a_s, z_s = d_arm_step[m].reshape(-1), d_z_step[m].reshape(-1)
        a_e, z_e = arm_ep_len[m], z_ep_len[m]
        r_s, rho_s = pearson_corr(a_s, z_s), spearman_corr(a_s, z_s)
        r_e, rho_e = pearson_corr(a_e, z_e), spearman_corr(a_e, z_e)
        print(
            f"  {et:20s} (n={int(m.sum()):3d}) | "
            f"step r={r_s:+.4f}, rho={rho_s:+.4f} | ep_path r={r_e:+.4f}, rho={rho_e:+.4f}"
        )
        stats_rows.append((et, "step", len(a_s), a_s.mean(), z_s.mean(), r_s, rho_s))
        stats_rows.append((et, "episode_path", len(a_e), a_e.mean(), z_e.mean(), r_e, rho_e))

    if stages is not None:
        print("\n  --- By stage (step-level, keyed by stages[:, :-1]) ---")
        st_step = stages[:, :-1]
        for k in sorted(set(st_step.reshape(-1).tolist())):
            mk = st_step == k
            a_k, z_k = d_arm_step[mk], d_z_step[mk]
            r_k, rho_k = pearson_corr(a_k, z_k), spearman_corr(a_k, z_k)
            print(
                f"  Stage {k} (steps={int(mk.sum()):5d}) | "
                f"mean_arm={a_k.mean():.5f} m | mean_dz={z_k.mean():.5f} | r={r_k:+.4f}, rho={rho_k:+.4f}"
            )
            stats_rows.append((f"Stage_{k}", "step", len(a_k), a_k.mean(), z_k.mean(), r_k, rho_k))

    # --- Difficulty Weights vs. Real Arm Distance vs. Latent z Lengths (expert episodes) ---
    diff_rows = []
    if stages is not None:
        num_active = int(stages.max())
        if num_active >= 1:
            z_L_all = [[] for _ in range(num_active)]
            z_clean_segs = [[] for _ in range(num_active)]
            arm_L_all = [[] for _ in range(num_active)]
            arm_clean_segs = [[] for _ in range(num_active)]

            for i in range(len(z)):
                et = ep_types[i]
                if not et.startswith("expert"):
                    continue
                st_i = stages[i]
                bounds = []
                valid = True
                for j in range(num_active):
                    idx_j = np.where(st_i >= j + 1)[0]
                    if len(idx_j) == 0:
                        valid = False
                        break
                    bounds.append(int(idx_j[0]))
                if not valid:
                    continue
                b_pts = [0] + bounds
                is_clean = (et == "expert_clean") or (not np.any(ep_types == "expert_clean"))
                for k in range(num_active):
                    a, e = b_pts[k], b_pts[k + 1]
                    if e <= a:
                        continue
                    z_seg = z[i, a : e + 1]
                    arm_seg = hand[i, a : e + 1]
                    Lz = float(np.linalg.norm(z_seg[1:] - z_seg[:-1], axis=-1).sum())
                    La = float(np.linalg.norm(arm_seg[1:] - arm_seg[:-1], axis=-1).sum())
                    z_L_all[k].append(Lz)
                    arm_L_all[k].append(La)
                    if is_clean:
                        Dz = float(np.linalg.norm(z_seg[-1] - z_seg[0]))
                        Da = float(np.linalg.norm(arm_seg[-1] - arm_seg[0]))
                        z_clean_segs[k].append((Dz, Lz, e - a))
                        arm_clean_segs[k].append((Da, La, e - a))

            if all(len(z_clean_segs[k]) > 0 for k in range(num_active)):
                z_L_star = [float(np.percentile(z_L_all[k], 10.0)) for k in range(num_active)]
                arm_L_star = [float(np.percentile(arm_L_all[k], 10.0)) for k in range(num_active)]

                s_z = np.array([
                    np.mean([Dz * np.log1p(Lz / (z_L_star[k] + 1e-8)) for Dz, Lz, _ in z_clean_segs[k]])
                    for k in range(num_active)
                ])
                w_z = s_z / max(float(s_z.sum()), 1e-8)

                s_arm = np.array([
                    np.mean([Da * np.log1p(La / (arm_L_star[k] + 1e-8)) for Da, La, _ in arm_clean_segs[k]])
                    for k in range(num_active)
                ])
                w_arm_tort = s_arm / max(float(s_arm.sum()), 1e-8)

                mean_Lz = np.array([np.mean([x[1] for x in z_clean_segs[k]]) for k in range(num_active)])
                mean_Dz = np.array([np.mean([x[0] for x in z_clean_segs[k]]) for k in range(num_active)])
                mean_La = np.array([np.mean([x[1] for x in arm_clean_segs[k]]) for k in range(num_active)])
                mean_Da = np.array([np.mean([x[0] for x in arm_clean_segs[k]]) for k in range(num_active)])
                mean_steps = np.array([np.mean([x[2] for x in z_clean_segs[k]]) for k in range(num_active)])

                w_arm_len = mean_La / max(float(mean_La.sum()), 1e-8)
                w_z_len = mean_Lz / max(float(mean_Lz.sum()), 1e-8)

                ckpt_w = None
                if args.ftheta_ckpt and Path(args.ftheta_ckpt).exists():
                    import torch
                    fck = torch.load(args.ftheta_ckpt, map_location="cpu", weights_only=False)
                    if "stage_weights_w" in fck:
                        ckpt_w = np.asarray(fck["stage_weights_w"], dtype=np.float64)

                print("\n  --- Stage Difficulty Weights vs. Real Arm Distance vs. Latent z Lengths (expert_clean) ---")
                for k in range(num_active):
                    ckpt_str = f" | ckpt_w={ckpt_w[k]:.4f}" if ckpt_w is not None else ""
                    print(
                        f"  Stage {k} | steps={mean_steps[k]:4.1f} | "
                        f"arm(D={mean_Da[k]:.4f}m, L={mean_La[k]:.4f}m, L_share={w_arm_len[k]:.4f}, tort_w={w_arm_tort[k]:.4f}) | "
                        f"z(D={mean_Dz[k]:.4f}, L={mean_Lz[k]:.4f}, L_share={w_z_len[k]:.4f}, w_k={w_z[k]:.4f}){ckpt_str}"
                    )
                    diff_rows.append((
                        k, mean_steps[k], mean_Da[k], mean_La[k], w_arm_len[k], w_arm_tort[k],
                        mean_Dz[k], mean_Lz[k], w_z_len[k], w_z[k],
                        float(ckpt_w[k]) if ckpt_w is not None else float("nan"),
                    ))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = npz_path.stem
    short_title_map = {
        "plate-slide": "Plate Slide",
        "door-open": "Door Open",
        "stick-push": "Stick Push",
        "basketball": "Basketball",
    }
    short_title = next((v for k, v in short_title_map.items() if k in stem), stem.replace("_", " ").title())

    csv_path = out_dir / f"{stem}_arm_vs_z_stats.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "level", "count", "mean_arm_dist", "mean_z_dist", "pearson_r", "spearman_rho"])
        for row in stats_rows:
            w.writerow([row[0], row[1], row[2], f"{row[3]:.6f}", f"{row[4]:.6f}", f"{row[5]:.6f}", f"{row[6]:.6f}"])
    print(f"\nSaved stats CSV -> {csv_path}")

    # 2-panel scatter plot with linear fit (single color, no per-ep_type legend)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=args.dpi)

    ax1.scatter(all_arm_s, all_z_s, s=8, alpha=0.35, color="#1f77b4")
    ax2.scatter(arm_ep_len, z_ep_len, s=35, alpha=0.80, color="#1f77b4")

    for ax, x, y, title, xlab, ylab in (
        (
            ax1,
            all_arm_s,
            all_z_s,
            f"Step-Level (r={pearson_corr(all_arm_s, all_z_s):.3f}, rho={spearman_corr(all_arm_s, all_z_s):.3f})",
            "Arm Step Distance ||hand_{t+1} - hand_t||_2 (m)",
            "Latent Step Length ||z_{t+1} - z_t||_2",
        ),
        (
            ax2,
            arm_ep_len,
            z_ep_len,
            f"Episode Path Length (r={pearson_corr(arm_ep_len, z_ep_len):.3f}, rho={spearman_corr(arm_ep_len, z_ep_len):.3f})",
            "Total Arm Distance Travelled (m)",
            "Total Latent Path Length L_z",
        ),
    ):
        if len(x) >= 2 and np.std(x) > 1e-12:
            slope, intercept = np.polyfit(x, y, 1)
            xs = np.linspace(float(x.min()), float(x.max()), 100)
            ax.plot(xs, slope * xs + intercept, color="black", linestyle="--", linewidth=1.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel(xlab, fontsize=9.5)
        ax.set_ylabel(ylab, fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle(f"Robot Arm Distance vs. CLIP Latent Difference ({npz_path.name})", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])

    fig_path = out_dir / f"{stem}_arm_vs_z_corr.png"
    fig.savefig(fig_path, dpi=args.dpi)
    print(f"Saved correlation plot -> {fig_path}")

    # Publication-ready single-panel episode-level plot (LaTeX mathtext, no redundant titles)
    r_ep = pearson_corr(arm_ep_len, z_ep_len)
    rho_ep = spearman_corr(arm_ep_len, z_ep_len)
    c_ep = concordance_index(arm_ep_len, z_ep_len)
    with plt.rc_context({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
    }):
        fig_ep, ax_ep = plt.subplots(figsize=(5.6, 4.4), dpi=max(args.dpi, 300))
        ax_ep.scatter(
            arm_ep_len,
            z_ep_len,
            s=32,
            alpha=0.78,
            color="#1f77b4",
            edgecolors="white",
            linewidths=0.4,
            zorder=3,
        )
        if len(arm_ep_len) >= 2 and np.std(arm_ep_len) > 1e-12:
            slope, intercept = np.polyfit(arm_ep_len, z_ep_len, 1)
            xs = np.linspace(float(arm_ep_len.min()), float(arm_ep_len.max()), 100)
            ax_ep.plot(xs, slope * xs + intercept, color="#222222", linestyle="--", linewidth=1.6, zorder=4)

        ax_ep.set_title(short_title, fontsize=13, pad=8)
        ax_ep.set_xlabel("Arm Distance Travelled (m)")
        ax_ep.set_ylabel(r"Latent Path Length ($L_z$)")
        ax_ep.spines["top"].set_visible(False)
        ax_ep.spines["right"].set_visible(False)
        ax_ep.grid(True, linestyle="--", alpha=0.35, zorder=0)
        ax_ep.text(
            0.96,
            0.06,
            f"$r = {r_ep:.3f}$\n$\\rho = {rho_ep:.3f}$\n$C = {c_ep:.3f}$",
            transform=ax_ep.transAxes,
            ha="right",
            va="bottom",
            fontsize=12,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            zorder=5,
        )
        fig_ep.tight_layout()
        ep_fig_path = out_dir / f"{stem}_episode_arm_vs_z.png"
        fig_ep.savefig(ep_fig_path, dpi=max(args.dpi, 300), bbox_inches="tight")
        plt.close(fig_ep)
        print(f"Saved report episode plot (r={r_ep:.3f}, rho={rho_ep:.3f}, C={c_ep:.3f}) -> {ep_fig_path}")

    # Publication-ready per-subtask split plot (1 panel per active subtask)
    if stages is not None:
        num_active = int(stages.max())
        if num_active >= 1:
            st_step = stages[:, :-1]
            per_sub = []
            for k in range(num_active):
                arm_k, z_k = [], []
                for i in range(len(z)):
                    mk = st_step[i] == k
                    if np.any(mk):
                        arm_k.append(float(d_arm_step[i, mk].sum()))
                        z_k.append(float(d_z_step[i, mk].sum()))
                per_sub.append((k, np.asarray(arm_k, dtype=np.float64), np.asarray(z_k, dtype=np.float64)))

            with plt.rc_context({
                "font.family": "serif",
                "mathtext.fontset": "cm",
                "axes.labelsize": 11.5,
                "xtick.labelsize": 10,
                "ytick.labelsize": 10,
            }):
                fig_sub, axes_sub = plt.subplots(
                    1, num_active, figsize=(4.6 * num_active, 4.1), dpi=max(args.dpi, 300)
                )
                if num_active == 1:
                    axes_sub = [axes_sub]

                sub_summary = []
                for ax_s, (k, a_k, z_k) in zip(axes_sub, per_sub):
                    r_k = pearson_corr(a_k, z_k)
                    rho_k = spearman_corr(a_k, z_k)
                    c_k = concordance_index(a_k, z_k)
                    sub_summary.append(f"S{k}(n={len(a_k)}, r={r_k:.3f}, rho={rho_k:.3f}, C={c_k:.3f})")

                    ax_s.scatter(
                        a_k,
                        z_k,
                        s=28,
                        alpha=0.78,
                        color="#1f77b4",
                        edgecolors="white",
                        linewidths=0.4,
                        zorder=3,
                    )
                    if len(a_k) >= 2 and np.std(a_k) > 1e-12:
                        slope, intercept = np.polyfit(a_k, z_k, 1)
                        xs = np.linspace(float(a_k.min()), float(a_k.max()), 100)
                        ax_s.plot(xs, slope * xs + intercept, color="#222222", linestyle="--", linewidth=1.5, zorder=4)

                    ax_s.set_title(f"Subtask {k}", fontsize=12)
                    ax_s.set_xlabel("Arm Distance Travelled (m)")
                    if k == 0:
                        ax_s.set_ylabel(r"Latent Path Length ($L_z$)")
                    ax_s.spines["top"].set_visible(False)
                    ax_s.spines["right"].set_visible(False)
                    ax_s.tick_params(top=False, right=False)
                    ax_s.grid(True, linestyle="--", alpha=0.35, zorder=0)
                    ax_s.text(
                        0.96,
                        0.06,
                        f"$r = {r_k:.3f}$\n$\\rho = {rho_k:.3f}$\n$C = {c_k:.3f}$",
                        transform=ax_s.transAxes,
                        ha="right",
                        va="bottom",
                        fontsize=11,
                        bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cccccc", alpha=0.92),
                        zorder=5,
                    )

                fig_sub.tight_layout()
                sub_fig_path = out_dir / f"{stem}_subtask_arm_vs_z.png"
                fig_sub.savefig(sub_fig_path, dpi=max(args.dpi, 300), bbox_inches="tight")
                plt.close(fig_sub)
                print(f"Saved report subtask plot ({' | '.join(sub_summary)}) -> {sub_fig_path}")

                # Combined single-panel plot pooling all subtask segments of this task
                all_sub_arm = np.concatenate([a_k for _, a_k, _ in per_sub])
                all_sub_z = np.concatenate([z_k for _, _, z_k in per_sub])
                r_all = pearson_corr(all_sub_arm, all_sub_z)
                rho_all = spearman_corr(all_sub_arm, all_sub_z)
                c_all = concordance_index(all_sub_arm, all_sub_z)

                # Within-subtask pooled concordance: compare only pairs belonging to the same subtask k
                within_c_num = 0.0
                within_c_den = 0.0
                for _, a_k, z_k in per_sub:
                    nk = len(a_k)
                    if nk < 2:
                        continue
                    iu = np.triu_indices(nk, k=1)
                    sx = np.sign(a_k[iu[0]] - a_k[iu[1]])
                    sy = np.sign(z_k[iu[0]] - z_k[iu[1]])
                    valid = sx != 0
                    if np.any(valid):
                        prod = sx[valid] * sy[valid]
                        within_c_num += float(np.sum(prod > 0)) + 0.5 * float(np.sum(sy[valid] == 0))
                        within_c_den += float(np.sum(valid))
                c_within = float(within_c_num / within_c_den) if within_c_den > 0 else float("nan")

                fig_pool, ax_pool = plt.subplots(figsize=(5.6, 4.4), dpi=max(args.dpi, 300))
                ax_pool.scatter(
                    all_sub_arm,
                    all_sub_z,
                    s=28,
                    alpha=0.78,
                    color="#1f77b4",
                    edgecolors="white",
                    linewidths=0.4,
                    zorder=3,
                )
                if len(all_sub_arm) >= 2 and np.std(all_sub_arm) > 1e-12:
                    slope, intercept = np.polyfit(all_sub_arm, all_sub_z, 1)
                    xs = np.linspace(float(all_sub_arm.min()), float(all_sub_arm.max()), 100)
                    ax_pool.plot(xs, slope * xs + intercept, color="#222222", linestyle="--", linewidth=1.6, zorder=4)

                ax_pool.set_title(short_title, fontsize=13, pad=8)
                ax_pool.set_xlabel("Arm Distance Travelled (m)")
                ax_pool.set_ylabel(r"Latent Path Length ($L_z$)")
                ax_pool.spines["top"].set_visible(False)
                ax_pool.spines["right"].set_visible(False)
                ax_pool.tick_params(top=False, right=False)
                ax_pool.grid(True, linestyle="--", alpha=0.35, zorder=0)
                ax_pool.text(
                    0.96,
                    0.06,
                    f"$r = {r_all:.3f}$\n$\\rho = {rho_all:.3f}$\n$C = {c_all:.3f}$\n$C_{{\\mathrm{{within}}}} = {c_within:.3f}$",
                    transform=ax_pool.transAxes,
                    ha="right",
                    va="bottom",
                    fontsize=11.5,
                    bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
                    zorder=5,
                )
                fig_pool.tight_layout()
                pool_fig_path = out_dir / f"{stem}_subtask_pooled_arm_vs_z.png"
                fig_pool.savefig(pool_fig_path, dpi=max(args.dpi, 300), bbox_inches="tight")
                plt.close(fig_pool)
                print(
                    f"Saved pooled subtask plot (n={len(all_sub_arm)}, r={r_all:.3f}, rho={rho_all:.3f}, "
                    f"C={c_all:.3f}, C_within={c_within:.3f}) -> {pool_fig_path}"
                )

    if diff_rows:
        diff_csv = out_dir / f"{stem}_difficulty_vs_arm_z.csv"
        with open(diff_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "stage", "mean_steps", "arm_D_m", "arm_L_m", "arm_L_share", "arm_tort_w",
                "z_D", "z_L", "z_L_share", "z_difficulty_w", "ckpt_w",
            ])
            for r in diff_rows:
                w.writerow([r[0]] + [f"{v:.6f}" for v in r[1:]])
        print(f"Saved difficulty comparison CSV -> {diff_csv}")

        fig_w, ax_w = plt.subplots(figsize=(9, 4.8), dpi=args.dpi)
        ks = np.arange(len(diff_rows))
        width = 0.2
        ax_w.bar(ks - 1.5 * width, [r[4] for r in diff_rows], width, label="Real Arm Path Share (L_arm)")
        ax_w.bar(ks - 0.5 * width, [r[5] for r in diff_rows], width, label="Real Arm Tortuosity Weight")
        ax_w.bar(ks + 0.5 * width, [r[8] for r in diff_rows], width, label="Latent z Path Share (L_z)")
        ax_w.bar(ks + 1.5 * width, [r[9] for r in diff_rows], width, label="Latent Difficulty Weight w_k (p10)")
        ax_w.set_xticks(ks)
        ax_w.set_xticklabels([f"Stage {r[0]}" for r in diff_rows])
        ax_w.set_ylabel("Normalized Weight / Share")
        ax_w.set_ylim(0.0, 1.0)
        ax_w.set_title(f"Stage Difficulty Weights vs. Real Arm Distance & Latent z Length ({npz_path.name})")
        ax_w.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax_w.legend(loc="best", fontsize=8.5, frameon=True)
        fig_w.tight_layout()
        fig_w_path = out_dir / f"{stem}_difficulty_vs_arm_z.png"
        fig_w.savefig(fig_w_path, dpi=args.dpi)
        print(f"Saved difficulty comparison plot -> {fig_w_path}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
