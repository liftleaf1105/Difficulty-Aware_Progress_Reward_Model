"""Generate a single 1x3 publication-ready figure comparing pooled subtask
Arm Distance Travelled vs. Latent Path Length (L_z) for Plate Slide, Door Open,
and Stick Push, with subtasks colored distinctly.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from prm.analyze_arm_vs_z_correlation import (
    concordance_index,
    pearson_corr,
    spearman_corr,
)

TASKS = [
    ("Plate Slide", ROOT_DIR / "prm_data" / "plate-slide-v2_v2_train.npz"),
    ("Door Open", ROOT_DIR / "prm_data" / "door-open-v2_train.npz"),
    ("Stick Push", ROOT_DIR / "prm_data" / "stick-push-v2_train.npz"),
]

SUBTASK_NAMES = {
    "Plate Slide": ["Approach", "Push"],
    "Door Open": ["Grasp", "Pull"],
    "Stick Push": ["Grasp", "Carry", "Push"],
}

SUBTASK_COLORS = {
    0: "#1f77b4",  # Blue
    1: "#ff7f0e",  # Orange
    2: "#9467bd",  # Purple
}


def compute_within_concordance(per_sub: list[tuple[int, np.ndarray, np.ndarray]]) -> float:
    num = 0.0
    den = 0.0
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
            num += float(np.sum(prod > 0)) + 0.5 * float(np.sum(sy[valid] == 0))
            den += float(np.sum(valid))
    return float(num / den) if den > 0 else float("nan")


def main():
    out_path = ROOT_DIR / "prm_vis" / "three_tasks_subtask_pooled_arm_vs_z.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
    }):
        fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=300)

        for col_idx, (ax, (title, npz_path)) in enumerate(zip(axes, TASKS)):
            data = np.load(npz_path, allow_pickle=True)
            ep_types = np.asarray([str(e) for e in data["ep_types"]])
            exp_mask = ep_types == "expert_clean"
            hand = data["hand_pos"][exp_mask].astype(np.float64)
            z = data["z_seq"][exp_mask].astype(np.float64)
            stages = data["stages"][exp_mask].astype(np.int64)

            d_arm_step = np.linalg.norm(hand[:, 1:, :] - hand[:, :-1, :], axis=-1)
            d_z_step = np.linalg.norm(z[:, 1:, :] - z[:, :-1, :], axis=-1)
            st_step = stages[:, :-1]
            num_active = int(stages.max())

            per_sub = []
            for k in range(num_active):
                arm_k, z_k = [], []
                for i in range(len(z)):
                    mk = st_step[i] == k
                    if np.any(mk):
                        arm_k.append(float(d_arm_step[i, mk].sum()))
                        z_k.append(float(d_z_step[i, mk].sum()))
                per_sub.append((k, np.asarray(arm_k, dtype=np.float64), np.asarray(z_k, dtype=np.float64)))

            for k, a_k, z_k in per_sub:
                ax.scatter(
                    a_k,
                    z_k,
                    s=26,
                    alpha=0.78,
                    color=SUBTASK_COLORS.get(k, "#2ca02c"),
                    edgecolors="white",
                    linewidths=0.35,
                    label=SUBTASK_NAMES[title][k] if k < len(SUBTASK_NAMES[title]) else f"Subtask {k}",
                    zorder=3,
                )

            all_arm = np.concatenate([a_k for _, a_k, _ in per_sub])
            all_z = np.concatenate([z_k for _, _, z_k in per_sub])
            r_all = pearson_corr(all_arm, all_z)
            rho_all = spearman_corr(all_arm, all_z)
            c_all = concordance_index(all_arm, all_z)
            c_within = compute_within_concordance(per_sub)

            if len(all_arm) >= 2 and np.std(all_arm) > 1e-12:
                slope, intercept = np.polyfit(all_arm, all_z, 1)
                xs = np.linspace(float(all_arm.min()), float(all_arm.max()), 100)
                ax.plot(xs, slope * xs + intercept, color="#222222", linestyle="--", linewidth=1.5, zorder=4)

            ax.set_title(title, fontsize=13, pad=8)
            ax.set_xlabel("Arm Distance Travelled (m)")
            if col_idx == 0:
                ax.set_ylabel(r"Latent Path Length ($L_z$)")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.tick_params(top=False, right=False)
            ax.grid(True, linestyle="--", alpha=0.35, zorder=0)
            ax.legend(
                loc="upper left",
                fontsize=9.5,
                frameon=True,
                facecolor="white",
                edgecolor="#cccccc",
                framealpha=0.92,
                markerscale=1.15,
            )
            ax.text(
                0.96,
                0.05,
                f"$r = {r_all:.3f}$\n$\\rho = {rho_all:.3f}$\n$C = {c_all:.3f}$\n$C_{{\\mathrm{{within}}}} = {c_within:.3f}$",
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=10.5,
                bbox=dict(boxstyle="round,pad=0.32", facecolor="white", edgecolor="#cccccc", alpha=0.92),
                zorder=5,
            )
            print(
                f"{title:12s} | n={len(all_arm):3d} | r={r_all:.3f} | rho={rho_all:.3f} | "
                f"C={c_all:.3f} | C_within={c_within:.3f}"
            )

        fig.tight_layout(w_pad=1.6)
        fig.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved -> {out_path}")

        # Single combined scatter plot of all 3 tasks together (expert_clean),
        # coloring every (task, subtask) distinctly and showing r, rho, C_within
        subtask_palette = [
            "#1f77b4",  # Plate Slide S0 (Blue)
            "#17becf",  # Plate Slide S1 (Cyan)
            "#ff7f0e",  # Door Open S0 (Orange)
            "#d62728",  # Door Open S1 (Red)
            "#2ca02c",  # Stick Push S0 (Green)
            "#9467bd",  # Stick Push S1 (Purple)
            "#e377c2",  # Stick Push S2 (Magenta)
        ]
        fig_all, ax_all = plt.subplots(figsize=(6.4, 4.8), dpi=300)
        pooled_arm_list, pooled_z_list, pooled_groups = [], [], []
        color_idx = 0

        for title, npz_path in TASKS:
            data = np.load(npz_path, allow_pickle=True)
            ep_types = np.asarray([str(e) for e in data["ep_types"]])
            exp_mask = ep_types == "expert_clean"
            hand = data["hand_pos"][exp_mask].astype(np.float64)
            z = data["z_seq"][exp_mask].astype(np.float64)
            stages = data["stages"][exp_mask].astype(np.int64)

            d_arm_step = np.linalg.norm(hand[:, 1:, :] - hand[:, :-1, :], axis=-1)
            d_z_step = np.linalg.norm(z[:, 1:, :] - z[:, :-1, :], axis=-1)
            st_step = stages[:, :-1]
            num_active = int(stages.max())

            for k in range(num_active):
                ak, zk = [], []
                for i in range(len(z)):
                    mk = st_step[i] == k
                    if np.any(mk):
                        ak.append(float(d_arm_step[i, mk].sum()))
                        zk.append(float(d_z_step[i, mk].sum()))
                ak_arr = np.asarray(ak, dtype=np.float64)
                zk_arr = np.asarray(zk, dtype=np.float64)
                pooled_arm_list.append(ak_arr)
                pooled_z_list.append(zk_arr)
                pooled_groups.append((k, ak_arr, zk_arr))
                ax_all.scatter(
                    ak_arr,
                    zk_arr,
                    s=28,
                    alpha=0.82,
                    color=subtask_palette[color_idx % len(subtask_palette)],
                    edgecolors="white",
                    linewidths=0.35,
                    label=f"{title}: {SUBTASK_NAMES[title][k]}" if k < len(SUBTASK_NAMES[title]) else f"{title} S{k}",
                    zorder=3,
                )
                color_idx += 1

        grand_arm = np.concatenate(pooled_arm_list)
        grand_z = np.concatenate(pooled_z_list)
        r_g = pearson_corr(grand_arm, grand_z)
        rho_g = spearman_corr(grand_arm, grand_z)
        c_w_g = compute_within_concordance(pooled_groups)

        slope, intercept = np.polyfit(grand_arm, grand_z, 1)
        xs = np.linspace(float(grand_arm.min()), float(grand_arm.max()), 100)
        ax_all.plot(xs, slope * xs + intercept, color="#222222", linestyle="--", linewidth=1.6, zorder=4)

        ax_all.set_xlabel("Arm Distance Travelled (m)")
        ax_all.set_ylabel(r"Latent Path Length ($L_z$)")
        ax_all.spines["top"].set_visible(False)
        ax_all.spines["right"].set_visible(False)
        ax_all.tick_params(top=False, right=False)
        ax_all.grid(True, linestyle="--", alpha=0.35, zorder=0)
        ax_all.legend(
            loc="upper left",
            fontsize=9.2,
            frameon=True,
            facecolor="white",
            edgecolor="#cccccc",
            framealpha=0.92,
            markerscale=1.1,
        )
        ax_all.text(
            0.96,
            0.05,
            f"$r = {r_g:.3f}$\n$\\rho = {rho_g:.3f}$\n$C_{{\\mathrm{{within}}}} = {c_w_g:.3f}$",
            transform=ax_all.transAxes,
            ha="right",
            va="bottom",
            fontsize=11.5,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.92),
            zorder=5,
        )
        fig_all.tight_layout()
        combined_path = ROOT_DIR / "prm_vis" / "three_tasks_combined_expert_arm_vs_z.png"
        fig_all.savefig(combined_path, dpi=300, bbox_inches="tight")
        plt.close(fig_all)
        print(
            f"ALL 3 TASKS  | n={len(grand_arm):3d} | r={r_g:.3f} | rho={rho_g:.3f} | "
            f"C_within={c_w_g:.3f} -> {combined_path}"
        )


if __name__ == "__main__":
    main()
