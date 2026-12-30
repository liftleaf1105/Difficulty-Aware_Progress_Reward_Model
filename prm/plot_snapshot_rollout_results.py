"""Plot kinematics (p_t, v_t, a_t) and subtask stats (success rate & timesteps mean ± std)
from N directories produced by prm/eval_snapshot_rollouts.py.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_kinematics_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ts, pos, vs, accs = [], [], [], []
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            ts.append(int(row["t"]))
            pos.append([float(row["x"]), float(row["y"]), float(row["z"])])
            vs.append(float(row["v_norm"]))
            accs.append(float(row["a_norm"]))
    return (
        np.asarray(ts, dtype=np.int64),
        np.asarray(pos, dtype=np.float64),
        np.asarray(vs, dtype=np.float64),
        np.asarray(accs, dtype=np.float64),
    )


def load_subtask_stats_csv(path: Path) -> list[dict]:
    rows = []
    with open(path, "r", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({
                "subtask": row["subtask"],
                "sr_mean": float(row["success_rate_mean"]),
                "sr_std": float(np.sqrt(max(0.0, float(row["success_rate_var"])))),
                "ts_mean": float(row["timesteps_mean"]),
                "ts_std": (
                    float(np.sqrt(max(0.0, float(row["timesteps_var"]))))
                    if np.isfinite(float(row["timesteps_var"]))
                    else float("nan")
                ),
            })
    return rows


def find_single_csv(directory: Path, suffix: str) -> Path:
    matches = sorted(directory.glob(f"*{suffix}"))
    if not matches:
        raise FileNotFoundError(f"No *{suffix} found in {directory}")
    return matches[0]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dirs", nargs="+", required=True, help="Directories containing eval_snapshot_rollouts.py CSVs")
    p.add_argument("--labels", nargs="+", default=None, help="Optional legend labels matching --dirs")
    p.add_argument("--out-dir", type=str, default="prm_vis", help="Directory to save output PNGs (default: prm_vis)")
    p.add_argument("--dpi", type=int, default=160)
    p.add_argument("--no-show", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    dir_paths = [Path(d) for d in args.dirs]
    if args.labels is not None:
        if len(args.labels) != len(dir_paths):
            raise ValueError(f"Expected {len(dir_paths)} --labels, got {len(args.labels)}")
        labels = args.labels
    else:
        labels = [d.name for d in dir_paths]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Kinematics curves (3D position norm/coords, ||v_t||, ||a_t||)
    fig1, axes1 = plt.subplots(3, 1, figsize=(10, 8), sharex=True, dpi=args.dpi)
    kin_titles = [
        ("3D Hand Position ($x, y, z$)", "Position (m)"),
        ("Speed ($\\|v_t\\|_2 = \\|p_t - p_{t-1}\\|_2$)", "$\\|v_t\\|_2$"),
        ("Acceleration ($\\|a_t\\|_2 = \\|v_t - v_{t-1}\\|_2$)", "$\\|a_t\\|_2$"),
    ]
    for d, label in zip(dir_paths, labels):
        kin_csv = find_single_csv(d, "_best_rollout_kinematics.csv")
        t, pos, v_norm, a_norm = load_kinematics_csv(kin_csv)
        axes1[0].plot(t, pos[:, 0], linewidth=1.6, label=f"{label} x")
        axes1[0].plot(t, pos[:, 1], linewidth=1.6, linestyle="--", label=f"{label} y")
        axes1[0].plot(t, pos[:, 2], linewidth=1.6, linestyle=":", label=f"{label} z")
        axes1[1].plot(t, v_norm, linewidth=1.8, label=label)
        axes1[2].plot(t, a_norm, linewidth=1.8, label=label)

    for ax, (sub_title, ylabel) in zip(axes1, kin_titles):
        ax.set_title(sub_title, fontsize=11, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.axhline(0.0, color="black", linewidth=0.8, alpha=0.35)
        ax.legend(loc="best", fontsize=9, frameon=True)
    axes1[2].set_xlabel("Timestep ($t$)", fontsize=10)
    fig1.suptitle("Best Rollout Kinematics Comparison", fontsize=13, fontweight="bold")
    fig1.tight_layout(rect=[0, 0, 1, 0.96])
    kin_out = out_dir / "kinematics_comparison.png"
    fig1.savefig(kin_out, dpi=args.dpi)
    print(f"Saved kinematics plot -> {kin_out}")

    # 2 & 3. Subtask success rate & timesteps (mean ± std)
    all_stats = [load_subtask_stats_csv(find_single_csv(d, "_subtask_stats.csv")) for d in dir_paths]
    subtasks = [r["subtask"] for r in all_stats[0]]
    x = np.arange(len(subtasks))
    n_dirs = len(dir_paths)
    width = 0.8 / max(1, n_dirs)

    fig2, (ax_sr, ax_ts) = plt.subplots(2, 1, figsize=(10, 7.5), sharex=True, dpi=args.dpi)
    for idx, (rows, label) in enumerate(zip(all_stats, labels)):
        offset = (idx - (n_dirs - 1) / 2.0) * width
        sr_m = [r["sr_mean"] for r in rows]
        sr_s = [r["sr_std"] for r in rows]
        ts_m = [r["ts_mean"] for r in rows]
        ts_s = [r["ts_std"] for r in rows]
        ax_sr.bar(x + offset, sr_m, width, yerr=sr_s, capsize=4, label=label, alpha=0.88)
        ax_ts.bar(x + offset, ts_m, width, yerr=ts_s, capsize=4, label=label, alpha=0.88)

    ax_sr.set_title("Subtask Success Rate (mean ± std)", fontsize=11, fontweight="bold")
    ax_sr.set_ylabel("Success Rate", fontsize=10)
    ax_sr.set_ylim(0.0, 1.15)
    ax_sr.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax_sr.legend(loc="best", fontsize=9, frameon=True)

    ax_ts.set_title("Subtask Timesteps Needed (mean ± std)", fontsize=11, fontweight="bold")
    ax_ts.set_ylabel("Timesteps", fontsize=10)
    ax_ts.set_xticks(x)
    ax_ts.set_xticklabels(subtasks, fontsize=10)
    ax_ts.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig2.suptitle("Subtask Performance Comparison", fontsize=13, fontweight="bold")
    fig2.tight_layout(rect=[0, 0, 1, 0.96])
    stats_out = out_dir / "subtask_stats_comparison.png"
    fig2.savefig(stats_out, dpi=args.dpi)
    print(f"Saved subtask stats plot -> {stats_out}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
