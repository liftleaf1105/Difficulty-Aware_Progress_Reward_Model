#!/usr/bin/env python3
"""Plot the downstream RL learning curves from the retained evaluation logs (paper Figures 5 and 8).

Reads reports/results_table/runs/<run_id>/eval.csv (success rate every 10k frames, 10 episodes per evaluation)
and writes:
  assets/learning_curves.png      TimeRewarder, prm_unif and prm_diff on the three tasks
                                   (mean +- sample std over seeds 100/200/300, shading clipped to [0, 1])
  assets/sparse_only_per_seed.png  Sparse-only (alpha_scale = 0) per seed, with the mean prm_diff curve

    python reports/rq4/make_figures.py [--out_dir assets]
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "reports" / "results_table" / "runs"
TASKS = [("stick-push", "stick-push-v2"), ("plate-slide", "plate-slide-v2"), ("door-open", "door-open-v2")]
SEEDS = (100, 200, 300)
METHODS = [("timerewarder", "TimeRewarder", "#0072B2"), ("prm_unif", "prm_unif", "#E69F00"),
           ("prm_diff", "prm_diff", "#009E73")]
SPARSE_COLOR = "#6E6E6E"
SEED_STYLES = {100: "-", 200: "--", 300: ":"}


def curve(run_id: str) -> tuple[np.ndarray, np.ndarray]:
    with open(RUNS / run_id / "eval.csv", newline="") as f:
        rows = sorted((int(float(r["frame"])), float(r["success_percentage"])) for r in csv.DictReader(f))
    rows = [r for r in rows if r[0] <= 250_000]
    return np.array([r[0] for r in rows]), np.array([r[1] for r in rows])


def seed_curves(task: str, method: str) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = zip(*(curve(f"{task}_{method}_s{s}") for s in SEEDS))
    for x in xs[1:]:
        assert np.array_equal(x, xs[0]), f"{task} {method}: evaluation frames differ between seeds"
    return xs[0], np.stack(ys)


def style(ax, title: str):
    ax.set_title(title, fontsize=11)
    ax.set_xlim(0, 250_000)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks([0, 50_000, 100_000, 150_000, 200_000, 250_000])
    ax.set_xticklabels(["0", "50", "100", "150", "200", "250"])
    ax.set_xlabel("Env. frames (k)")
    ax.grid(True, color="#E5E5E5", linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def learning_curves(out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (task, title) in zip(axes, TASKS):
        for method, label, color in METHODS:
            x, y = seed_curves(task, method)
            m, sd = y.mean(0), y.std(0, ddof=1)
            ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=color, alpha=0.15, linewidth=0)
            ax.plot(x, m, color=color, linewidth=2, label=label)
        style(ax, title)
    axes[0].set_ylabel("Success rate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def sparse_only(out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for ax, (task, title) in zip(axes, TASKS):
        x, y = seed_curves(task, "prm_diff")
        ax.plot(x, y.mean(0), color="#009E73", linewidth=2, label="prm_diff (mean of 3 seeds)")
        for s in SEEDS:
            xs, ys = curve(f"{task}_sparse_only_s{s}")
            ax.plot(xs, ys, color=SPARSE_COLOR, linewidth=1.6, linestyle=SEED_STYLES[s], label=f"Sparse-only, seed {s}")
        style(ax, title)
    axes[0].set_ylabel("Success rate")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out_dir", type=Path, default=ROOT / "assets")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    learning_curves(a.out_dir / "learning_curves.png")
    sparse_only(a.out_dir / "sparse_only_per_seed.png")
    print(f"wrote {a.out_dir / 'learning_curves.png'} and {a.out_dir / 'sparse_only_per_seed.png'}")


if __name__ == "__main__":
    main()
