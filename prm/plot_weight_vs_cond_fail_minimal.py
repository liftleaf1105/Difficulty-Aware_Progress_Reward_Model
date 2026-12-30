#!/usr/bin/env python3
"""
Compact figure: PRM v1 stage weight vs. conditional failure rate, per stage (RQ3).

  * Tasks: Plate Slide, Door Open, Stick Push (in that order).
  * Blue  = PRM v1 weight w_k (L/D)                      -- sums to 1 within a task
  * Orange= full-episode conditional failure rate h_k, pooled over both noise
            conditions (OU 0.6 + eps 0.5):  h_k = sum fail_at_k / sum reached_k,
            then normalised within the task to sum to 1 so it shares the weight's axis.
  * No figure title, legend or value labels.

Data: prm/analysis_objective_difficulty/direct_failure_100_door3stage.json
Out : prm/analysis_objective_difficulty/weight_vs_cond_fail_minimal.{png,pdf}
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE / "analysis_objective_difficulty" / "direct_failure_100_door3stage.json"
OUT = HERE / "analysis_objective_difficulty" / "weight_vs_cond_fail_minimal"

TASKS = [  # (json key, panel title, stage names)
    ("plate-slide-v2", "Plate Slide", ["Approach", "Push"]),
    ("door-open-v2", "Door Open", ["Lift", "Grasp", "Pull"]),
    ("stick-push-v2", "Stick Push", ["Grasp", "Carry", "Push"]),
]
CONDS = ("full_ou_0.6", "full_eps_0.5")

C_WEIGHT = "#257de0"   # categorical slot 1 (blue)
C_FAIL = "#f47230"     # categorical slot 2 (orange)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(d: dict, task: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    fe = d["full_episode"]
    w = np.array([d["isolated"][f"{task}|{k}|clean"]["w_prm"] for k in range(n)], dtype=float)
    fails = np.array([sum(fe[f"{task}|{c}"]["stages"][k]["fail_at"] for c in CONDS) for k in range(n)], float)
    reach = np.array([sum(fe[f"{task}|{c}"]["stages"][k]["reached"] for c in CONDS) for k in range(n)], float)
    h = np.divide(fails, reach, out=np.zeros_like(fails), where=reach > 0)
    return w / w.sum(), h / h.sum()


def main() -> None:
    d = json.loads(DATA.read_text())
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK2,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    widths = [len(s) for _, _, s in TASKS]
    fig, axes = plt.subplots(1, len(TASKS), figsize=(13, 4.6), sharey=True,
                             gridspec_kw={"width_ratios": widths, "wspace": 0.08})
    bw = 0.36
    for ax, (task, title, stages) in zip(axes, TASKS):
        w, h = load(d, task, len(stages))
        x = np.arange(len(stages))
        ax.bar(x - bw / 2 - 0.01, w, bw, color=C_WEIGHT, zorder=3)
        ax.bar(x + bw / 2 + 0.01, h, bw, color=C_FAIL, zorder=3)
        ax.set_xticks(x, stages)
        ax.tick_params(axis="x", length=0, pad=8)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(-0.6, len(stages) - 0.4)
        ax.set_title(title, fontsize=17, fontweight="bold", color=INK, pad=10)
        ax.grid(axis="y", color=GRID, linewidth=1.0)
        ax.set_axisbelow(True)
        if ax is not axes[0]:
            ax.spines["left"].set_visible(False)
        print(f"{title:11s} weight={np.round(w, 3).tolist()}  cond_fail_share={np.round(h, 3).tolist()}")
    axes[0].set_ylim(0, 1.0)
    axes[0].set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    axes[0].set_ylabel("Share")
    fig.tight_layout()
    for ext in (".png", ".pdf"):
        fig.savefig(OUT.with_suffix(ext), dpi=300, bbox_inches="tight", facecolor="white")
    print(f"saved {OUT.with_suffix('.png')}")


if __name__ == "__main__":
    main()
