#!/usr/bin/env python3
"""
Compact figure (RQ3), two separate horizontal bar charts side by side:

  left  : conditional failure rate h_k (%), full episode, pooled over both noise
          conditions (OU 0.6 + eps 0.5): h_k = sum fail_at_k / sum reached_k
  right : PRM v1 stage weight w_k (L/D), sums to 1 within a task

Rows grouped by task (Plate Slide, Door Open, Stick Push). English only; the only
text is the two panel titles, task / stage names and one short value per bar.

Data: prm/analysis_objective_difficulty/direct_failure_100_door3stage.json
Out : prm/analysis_objective_difficulty/weight_vs_cond_fail_split.{png,pdf}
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
OUT = HERE / "analysis_objective_difficulty" / "weight_vs_cond_fail_split"

TASKS = [  # (json key, display name, stage names)
    ("plate-slide-v2", "Plate Slide", ["Approach", "Push"]),
    ("door-open-v2", "Door Open", ["Lift", "Grasp", "Pull"]),
    ("stick-push-v2", "Stick Push", ["Grasp", "Carry", "Push"]),
]
CONDS = ("full_ou_0.6", "full_eps_0.5")

C_FAIL = "#f47230"     # categorical slot 2 (orange)
C_WEIGHT = "#257de0"   # categorical slot 1 (blue)
INK, INK2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#f4f4f4"


def load(d: dict, task: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    fe = d["full_episode"]
    w = np.array([d["isolated"][f"{task}|{k}|clean"]["w_prm"] for k in range(n)], dtype=float)
    fails = np.array([sum(fe[f"{task}|{c}"]["stages"][k]["fail_at"] for c in CONDS) for k in range(n)], float)
    reach = np.array([sum(fe[f"{task}|{c}"]["stages"][k]["reached"] for c in CONDS) for k in range(n)], float)
    h = np.divide(fails, reach, out=np.zeros_like(fails), where=reach > 0) * 100.0
    return h, w / w.sum()


def pct(v: float) -> str:
    """Whole percent, but keep one decimal for small non-zero values (0.5% must not read as 0%)."""
    return f"{v:.1f}%" if 0 < v < 1 else f"{v:.0f}%"


def main() -> None:
    d = json.loads(DATA.read_text())
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 15,
        "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
    })

    # y layout: stages top-to-bottom, a gap between task groups
    ys, stage_lbls, groups, fail, weight = [], [], [], [], []
    y, gap = 0.0, 0.9
    for task, name, stages in TASKS:
        h, w = load(d, task, len(stages))
        y0 = y
        for k, s in enumerate(stages):
            ys.append(y); stage_lbls.append(s); fail.append(h[k]); weight.append(w[k])
            y += 1.0
        groups.append((name, y0, y - 1.0))
        y += gap
        print(f"{name:11s} cond_fail%={np.round(h, 1).tolist()}  w_v1={np.round(w, 3).tolist()}")
    ys = np.array(ys)

    fig, (axF, axW) = plt.subplots(1, 2, figsize=(13, 6.4), sharey=True,
                                   gridspec_kw={"wspace": 0.12})
    bh = 0.62
    panels = [
        (axF, fail, C_FAIL, "Conditional Failure Rate", (0, 100), [0, 25, 50, 75, 100], pct),
        (axW, weight, C_WEIGHT, "PRM Weight", (0, 0.6), [0, 0.2, 0.4, 0.6], lambda v: f"{v:.2f}"),
    ]
    for ax, vals, col, title, xlim, xt, fmt in panels:
        for i, (_, a, b) in enumerate(groups):
            if i % 2 == 0:
                ax.axhspan(a - 0.5, b + 0.5, color=BAND, zorder=0, lw=0)
        ax.barh(ys, vals, height=bh, color=col, zorder=3)
        span = xlim[1] - xlim[0]
        for yy, v in zip(ys, vals):
            ax.text(v + span * 0.015, yy, fmt(v), va="center", ha="left", fontsize=13, color=INK, zorder=4)
        ax.set_xlim(*xlim)
        ax.set_xticks(xt, [fmt(t) if ax is axF else f"{t:g}" for t in xt])
        ax.grid(axis="x", color=GRID, linewidth=1.0)
        ax.set_axisbelow(True)
        ax.tick_params(axis="both", length=0)
        ax.tick_params(axis="x", labelsize=12)
        ax.spines["left"].set_color(INK2)
        ax.set_title(title, fontsize=18, fontweight="bold", color=INK, loc="left", pad=14)

    axF.set_yticks(ys, stage_lbls)
    axF.set_ylim(ys.max() + 0.6, ys.min() - 0.6)   # first task on top
    for name, a, b in groups:
        axF.text(-0.30, (a + b) / 2, name, transform=axF.get_yaxis_transform(), ha="right", va="center",
                 fontsize=16, fontweight="bold", color=INK)
    axW.tick_params(axis="y", labelleft=False)

    fig.subplots_adjust(left=0.24, right=0.97, top=0.9, bottom=0.07)
    for ext in (".png", ".pdf"):
        fig.savefig(OUT.with_suffix(ext), dpi=300, bbox_inches="tight", facecolor="white")
    print(f"saved {OUT.with_suffix('.png')}")


if __name__ == "__main__":
    main()
