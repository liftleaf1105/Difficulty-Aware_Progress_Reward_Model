"""Figure for prm/eval_objective_difficulty.py -> objective_difficulty_report.{png,pdf}.

Colour roles (validated with the dataviz palette validator, light surface):
  stage identity (Panel A)   S0 #257de0, S1 #f47230, S2 #00b894           (reference slots 1-3, all-pairs safe)
  measure identity (Panel B) PRM w_k #6a4ce2, expert steps #ee7fac,
                             Action-OU failure #008a17, Obs-bias failure #ec4647   (adjacent CVD dE >= 8.3)
  Panel C points are neutral ink; task = marker shape; every point is direct-labelled.
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib
import matplotlib.transforms
import matplotlib.text

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
STAGE_C = ["#257de0", "#f47230", "#00b894"]
MEAS = [("share_w", "PRM $w_k$", "#6a4ce2"), ("share_T", "Expert steps $T_k$", "#ee7fac"),
        ("share_ou", "Action-OU failure", "#008a17"), ("share_obs", "Obs-bias failure", "#ec4647")]
MARK = {"plate-slide-v2": "o", "door-open-v2": "s", "stick-push-v2": "^", "basketball-v3": "D"}
SHORT = {"plate-slide-v2": "plate-slide", "door-open-v2": "door-open",
         "stick-push-v2": "stick-push", "basketball-v3": "basketball"}
HIGHLIGHT = ("stick-push-v2", 2)
MODE_TITLE = {"ou_pos": "Action OU noise on a[:3] ($\\rho$=0.8)", "obs": "Obs bias on object coords"}
MODE_X = {"ou_pos": "OU $\\sigma$ (action units)", "obs": "$\\sigma_{pos}$ (m)"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def _grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _panel_letter(fig, ax, letter, text):
    bb = ax.get_position()
    fig.text(bb.x0 - 0.035, bb.y1 + 0.022, letter, fontsize=14, fontweight="bold", color=INK, va="bottom")
    fig.text(bb.x0 - 0.012, bb.y1 + 0.024, text, fontsize=10.5, color=INK, va="bottom")


def _logistic(s, s50, beta):
    return 1.0 / (1.0 + np.exp(beta * (s - s50)))


def _fmt_p(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}" if p < 0.1 else f"p={p:.2f}"


def _stage_curve(ax, c, k, mode_is_act, faint=False, label=True):
    s = np.asarray(c["sigma"], float)
    p = np.asarray(c["pass"], float)
    col = STAGE_C[k]
    if faint:
        ax.plot(s, p, color=col, linewidth=1.1, linestyle=(0, (1.5, 1.5)), alpha=0.75, zorder=2,
                label=f"S{k} held-object bias" if label else None)
        return
    ax.fill_between(s, c["ci_lo"], c["ci_hi"], color=col, alpha=0.14, linewidth=0)
    line, = ax.plot(s, p, color=col, linewidth=2.0, marker="o", markersize=4.5,
                    markeredgecolor="white", markeredgewidth=1.0, zorder=3)
    ss = np.linspace(0, s.max(), 200)
    ax.plot(ss, _logistic(ss, c["sigma50"], c["beta"]), color=col, linewidth=0.9,
            linestyle=(0, (3, 2)), alpha=0.9, zorder=2)
    if not c["censored"] and c["sigma50"] <= s.max():
        ax.plot([c["sigma50"]] * 2, [0, 0.5], color=col, linewidth=0.9, linestyle=":")
        ax.plot(c["sigma50"], 0.5, marker="D", markersize=5, color=col,
                markeredgecolor="white", markeredgewidth=1.0, zorder=4)
        lab = f"S{k} $\\sigma_{{50}}$={c['sigma50']:.2f}" if mode_is_act else \
            f"S{k} $\\sigma_{{50}}$={c['sigma50'] * 100:.1f}cm"
    else:
        lab = f"S{k} $\\sigma_{{50}}$>{s.max():g}" + ("" if mode_is_act else "m")
    if label:
        line.set_label(lab)


def _style_A(ax, xlabel, title, bold):
    ax.axhline(0.5, color=INK2, linewidth=0.6, linestyle=(0, (1, 2)), zorder=1)
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", color=INK, fontweight="bold" if bold else "normal")
    _grid(ax, "both")
    ax.legend(loc="lower left", fontsize=7.2, handlelength=1.6, borderaxespad=0.3,
              facecolor="white", framealpha=0.85, frameon=True, edgecolor="none")


def make_report(results: dict, out_dir: Path):
    rows, curves, corr = results["rows"], results["curves"], results["correlations"]
    sc = corr["simplex_corrected"]
    tasks = list(dict.fromkeys(r["task"] for r in rows))
    nt = len(tasks)

    fig = plt.figure(figsize=(4.1 * nt, 21.5))
    outer = GridSpec(5, 1, figure=fig, height_ratios=[1, 1, 1, 1.05, 1.3], hspace=0.66,
                     left=0.06, right=0.985, top=0.96, bottom=0.04)

    # ---------------- Panel A: degradation curves ----------------
    axA = {}
    for ri, mode in enumerate(("ou_pos", "obs")):
        sub = GridSpecFromSubplotSpec(1, nt, subplot_spec=outer[ri], wspace=0.28)
        for ci, task in enumerate(tasks):
            ax = fig.add_subplot(sub[0, ci])
            axA[(ri, ci)] = ax
            for r in [r for r in rows if r["task"] == task]:
                _stage_curve(ax, curves[f"{task}|{r['stage']}|{mode}"], r["stage"], mode == "ou_pos")
            ax.set_xlim(0, max(curves[f"{task}|0|{mode}"]["sigma"]))
            if ci == 0:
                ax.set_ylabel(f"Stage pass rate\n{MODE_TITLE[mode]}")
            _style_A(ax, MODE_X[mode], SHORT[task] + (" — bias on manipulated object(s)" if mode == "obs" else ""),
                     ri == 0)
    _panel_letter(fig, axA[(0, 0)], "A", "Per-stage pass rate under perturbation "
                  "(lines: observed, shaded: 95% Wilson CI, dashed: logistic fit, ◆: $\\sigma_{50}$)")

    # controls row: target-only obs bias (held object untouched); faint = held-object bias for comparison
    ctrl_panels = [("stick-push-v2", "obs_target", "stick-push — kettle only"),
                   ("stick-push-v2", "obs_goal", "stick-push — goal only (null: never read)"),
                   ("basketball-v3", "obs_target", "basketball — hoop only (S1: never read)")]
    subA3 = GridSpecFromSubplotSpec(1, nt, subplot_spec=outer[2], wspace=0.28)
    for ci, (task, cmode, title) in enumerate(ctrl_panels):
        ax = fig.add_subplot(subA3[0, ci])
        ks = [r["stage"] for r in rows if r["task"] == task and f"{task}|{r['stage']}|{cmode}" in curves]
        for k in ks:
            _stage_curve(ax, curves[f"{task}|{k}|obs"], k, False, faint=True)
            _stage_curve(ax, curves[f"{task}|{k}|{cmode}"], k, False)
        ax.set_xlim(0, max(SIGMAS_OBS_DEFAULT))
        if ci == 0:
            ax.set_ylabel("Stage pass rate\nControl: held object untouched")
        _style_A(ax, MODE_X["obs"], title, False)
    axN = fig.add_subplot(subA3[0, 3])
    axN.axis("off")
    axN.text(-0.05, 1.02, _diag_note(out_dir), va="top", ha="left", fontsize=7.4, color=INK,
             transform=axN.transAxes, linespacing=1.5)

    # ---------------- Panel B: normalised stage shares ----------------
    subB = GridSpecFromSubplotSpec(1, nt, subplot_spec=outer[3], wspace=0.28)
    width = 0.19
    axB0 = None
    for ci, task in enumerate(tasks):
        ax = fig.add_subplot(subB[0, ci])
        axB0 = axB0 or ax
        stages = [r for r in rows if r["task"] == task]
        x = np.arange(len(stages))
        for mi, (key, _, col) in enumerate(MEAS):
            ax.bar(x + (mi - 1.5) * (width + 0.02), [r[key] for r in stages], width=width, color=col,
                   edgecolor="white", linewidth=1.0, zorder=3)
        ax.set_xticks(x)
        ax.set_xticklabels([f"S{r['stage']}\n" + _wrap(r["instruction"], 18) for r in stages], fontsize=7.3)
        ax.set_ylim(0, 1.0)
        if ci == 0:
            ax.set_ylabel("Share of the task total\n(stages sum to 1)")
        ax.set_title(SHORT[task], loc="left", color=INK, fontweight="bold")
        ax.axhline(1.0 / len(stages), color=INK2, linewidth=0.7, linestyle=(0, (2, 2)), zorder=2)
        _grid(ax, "y")
    handles = [Patch(facecolor=c, label=l) for _, l, c in MEAS] + \
              [Line2D([0], [0], color=INK2, linestyle=(0, (2, 2)), label="uniform 1/K")]
    axB0.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=1, fontsize=7.5,
                handlelength=1.2, borderaxespad=0.2)
    _panel_letter(fig, axB0, "B", "Normalised per-stage share: PRM weight vs expert time vs objective failure "
                  "(Failure AUC, normalised within task)")

    # ---------------- Panel C: simplex-corrected ratios K*share ----------------
    subC = GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[4], wspace=0.30)
    specs = [("r_obs", "share_obs", "Obs bias (held object)", "$K\\cdot$ failure share — Obs bias"),
             ("r_ou", "share_ou", "Action OU a[:3]", "$K\\cdot$ failure share — Action OU"),
             ("r_T", "share_T", "Expert time", "$K\\cdot$ expert-step share $T_k$")]
    axC0, labels = None, []
    for ci, (yk, sk, name, yl) in enumerate(specs):
        ax = fig.add_subplot(subC[0, ci])
        axC0 = axC0 or ax
        xs, ys = [r["r_w"] for r in rows], [r[yk] for r in rows]
        xlo, xhi = min(min(xs), 1.0) - 0.12, max(max(xs), 1.0) + 0.22
        ylo, yhi = min(min(ys), 1.0) - 0.12, max(max(ys), 1.0) + 0.12
        yhi += (yhi - ylo) * 0.30                     # head-room for the stats box
        ax.plot([-1, 5], [-1, 5], color=GRID, linewidth=1.0, zorder=1, label="y = x")
        ax.axvline(1.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.axhline(1.0, color=INK2, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        for r in rows:
            hi = (r["task"], r["stage"]) == HIGHLIGHT
            ax.scatter(r["r_w"], r[yk], marker=MARK[r["task"]], s=95 if hi else 62,
                       facecolor=STAGE_C[2] if hi else "#4a4a4a", edgecolor="white", linewidth=1.5, zorder=4)
            if hi:
                ax.scatter(r["r_w"], r[yk], marker=MARK[r["task"]], s=230, facecolor="none",
                           edgecolor=STAGE_C[2], linewidth=1.4, zorder=3)
            labels.append((ax, r["r_w"], r[yk], r["label"], hi))
        c = sc[f"r_w__{yk}"]
        cc = sc[f"concordance_w__{sk}"]
        lines = [f"Spearman $\\rho$ = {c['spearman']:+.2f} ({_fmt_p(c['p'])})"]
        if "partial_rT" in c:
            lines.append(f"partial $\\rho$ | $K\\cdot T$ = {c['partial_rT']:+.2f} ({_fmt_p(c['partial_p'])})")
        lines.append(f"within-task concordance {cc['concordant']}/{cc['concordant'] + cc['discordant']} "
                     f"(exact perm. {_fmt_p(cc['perm_p'])})")
        ax.text(0.02, 0.98, "\n".join(lines), transform=ax.transAxes, va="top", ha="left", fontsize=7.6, color=INK,
                bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=GRID, linewidth=0.8), zorder=6)
        ax.set_xlabel("$K\\cdot w_k$  (PRM weight relative to uniform)")
        ax.set_ylabel(yl)
        ax.set_xlim(xlo, xhi)
        ax.set_ylim(ylo, yhi)
        _grid(ax, "both")
    th = [Line2D([0], [0], marker=MARK[t], linestyle="none", markerfacecolor="#4a4a4a", markeredgecolor="white",
                 markersize=7.5, label=SHORT[t]) for t in tasks]
    th.append(Line2D([0], [0], marker="^", linestyle="none", markerfacecolor=STAGE_C[2], markeredgecolor="white",
                     markersize=8.5, label="stick-push S2 (highlight)"))
    th.append(Line2D([0], [0], color=INK2, linestyle=(0, (3, 3)), label="1.0 = uniform"))
    fig.legend(handles=th, loc="upper right", bbox_to_anchor=(0.985, axC0.get_position().y1 + 0.026), ncol=len(th),
               fontsize=7.8, handletextpad=0.3, columnspacing=1.2)
    _place_labels(fig, labels)
    _panel_letter(fig, axC0, "C", "Simplex-corrected agreement: $K\\cdot w_k$ vs $K\\cdot$share "
                  "(removes the 1/K offset between 2- and 3-stage tasks)")

    cfg = results["config"]
    fig.text(0.06, 0.010, f"Perturbed oracle: scripted MetaWorld experts, stage-start isolation, N={cfg['n_seeds']} "
             f"task variations per (task, stage, noise); budget {cfg['budget']}; Failure AUC = "
             f"(1/σ_max)∫(1−pass)dσ. CPU only, no learned model involved in the objective measures.",
             fontsize=7.2, color=INK2)

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"objective_difficulty_report.{ext}", dpi=300)
    plt.close(fig)
    print(f"[plot] saved {out_dir / 'objective_difficulty_report.png'} (+ .pdf)")


SIGMAS_OBS_DEFAULT = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]


def _diag_note(out_dir: Path) -> str:
    import json
    f = out_dir / "diagnose_obs_bias.json"
    if not f.exists():
        return ""
    D = json.loads(f.read_text())
    out = ["Why held-object bias fails (diagnose_obs_bias.py):"]
    for key, v in D.items():
        a = v["aggregate"]
        t, st, sg = key.split("|")
        out.append(f"• {SHORT.get(t, t)} {st} @ {float(sg.split('=')[1]) * 100:.0f} cm: pass {a['pass']:.2f}\n"
                   f"   {a['n_fail']} failures: {a['fail_with_bias_induced_open']} bias-induced gripper open,\n"
                   f"   {a['fail_with_drop']} dropped the object")
    out.append("→ the scripted grip rules (basketball: |xy|>4 cm opens;\n   stick-push: |xy|>2 cm opens) "
               "turn a perception offset\n   into a release: a policy artefact, not task difficulty.")
    big = [v["aggregate"] for k, v in D.items() if k.startswith("stick-push") and not k.endswith("0.03")]
    if big and all(a.get("succ_dx_pos") is not None for a in big):
        sp = np.mean([a["succ_dx_pos"] for a in big]) * 100
        fp = np.mean([a["fail_dx_pos"] for a in big]) * 100
        out.append(f"• stick-push S2 rebound at 5–8 cm: δx>0 in {sp:.0f}% of successes\n   vs {fp:.0f}% of failures "
                   "(a lucky shove along the push),\n   so pass depends on the sign of δx, not its size.")
    return "\n".join(out)


def _wrap(s: str, n: int) -> str:
    words, lines, cur = s.split(), [], ""
    for w in words:
        if len(cur) + len(w) + (1 if cur else 0) > n:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}" if cur else w
    if cur:
        lines.append(cur)
    return "\n".join(lines[:3])


def _place_labels(fig, labels):
    """Greedy label placement: try 8 offsets per point, keep the first that overlaps no placed label/point."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    cands = []
    for rad in (6, 16, 28, 40):
        for dx, dy, ha, va in ((1, .6, "left", "bottom"), (1, -.6, "left", "top"), (-1, .6, "right", "bottom"),
                               (-1, -.6, "right", "top"), (0, 1, "center", "bottom"), (0, -1, "center", "top"),
                               (1, 0, "left", "center"), (-1, 0, "right", "center")):
            cands.append((dx * rad, dy * rad, ha, va))
    by_ax = {}
    for ax, x, y, text, hi in labels:
        by_ax.setdefault(ax, []).append((x, y, text, hi))
    for ax, items in by_ax.items():
        pts = [ax.transData.transform((x, y)) for x, y, _, _ in items]
        point_boxes = [matplotlib.transforms.Bbox.from_extents(px - 6, py - 6, px + 6, py + 6) for px, py in pts]
        placed = []
        axbox = ax.get_window_extent(r)
        for (x, y, text, hi), (px, py) in zip(items, pts):
            best = None
            for dx, dy, ha, va in cands:
                far = abs(dx) > 8 or abs(dy) > 8
                t = ax.annotate(text, xy=(x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                                fontsize=7.4, color=INK, fontweight="bold" if hi else "normal", zorder=5,
                                arrowprops=dict(arrowstyle="-", color=INK2, linewidth=0.6, shrinkA=1, shrinkB=4)
                                if far else None)
                t.update_positions(r)
                bb = matplotlib.text.Text.get_window_extent(t, r).expanded(1.04, 1.15)   # text only, no leader
                clash = any(bb.overlaps(b) for b in placed) or \
                    any(bb.overlaps(b) for i, b in enumerate(point_boxes) if not np.allclose(pts[i], (px, py))) or \
                    not (axbox.x0 <= bb.x0 and bb.x1 <= axbox.x1 and axbox.y0 <= bb.y0 and bb.y1 <= axbox.y1)
                if not clash:
                    best = t
                    break
                t.remove()
            if best is None:   # fall back to the default offset
                best = ax.annotate(text, xy=(x, y), xytext=(6, 4), textcoords="offset points", fontsize=7.4,
                                   color=INK, fontweight="bold" if hi else "normal", zorder=5)
            placed.append(matplotlib.text.Text.get_window_extent(best, r))
