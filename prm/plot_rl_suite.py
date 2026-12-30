#!/usr/bin/env python3
"""Live tables + figures for the RL suite (scripts/run_rl_suite.sh).

Reads ${EXP_ROOT}/<task>/<method>/seed_<seed>/{eval.csv, eval_stages.csv, train_proxy.csv}
and tolerates missing / still-running runs. Writes ${EXP_ROOT}/reports/:
  summary_table.{csv,md,tex}
  fig1_success_vs_steps.png         1x3: eval success, mean +/- std over seeds
  fig2_stage_success_vs_steps.png   task x method: GT stage-reached rate S1..Done vs frames
  fig3_stage_funnel.png             stage-reached and conditional pass rates at 3 checkpoints
  fig4_reward_vs_success.png        proxy return / eval env reward / GT success, per task
  fig5_per_seed_curves.png          task x method: one line per seed

Usage: python prm/plot_rl_suite.py [--exp_root runs] [--num_frames 250000]
"""
from __future__ import annotations

import argparse
import math
import re
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
TASKS = ["plate_slide", "door_open", "stick_push"]
TASK_LABEL = {"plate_slide": "plate-slide-v2", "door_open": "door-open-v2", "stick_push": "stick-push-v2"}
METHODS = ["prm_diff", "prm_unif", "timerewarder"]
METHOD_LABEL = {"prm_diff": "PRM (difficulty)", "prm_unif": "PRM (uniform)", "timerewarder": "TimeRewarder"}
# Fixed categorical order (blue, orange, aqua): color follows the method in every figure.
METHOD_COLOR = {"prm_diff": "#257de0", "prm_unif": "#f47230", "timerewarder": "#00b894"}
SEED_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#6a4ce2"]
# Ordinal stage lines: one hue (blue ramp), light -> dark; Done is the darkest.
STAGE_RAMP = ["#84b9f3", "#519ced", "#2370cd", "#0f4a96", "#0e3d7e"]
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 150, "font.size": 9, "axes.titlesize": 10,
    "axes.edgecolor": "#999999", "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.labelcolor": "#191919",
    "legend.frameon": False, "lines.linewidth": 2.0,
})


# ----------------------------------------------------------------------------------- loading
def _read_csv(p: Path) -> pd.DataFrame | None:
    if not p.exists() or p.stat().st_size == 0:
        return None
    try:
        df = pd.read_csv(p)
    except Exception:
        return None
    if "frame" not in df.columns or df.empty:
        return None
    return df.drop_duplicates("frame", keep="last").sort_values("frame").reset_index(drop=True)


def load_runs(exp_root: Path):
    runs = []  # dicts: task, method, seed, eval, stages, proxy, dir
    for d in sorted(exp_root.glob("*/*/seed_*")):
        if not d.is_dir() or ".stale_" in d.name:
            continue
        m = re.fullmatch(r"seed_(\d+)", d.name)
        if not m:
            continue
        task, method = d.parent.parent.name, d.parent.name
        ev = _read_csv(d / "eval.csv")
        if ev is None:
            continue
        runs.append(dict(task=task, method=method, seed=int(m.group(1)), dir=d, eval=ev,
                         stages=_read_csv(d / "eval_stages.csv"), proxy=_read_csv(d / "train_proxy.csv")))
    return runs


def select(runs, task, method):
    return sorted([r for r in runs if r["task"] == task and r["method"] == method], key=lambda r: r["seed"])


def present(runs, universe, key):
    extra = sorted({r[key] for r in runs} - set(universe))
    return [x for x in universe if any(r[key] == x for r in runs)] + extra


# ----------------------------------------------------------------------------------- metrics
def sr_series(r):
    ev = r["eval"]
    return ev["frame"].to_numpy(float), ev["success_percentage"].to_numpy(float)


def first_hit(frames, sr, thr):
    idx = np.nonzero(sr >= thr)[0]
    return float(frames[idx[0]]) if idx.size else math.nan


def norm_auc(frames, sr):
    if len(frames) < 2 or frames[-1] <= frames[0]:
        return float(sr[0]) if len(sr) else math.nan
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(sr, frames) / (frames[-1] - frames[0]))


def stage_cols(df):
    if df is None:
        return []
    return sorted([c for c in df.columns if re.fullmatch(r"stage\d+_sr", c)], key=lambda c: int(c[5:-3]))


def mean_std(xs):
    xs = np.asarray([x for x in xs if x is not None and not math.isnan(x)], dtype=float)
    if xs.size == 0:
        return math.nan, math.nan, 0
    return float(xs.mean()), float(xs.std(ddof=0)), int(xs.size)


def summarize(runs, num_frames):
    rows = []
    for task in present(runs, TASKS, "task"):
        for method in present(runs, METHODS, "method"):
            rs = select(runs, task, method)
            if not rs:
                continue
            fin, best, auc, f50, f80, last = [], [], [], [], [], []
            n_stage = 0
            stage_final = {}
            for r in rs:
                fr, sr = sr_series(r)
                fin.append(float(np.mean(sr[-3:])))
                best.append(float(sr.max()))
                auc.append(norm_auc(fr, sr))
                f50.append(first_hit(fr, sr, 0.5))
                f80.append(first_hit(fr, sr, 0.8))
                last.append(fr[-1])
                st = r["stages"]
                for c in stage_cols(st):
                    stage_final.setdefault(c, []).append(float(st[c].to_numpy(float)[-3:].mean()))
                    n_stage = max(n_stage, len(stage_cols(st)))
            fm, fs, n = mean_std(fin)
            bm, bs, _ = mean_std(best)
            am, as_, _ = mean_std(auc)
            m50, _, k50 = mean_std(f50)
            m80, _, k80 = mean_std(f80)
            row = dict(task=task, method=method, n_seeds=len(rs),
                       n_complete=int(sum(f >= num_frames for f in last)),
                       latest_frame_min=int(min(last)), latest_frame_max=int(max(last)),
                       final_sr_mean=fm, final_sr_std=fs, best_sr_mean=bm, best_sr_std=bs,
                       auc_mean=am, auc_std=as_,
                       frames_to_50_mean=m50, reached_50=f"{k50}/{len(rs)}",
                       frames_to_80_mean=m80, reached_80=f"{k80}/{len(rs)}", num_stages=n_stage)
            for c, vals in stage_final.items():
                row[f"final_{c}"] = float(np.mean(vals))
            rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------- tables
def _pm(m, s, pct=True):
    if m is None or (isinstance(m, float) and math.isnan(m)):
        return "--"
    k = 100.0 if pct else 1.0
    return f"{m * k:.1f} ± {s * k:.1f}" if s == s else f"{m * k:.1f}"


def _frames(v, reached):
    if v != v:
        return f"-- ({reached})"
    return f"{v / 1000:.0f}k ({reached})"


def _stage_str(row):
    n = int(row.get("num_stages", 0) or 0)
    parts = []
    for k in range(1, n):
        v = row.get(f"final_stage{k}_sr", math.nan)
        lab = "Done" if k == n - 1 else f"S{k}"
        parts.append(f"{lab} {v * 100:.0f}" if v == v else f"{lab} --")
    return " / ".join(parts) if parts else "--"


def pretty_table(df):
    out = []
    for _, r in df.iterrows():
        out.append({
            "Task": TASK_LABEL.get(r.task, r.task), "Method": METHOD_LABEL.get(r.method, r.method),
            "Seeds (done)": f"{r.n_seeds} ({r.n_complete})",
            "Frames": f"{r.latest_frame_min / 1000:.0f}k" + ("" if r.latest_frame_min == r.latest_frame_max
                                                            else f"–{r.latest_frame_max / 1000:.0f}k"),
            "Final SR %": _pm(r.final_sr_mean, r.final_sr_std),
            "Best SR %": _pm(r.best_sr_mean, r.best_sr_std),
            "Norm. AUC %": _pm(r.auc_mean, r.auc_std),
            "Frames→50%": _frames(r.frames_to_50_mean, r.reached_50),
            "Frames→80%": _frames(r.frames_to_80_mean, r.reached_80),
            "Final stage reached %": _stage_str(r),
        })
    return pd.DataFrame(out)


def write_tables(df, out: Path):
    df.to_csv(out / "summary_table.csv", index=False)
    pt = pretty_table(df) if not df.empty else pd.DataFrame(columns=["Task", "Method"])
    note = ("Final SR = mean of the last 3 evals per seed, then mean ± std over seeds. "
            "Norm. AUC = area under eval success vs frames / frame span. "
            "Frames→X% = mean first eval frame reaching X% over the seeds that did (k/n reached). "
            "Stage reached = fraction of eval episodes whose GT stage (prm/task_specs.py) reached S_k "
            "(last 3 evals).")
    md = ["| " + " | ".join(pt.columns) + " |", "|" + "---|" * len(pt.columns)]
    md += ["| " + " | ".join(str(v) for v in row) + " |" for row in pt.itertuples(index=False)]
    (out / "summary_table.md").write_text("\n".join(md) + f"\n\n{note}\n")

    def tex(s):
        s = str(s).replace("±", r"$\pm$").replace("→", r"$\to$").replace("%", r"\%").replace("_", r"\_")
        return s.replace("–", "--")
    cols = list(pt.columns)
    lines = [r"% requires \usepackage{booktabs}", r"\begin{table}[t]", r"\centering", r"\small",
             r"\resizebox{\linewidth}{!}{%",
             r"\begin{tabular}{ll" + "c" * (len(cols) - 2) + "}", r"\toprule",
             " & ".join(tex(c) for c in cols) + r" \\", r"\midrule"]
    prev = None
    for row in pt.itertuples(index=False):
        if prev is not None and row[0] != prev:
            lines.append(r"\midrule")
        cells = [tex(row[0]) if row[0] != prev else ""] + [tex(v) for v in row[1:]]
        lines.append(" & ".join(cells) + r" \\")
        prev = row[0]
    lines += [r"\bottomrule", r"\end{tabular}}", r"\caption{" + tex(note) + "}",
              r"\label{tab:rl_suite}", r"\end{table}"]
    (out / "summary_table.tex").write_text("\n".join(lines) + "\n")


# ----------------------------------------------------------------------------------- curves
def aggregate(series_list):
    """series_list: [(frames, values)] -> union frames, mean, std, n (seeds missing a frame are skipped)."""
    if not series_list:
        return np.array([]), np.array([]), np.array([]), np.array([])
    grid = np.unique(np.concatenate([f for f, _ in series_list]))
    mat = np.full((len(series_list), len(grid)), np.nan)
    for i, (f, v) in enumerate(series_list):
        idx = np.searchsorted(grid, f)
        mat[i, idx] = v
    return grid, np.nanmean(mat, 0), np.nanstd(mat, 0), np.sum(~np.isnan(mat), 0)


def band(ax, x, m, s, color, label):
    ax.plot(x / 1000, m, color=color, label=label, lw=2)
    ax.fill_between(x / 1000, np.clip(m - s, 0, None), m + s, color=color, alpha=0.15, lw=0)


def fig_legend(fig, methods, runs=None):
    from matplotlib.patches import Patch
    handles = [Patch(color=METHOD_COLOR.get(m, "#666666"), label=METHOD_LABEL.get(m, m)) for m in methods]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.985),
               fontsize=9, handlelength=1.2)


def empty(ax, msg="no data yet"):
    ax.text(0.5, 0.5, msg, transform=ax.transAxes, ha="center", va="center", color=TEXT2)


def fig1(runs, tasks, methods, out, num_frames):
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.2 * len(tasks), 3.4), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        any_, ns = False, []
        for m in methods:
            rs = select(runs, task, m)
            if not rs:
                ns.append("0")
                continue
            x, mu, sd, n = aggregate([sr_series(r) for r in rs])
            band(ax, x, mu, sd, METHOD_COLOR.get(m, "#666666"), f"{METHOD_LABEL.get(m, m)} (n={len(rs)})")
            ns.append(str(len(rs)))
            any_ = True
        ax.set_title(TASK_LABEL.get(task, task))
        ax.set_xlabel("environment frames (k)")
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlim(0, num_frames / 1000)
        if not any_:
            empty(ax)
        else:
            ax.text(0.98, 0.04, "seeds: " + " / ".join(ns), transform=ax.transAxes, ha="right",
                    color=TEXT2, fontsize=7)
    axes[0][0].set_ylabel("eval success rate")
    fig.suptitle("Eval success vs frames (mean ± std over seeds)", y=1.06)
    fig.tight_layout()
    fig_legend(fig, methods)
    fig.savefig(out / "fig1_success_vs_steps.png", bbox_inches="tight")
    plt.close(fig)


def _stage_labels(n):
    return [("Done" if k == n - 1 else f"S{k}") for k in range(n)]


def fig2(runs, tasks, methods, out, num_frames):
    fig, axes = plt.subplots(len(tasks), len(methods), figsize=(3.8 * len(methods), 2.8 * len(tasks)),
                             squeeze=False, sharex=True, sharey=True)
    for i, task in enumerate(tasks):
        for j, m in enumerate(methods):
            ax = axes[i][j]
            rs = [r for r in select(runs, task, m) if r["stages"] is not None]
            if not rs:
                empty(ax)
            else:
                cols = stage_cols(rs[0]["stages"])
                labels = _stage_labels(len(cols))
                idx = np.linspace(0, len(STAGE_RAMP) - 1, max(1, len(cols) - 1)).round().astype(int)
                ramp = [None] + [STAGE_RAMP[i] for i in idx]
                # S0 is reached by definition (rate 1.0): plot S1..Done.
                for k, c in enumerate(cols):
                    if k == 0:
                        continue
                    x, mu, sd, _ = aggregate([(r["stages"]["frame"].to_numpy(float),
                                               r["stages"][c].to_numpy(float)) for r in rs if c in r["stages"]])
                    band(ax, x, mu, sd, ramp[k], labels[k])
                x, mu, sd, _ = aggregate([(r["stages"]["frame"].to_numpy(float),
                                           r["stages"]["episode_success"].to_numpy(float)) for r in rs])
                ax.plot(x / 1000, mu, color="#191919", lw=1.2, ls="--", label="eval success")
                ax.text(0.98, 0.04, f"n={len(rs)}", transform=ax.transAxes, ha="right", color=TEXT2, fontsize=8)
                if j == 0 or i == 0:
                    ax.legend(loc="upper left", fontsize=7)
            if i == 0:
                ax.set_title(METHOD_LABEL.get(m, m))
            if j == 0:
                ax.set_ylabel(f"{TASK_LABEL.get(task, task)}\nGT stage reached")
            if i == len(tasks) - 1:
                ax.set_xlabel("environment frames (k)")
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(0, num_frames / 1000)
    fig.suptitle("GT stage-reached rate per eval (prm/task_specs.py detectors), mean ± std over seeds", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig2_stage_success_vs_steps.png", bbox_inches="tight")
    plt.close(fig)


def _at_checkpoint(df, frame, tol):
    sub = df[df["frame"] <= frame + 1e-6]
    if sub.empty:
        return None
    row = sub.iloc[-1]
    return row if frame - row["frame"] <= tol else None


def fig3(runs, tasks, methods, out, checkpoints, tol):
    rows = []
    for task in tasks:
        rows += [(task, "reached"), (task, "conditional")]
    fig, axes = plt.subplots(len(rows), len(checkpoints), figsize=(3.6 * len(checkpoints), 2.3 * len(rows)),
                             squeeze=False, sharey=True)
    width = 0.8 / max(1, len(methods))
    for i, (task, kind) in enumerate(rows):
        for j, cp in enumerate(checkpoints):
            ax = axes[i][j]
            ax.grid(axis="x", visible=False)
            drawn, n_st = False, 0
            for mi, m in enumerate(methods):
                vals = []
                for r in select(runs, task, m):
                    if r["stages"] is None:
                        continue
                    row = _at_checkpoint(r["stages"], cp, tol)
                    if row is None:
                        continue
                    cols = stage_cols(r["stages"])
                    n_st = len(cols)
                    v = np.array([row[c] for c in cols], dtype=float)
                    if kind == "conditional":  # P(reach S_k | reached S_{k-1})
                        prev = v[:-1]
                        v = np.concatenate([[1.0], np.where(prev > 0, v[1:] / np.maximum(prev, 1e-9), np.nan)])
                    vals.append(v[1:])
                if not vals:
                    continue
                arr = np.vstack(vals)
                mu, sd = np.nanmean(arr, 0), np.nanstd(arr, 0)
                xs = np.arange(len(mu)) + (mi - (len(methods) - 1) / 2) * width
                ax.bar(xs, np.nan_to_num(mu), width * 0.92, color=METHOD_COLOR.get(m, "#666666"),
                       edgecolor="white", linewidth=1.0)
                ax.errorbar(xs, np.nan_to_num(mu), yerr=np.nan_to_num(sd), fmt="none", ecolor="#555555",
                            elinewidth=0.8, capsize=2)
                drawn = True
            if n_st:
                labs = _stage_labels(n_st)[1:]
                if kind == "conditional":
                    labs = [f"{_stage_labels(n_st)[k]}|{_stage_labels(n_st)[k - 1]}" for k in range(1, n_st)]
                ax.set_xticks(range(len(labs)))
                ax.set_xticklabels(labs)
            if not drawn:
                empty(ax, "no eval at this frame yet")
                ax.set_xticks([])
            ax.set_ylim(0, 1.08)
            if i == 0:
                ax.set_title(f"@ {cp / 1000:.0f}k frames")
            if j == 0:
                ax.set_ylabel(f"{TASK_LABEL.get(task, task)}\n" +
                              ("stage reached" if kind == "reached" else "conditional pass"))
    fig.suptitle("Stage funnel: reached rate P(S_k) and conditional pass rate P(S_k | S_k-1), "
                 "mean ± std over seeds (n = seeds with an eval at that frame)", y=1.015)
    fig.tight_layout()
    fig_legend(fig, methods)
    fig.subplots_adjust(top=0.94)
    fig.savefig(out / "fig3_stage_funnel.png", bbox_inches="tight")
    plt.close(fig)


def _binned_proxy(df, col, bin_frames):
    """Mean of a per-episode column within each eval interval -> (bin_end_frames, values)."""
    b = (np.floor(df["frame"].to_numpy(float) / bin_frames) + 1) * bin_frames
    g = pd.Series(df[col].to_numpy(float)).groupby(b).mean()
    return g.index.to_numpy(float), g.to_numpy(float)


def fig4(runs, tasks, methods, out, num_frames, bin_frames):
    """Rows: (1) train proxy return (learned shaping, min-max normalised per method so scales compare),
    (2) train success rate (same episodes), (3) eval GT success. Proxy up while success flat = hacking."""
    fig, axes = plt.subplots(3, len(tasks), figsize=(4.2 * len(tasks), 7.6), squeeze=False, sharex=True)
    for j, task in enumerate(tasks):
        for m in methods:
            rs = select(runs, task, m)
            color = METHOD_COLOR.get(m, "#666666")
            label = METHOD_LABEL.get(m, m)
            prox = [r for r in rs if r["proxy"] is not None and len(r["proxy"]) > 0]
            if prox:
                col = "proxy_return_shaping" if prox[0]["proxy"]["proxy_return_shaping"].notna().any() \
                    else "proxy_return"
                ser = [_binned_proxy(r["proxy"], col, bin_frames) for r in prox]
                allv = np.concatenate([v for _, v in ser])
                lo, hi = np.nanmin(allv), np.nanmax(allv)
                ser = [(f, (v - lo) / (hi - lo) if hi > lo else v * 0) for f, v in ser]
                x, mu, sd, _ = aggregate(ser)
                band(axes[0][j], x, mu, sd, color, label)
                x, mu, sd, _ = aggregate([_binned_proxy(r["proxy"], "success", bin_frames) for r in prox])
                band(axes[1][j], x, mu, sd, color, label)
            if rs:
                x, mu, sd, _ = aggregate([sr_series(r) for r in rs])
                band(axes[2][j], x, mu, sd, color, label)
        axes[0][j].set_title(TASK_LABEL.get(task, task))
        axes[2][j].set_xlabel("environment frames (k)")
        for i in range(3):
            ax = axes[i][j]
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(0, num_frames / 1000)
            if not ax.lines:
                empty(ax)
    axes[0][0].set_ylabel("train proxy return\n(shaping only, min-max per method)")
    axes[1][0].set_ylabel("train success rate\n(>3 success steps)")
    axes[2][0].set_ylabel("eval success rate")
    fig.suptitle("Reward-hacking check: learned proxy return vs ground-truth success "
                 f"(train curves binned per {bin_frames / 1000:g}k frames)", y=1.03)
    fig.tight_layout()
    fig_legend(fig, methods)
    fig.savefig(out / "fig4_reward_vs_success.png", bbox_inches="tight")
    plt.close(fig)


def fig5(runs, tasks, methods, out, num_frames):
    fig, axes = plt.subplots(len(tasks), len(methods), figsize=(3.8 * len(methods), 2.6 * len(tasks)),
                             squeeze=False, sharex=True, sharey=True)
    for i, task in enumerate(tasks):
        for j, m in enumerate(methods):
            ax = axes[i][j]
            rs = select(runs, task, m)
            for k, r in enumerate(rs):
                fr, sr = sr_series(r)
                ax.plot(fr / 1000, sr, color=SEED_COLORS[k % len(SEED_COLORS)], lw=1.6, label=f"seed {r['seed']}")
                ax.plot(fr[-1:] / 1000, sr[-1:], "o", color=SEED_COLORS[k % len(SEED_COLORS)], ms=4)
            if not rs:
                empty(ax)
            else:
                ax.legend(loc="upper left", fontsize=7)
            if i == 0:
                ax.set_title(METHOD_LABEL.get(m, m))
            if j == 0:
                ax.set_ylabel(f"{TASK_LABEL.get(task, task)}\neval success")
            if i == len(tasks) - 1:
                ax.set_xlabel("environment frames (k)")
            ax.set_ylim(-0.03, 1.03)
            ax.set_xlim(0, num_frames / 1000)
    fig.suptitle("Per-seed eval success (dot = latest eval)", y=1.0)
    fig.tight_layout()
    fig.savefig(out / "fig5_per_seed_curves.png", bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_root", default="runs")
    ap.add_argument("--num_frames", type=int, default=250000, help="target frames per run (x-axis, 'done')")
    ap.add_argument("--checkpoints", default=None,
                    help="comma-separated frames for fig3 (default 50k,150k,250k scaled to --num_frames)")
    ap.add_argument("--eval_every", type=int, default=None, help="eval interval (default: inferred)")
    ap.add_argument("--all_tasks_methods", action="store_true",
                    help="draw every default task/method panel even with no data")
    args = ap.parse_args()

    exp_root = Path(args.exp_root)
    if not exp_root.is_absolute() and not exp_root.exists():
        exp_root = ROOT / exp_root
    out = exp_root / "reports"
    out.mkdir(parents=True, exist_ok=True)

    runs = load_runs(exp_root)
    tasks = TASKS if args.all_tasks_methods or not runs else present(runs, TASKS, "task")
    methods = METHODS if args.all_tasks_methods or not runs else present(runs, METHODS, "method")
    num_frames = args.num_frames
    if runs:  # never clip curves that ran past --num_frames
        num_frames = max(num_frames, int(max(r["eval"]["frame"].max() for r in runs)))

    eval_every = args.eval_every
    if eval_every is None:
        diffs = [np.diff(r["eval"]["frame"].to_numpy()) for r in runs if len(r["eval"]) > 1]
        diffs = np.concatenate(diffs) if diffs else np.array([10000])
        eval_every = int(np.median(diffs[diffs > 0])) if (diffs > 0).any() else 10000
    if args.checkpoints:
        checkpoints = [int(float(c)) for c in args.checkpoints.split(",")]
    else:
        checkpoints = [int(round(num_frames * f)) for f in (0.2, 0.6, 1.0)]

    summary = summarize(runs, args.num_frames)
    write_tables(summary, out)
    fig1(runs, tasks, methods, out, num_frames)
    fig2(runs, tasks, methods, out, num_frames)
    fig3(runs, tasks, methods, out, checkpoints, tol=eval_every)
    fig4(runs, tasks, methods, out, num_frames, bin_frames=eval_every)
    fig5(runs, tasks, methods, out, num_frames)

    print(f"[plot_rl_suite] {len(runs)} runs under {exp_root} -> {out}")
    if not summary.empty:
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print(pretty_table(summary).to_string(index=False))


if __name__ == "__main__":
    main()
