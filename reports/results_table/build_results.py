#!/usr/bin/env python3
"""Aggregate the downstream RL runs into all_runs.csv and the generated tables of RESULTS.md.

Inputs (paths relative to this directory):
  runs.csv                       one row per run: method, seed, hardware and the settings read from the run's config
  runs/<run_id>/eval.csv         evaluation every 10k frames (10 episodes): success rate per evaluation
  runs/<run_id>/eval_stages.csv  ground-truth subtask reached in the same evaluation episodes (logging only)
  prm_v1_study.csv               evaluation curves of the PRM v1 study (stick-push; RESULTS.md, Appendix B)
                                 (post-hoc evaluation of 26 snapshots x 50 episodes; reported at the last snapshot)
  ../rq4/gphi_negatives_offline_seeds.json  offline g_phi check of the negative-augmentation ablation
                                 (prm/eval_gphi_negatives.py; RESULTS.md, section 4.3)

Metrics:
  final       mean success rate of the last three evaluations (230k, 240k, 250k frames; 30 episodes per seed)
  pass        a seed passes when final >= 50 %
  AUC         trapezoidal mean of the success-rate curve over [0, 250k] frames
  first >= x  first evaluation frame whose success rate is >= x

Usage:
  python reports/results_table/build_results.py           # write all_runs.csv and refresh RESULTS.md
  python reports/results_table/build_results.py --check   # exit 1 if either file would change
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS_MD = ROOT / "RESULTS.md"
TASKS = ["stick-push", "plate-slide", "door-open"]
LAST3 = (230_000, 240_000, 250_000)
LABEL = {"timerewarder": "TimeRewarder", "prm_unif": "prm_unif", "prm_diff_va": "prm_diff_va",
         "prm_diff": "prm_diff", "sparse_only": "Sparse-only", "prm_v1_diff": "PRM v1 (difficulty weights)"}


def read_csv(p: Path) -> list[dict]:
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def curve_of(rows: list[dict], frame="frame", rate="success_percentage") -> list[tuple[int, float]]:
    return sorted((int(float(r[frame])), float(r[rate])) for r in rows)


def auc(curve: list[tuple[int, float]], horizon: int = 250_000) -> float:
    pts = [(f, s) for f, s in curve if f <= horizon]
    return sum((f1 - f0) * (s0 + s1) / 2 for (f0, s0), (f1, s1) in zip(pts, pts[1:])) / horizon


def first(curve, thr):
    return next((f for f, s in curve if s >= thr - 1e-9), None)


def run_metrics(run: dict) -> dict:
    d = HERE / "runs" / run["run_id"]
    c = curve_of(read_csv(d / "eval.csv"))
    by_frame = dict(c)
    assert all(f in by_frame for f in LAST3), run["run_id"]
    st = {int(r["frame"]): r for r in read_csv(d / "eval_stages.csv")}
    k = int(st[LAST3[-1]]["num_stages"])
    reach = {f"reach_S{j}": statistics.mean(float(st[f][f"stage{j}_sr"]) for f in LAST3) for j in range(1, k)}
    return dict(final=statistics.mean(by_frame[f] for f in LAST3), auc=auc(c),
                first_50=first(c, 0.5), first_80=first(c, 0.8), first_100=first(c, 1.0), **reach)


def pct(x):
    return f"{100 * x:.1f}"


def kfr(f):
    return "never" if f is None else f"{f // 1000}k"


def mean_sd(xs):
    return statistics.mean(xs), (statistics.stdev(xs) if len(xs) > 1 else 0.0)


def by_seed(rs):
    return sorted(rs, key=lambda r: int(r["seed"]))


def summary(rs: list[dict]) -> str:
    m, s = mean_sd([r["final"] for r in rs])
    spread = f" ± {pct(s)}" if len(rs) > 1 else ""
    return f"{pct(m)}{spread} ({sum(r['final'] >= 0.5 for r in rs)}/{len(rs)})"


def per_seed(rs):
    return " / ".join(pct(r["final"]) for r in by_seed(rs))


def auc_str(rs):
    m, s = mean_sd([r["auc"] for r in rs])
    return f"{m:.3f} ± {s:.3f}" if len(rs) > 1 else f"{m:.3f}"


def table(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    return "\n".join(out + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def build(runs: list[dict]) -> dict[str, str]:
    def sel(task, method, variant="", stages=None):
        return [r for r in runs if r["task"] == task and r["method"] == method and r["variant"] == variant
                and (stages is None or r["door_open_stages"] == stages)]

    def main_arm(task, m):  # Table 1 arms; door-open PRM arms are the 3-subtask models
        return sel(task, m, stages="3" if task == "door-open" and m.startswith("prm") else None)

    blocks = {}
    rows = [[LABEL[m]] + [summary(main_arm(t, m)) for t in TASKS] for m in ["timerewarder", "prm_unif", "prm_diff"]]
    rows += [[f"{LABEL[m]}, per seed"] + [per_seed(main_arm(t, m)) for t in TASKS]
             for m in ["timerewarder", "prm_unif", "prm_diff"]]
    rows += [[f"{LABEL[m]}, AUC"] + [auc_str(main_arm(t, m)) for t in TASKS]
             for m in ["timerewarder", "prm_unif", "prm_diff"]]
    rows += [[f"{LABEL[m]}, first ≥ 80 %"] + [" / ".join(kfr(r["first_80"]) for r in by_seed(main_arm(t, m)))
                                              for t in TASKS] for m in ["timerewarder", "prm_unif", "prm_diff"]]
    blocks["main"] = table(["Method", "stick-push-v2", "plate-slide-v2", "door-open-v2"], rows)

    w = {"prm_unif": "[0.333, 0.333, 0.333]", "prm_diff_va": "[0.361, 0.369, 0.270]",
         "prm_diff": "[0.377, 0.410, 0.213]", "sparse_only": "–"}
    rows = [[LABEL[m], w[m], summary(sel("stick-push", m)), per_seed(sel("stick-push", m)), auc_str(sel("stick-push", m)),
             " / ".join(kfr(r["first_80"]) for r in by_seed(sel("stick-push", m)))]
            for m in ["sparse_only", "prm_unif", "prm_diff_va", "prm_diff"]]
    blocks["ablation_weights"] = table(["Method", "Subtask weights (w0, w1, w2)", "Final success (%)",
                                        "Per seed (%)", "AUC", "First ≥ 80 %"], rows)

    rows = [[f"{t}-v2", per_seed(sel(t, "sparse_only")), summary(sel(t, "sparse_only")), auc_str(sel(t, "sparse_only")),
             " / ".join(r["train_success_episodes"] for r in by_seed(sel(t, "sparse_only")))] for t in TASKS]
    blocks["ablation_sparse"] = table(["Task", "Per seed (%)", "Final success (%)", "AUC",
                                       "Training episodes with a success"], rows)

    rows = []
    for name, rs in [("g_φ retrained with the negatives (RTX 6000 Ada)", sel("stick-push", "prm_diff", "gphi_retrained")),
                     ("g_φ retrained without the negatives (RTX 6000 Ada)", sel("stick-push", "prm_diff", "gphi_noneg")),
                     ("prm_diff, main-table g_φ (A40)", sel("stick-push", "prm_diff"))]:
        rows.append([name, summary(rs), per_seed(rs), auc_str(rs), " / ".join(f"{r['auc']:.3f}" for r in by_seed(rs))])
    blocks["ablation_negatives"] = table(["Variant", "Final success (%)", "Per seed (%)", "AUC", "AUC per seed"], rows)

    # offline check of the same g_phi variants (prm/eval_gphi_negatives.py), classifier seeds 42 / 43 / 44
    neg = json.loads((ROOT / "reports" / "rq4" / "gphi_negatives_offline_seeds.json").read_text())["rows"]
    rows = []
    for name, tags in [("g_φ with the negatives", [f"s{s}_sub0_20" for s in (42, 43, 44)]),
                       ("g_φ without the negatives", [f"s{s}_noneg" for s in (42, 43, 44)]),
                       ("main-table g_φ (single checkpoint)", ["shipped_sub0_20"])]:
        fa = [100 * neg[t]["rl_hn"]["ALL"]["frames_ge1"] for t in tags]
        f1 = [neg[t]["val"]["ALL"]["macro_f1"] for t in tags]
        rows.append([name, f"{statistics.mean(f1):.3f}", " / ".join(f"{x:.2f}" for x in fa),
                     f"{statistics.mean(fa):.2f} ± {statistics.stdev(fa):.2f}" if len(fa) > 1 else f"{fa[0]:.2f}"])
    blocks["negatives_offline"] = table(["g_φ", "Validation macro-F1 (mean)", "False advance, per classifier seed (%)",
                                         "False advance, mean ± SD (%)"], rows)

    # runs outside the paper's tables (one setting changed each; see RESULTS.md, section 6)
    rows = []
    for name, rs in [("stick-push-v2, prm_diff with duration-proportional weights", sel("stick-push", "prm_diff", "duration_weights")),
                     ("plate-slide-v2, prm_diff, state machine EMA 0.5 / fwd 2", sel("plate-slide", "prm_diff", "sm05")),
                     ("door-open-v2 (3 subtasks), prm_diff, state machine EMA 0.7 / fwd 1", sel("door-open", "prm_diff", "sm07")),
                     ("door-open-v2 (2 subtasks), prm_diff_va", sel("door-open", "prm_diff_va", "", "2")),
                     ("door-open-v2 (2 subtasks), prm_unif", sel("door-open", "prm_unif", "", "2")),
                     ("door-open-v2 (2 subtasks), prm_diff_va, state machine EMA 0.5 / fwd 2", sel("door-open", "prm_diff_va", "sm05")),
                     ("door-open-v2 (2 subtasks), PRM v1 checkpoints, difficulty weights", sel("door-open", "prm_v1_diff"))]:
        rows.append([name, " / ".join(str(r["seed"]) for r in by_seed(rs)), summary(rs), per_seed(rs), auc_str(rs)])
    blocks["additional"] = table(["Run group", "Seeds", "Final success (%)", "Per seed (%)", "AUC"], rows)

    rows = []
    for r in sorted(runs, key=lambda r: (TASKS.index(r["task"]), r["run_id"])):
        sm = f"{r['sm_ema']} / {r['sm_fwd']}" if r["sm_ema"] else "–"
        reach = " / ".join(pct(r[k]) for k in sorted(k for k in r if k.startswith("reach_S")))
        rows.append([f"`{r['run_id']}`", r["gpu"], sm, pct(r["final"]), f"{r['auc']:.3f}", kfr(r["first_50"]),
                     kfr(r["first_80"]), kfr(r["first_100"]), reach or "–", r["paper_ref"] or "–"])
    blocks["all_runs"] = table(["Run", "GPU", "SM (EMA / fwd)", "Final (%)", "AUC", "First ≥ 50 %", "First ≥ 80 %",
                                "First 100 %", "Reached S1 / S2 … (%)", "Paper"], rows)

    v1 = read_csv(HERE / "prm_v1_study.csv")
    keys = sorted({(r["track"], r["method"], int(r["seed"])) for r in v1})
    res = {}
    for tr, m, s in keys:
        for crit in ("std", "strict"):
            c = curve_of([r for r in v1 if (r["track"], r["method"], int(r["seed"]), r["criterion"]) == (tr, m, s, crit)],
                         rate="rate")
            res[(tr, m, s, crit)] = c[-1][1]  # last snapshot (248k frames, 50 episodes), as in the study
    rows = []
    for tr in ("A", "B"):
        for m in ["TimeRewarder", "PRM-Diff", "PRM-Unif", "Sparse-only"]:
            seeds = sorted(s for t, mm, s in keys if (t, mm) == (tr, m))
            if seeds:
                name = {"PRM-Diff": "PRM v1, difficulty weights", "PRM-Unif": "PRM v1, uniform weights"}.get(m, m)
                rows.append([{"A": "A: dense + success bonus", "B": "B: dense only"}[tr], name]
                            + [" / ".join(pct(res[(tr, m, s, c)]) for s in seeds) for c in ("std", "strict")]
                            + [f"{sum(res[(tr, m, s, 'strict')] >= 0.5 for s in seeds)}/{len(seeds)}"])
    blocks["prm_v1_study"] = table(["Track", "Method", "Standard success at 248k (s3 / s4 / s5, %)",
                                    "Strict success at 248k (s3 / s4 / s5, %)", "Seeds ≥ 50 % (strict)"], rows)
    return blocks


def main():
    ap = argparse.ArgumentParser(description="Aggregate the RL runs into all_runs.csv and RESULTS.md.")
    ap.add_argument("--check", action="store_true", help="only verify that the outputs are up to date")
    args = ap.parse_args()
    runs = read_csv(HERE / "runs.csv")
    for r in runs:
        r.update(run_metrics(r))
    reach_cols = sorted({k for r in runs for k in r if k.startswith("reach_S")})
    cols = ["run_id", "task", "method", "variant", "seed", "door_open_stages", "gpu", "paper_ref", "final", "auc",
            "first_50", "first_80", "first_100"] + reach_cols + ["train_success_episodes"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for r in sorted(runs, key=lambda r: (TASKS.index(r["task"]), r["run_id"])):
        w.writerow({**r, "final": f"{r['final']:.4f}", "auc": f"{r['auc']:.4f}",
                    **{k: (f"{r[k]:.4f}" if k in r else "") for k in reach_cols}})
    new_csv = buf.getvalue()
    md = RESULTS_MD.read_text()
    blocks = build(runs)
    for name, body in blocks.items():
        pat = re.compile(rf"(<!-- generated:{name} -->\n).*?(\n<!-- /generated:{name} -->)", re.S)
        if not pat.search(md):
            sys.exit(f"RESULTS.md has no block <!-- generated:{name} --> ... <!-- /generated:{name} -->")
        md = pat.sub(lambda mt: mt.group(1) + body + mt.group(2), md)
    out_csv = HERE / "all_runs.csv"
    stale = [p for p, new in ((out_csv, new_csv), (RESULTS_MD, md)) if not p.exists() or p.read_text() != new]
    if args.check:
        print("up to date" if not stale else "out of date: " + ", ".join(str(p.relative_to(ROOT)) for p in stale))
        sys.exit(1 if stale else 0)
    out_csv.write_text(new_csv)
    RESULTS_MD.write_text(md)
    print(f"{len(runs)} runs -> {out_csv.relative_to(ROOT)}; {len(blocks)} tables refreshed in RESULTS.md")


if __name__ == "__main__":
    main()
