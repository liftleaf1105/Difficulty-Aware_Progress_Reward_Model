"""
Direct 100-episode failure rates per stage (CPU, multi-core) for stick-push-v2, plate-slide-v2, door-open-v2.

Reuses prm/eval_objective_difficulty.py (same benchmarks, GT stage detectors from prm/task_specs.py,
action_repeat=2, clipped scripted experts, obs copies) - no g_phi / CLIP.

Sampling: 50 train task variations of MT1 (plate-slide, stick-push) / ML1 (door-open), seed=0,
          x 2 fixed noise seeds = 100 episodes per (task, stage, condition).
Stage-isolated (main table): clean expert until GT stage >= k, then noise inside S_k until stage > k
          (pass) or budget max(3*T_k, T_k+20) RL steps (fail). Failure reasons at the end of the budget:
            timeout = still in S_k;  regress = stage < k (fell back to an earlier stage).
          Conditions: clean | OU a[:3] sigma 0.3/0.6/1.0 | OU a[:4] sigma 0.6 | eps-greedy a[:3] p 0.3/0.5/0.7
Full episode (non-isolated control): noise from t=0 for the whole episode (horizon = sum of stage budgets,
          capped at 250 RL steps); per stage: reached / passed / conditional failure fail_at_k / reached_k.

Usage: python prm/eval_direct_failure_100.py [--workers N] [--plot_only]
Outputs: prm/analysis_objective_difficulty/direct_failure_100.{csv,json,png}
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

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT_DIR), str(ROOT_DIR / "RL")]

import numpy as np

import prm.eval_objective_difficulty as E

TASKS = ["stick-push-v2", "plate-slide-v2", "door-open-v2"]
N_TASKS, N_REPS = 50, 2
BASE_SEED = 20261213
ISO_CONDS = [("clean", "none", 0.0), ("ou_0.3", "ou_pos", 0.3), ("ou_0.6", "ou_pos", 0.6), ("ou_1.0", "ou_pos", 1.0),
             ("oufull_0.6", "ou_full", 0.6), ("eps_0.3", "eps", 0.3), ("eps_0.5", "eps", 0.5), ("eps_0.7", "eps", 0.7)]
FULL_CONDS = [("full_clean", "none", 0.0), ("full_ou_0.6", "ou_pos", 0.6), ("full_eps_0.5", "eps", 0.5)]
OUT = E.OUT_DIR / "direct_failure_100"


class Noise:
    """Per-step action perturbation. ou_pos: OU on a[:3]; ou_full: OU on a[:4]; eps: with prob p, a[:3] ~ U[-1,1]."""

    def __init__(self, kind: str, level: float, rng: np.random.Generator):
        self.kind, self.level, self.rng = kind, level, rng
        self.dims = 4 if kind == "ou_full" else 3
        self.eps = rng.normal(0.0, level, size=self.dims) if kind.startswith("ou") else None

    def __call__(self, a: np.ndarray) -> np.ndarray:
        if self.kind == "none":
            return a
        a = a.copy()
        if self.kind.startswith("ou"):
            self.eps = E.OU_RHO * self.eps + self.level * math.sqrt(1 - E.OU_RHO ** 2) * self.rng.normal(size=self.dims)
            a[: self.dims] += self.eps
        elif self.kind == "eps":
            if self.rng.random() < self.level:
                a[:3] = self.rng.uniform(-1.0, 1.0, size=3)
        return np.clip(a, -1.0, 1.0).astype(np.float32)


def isolated(args):
    task, tid, k, kind, level, budget, seed = args
    env, policy, det, obs, stage = E._reset(task, tid)
    t = 0
    while stage < k and t < E.MAX_RL_STEPS:
        obs, info = E._step(env, E._expert(policy, obs))
        stage = det.get_stage(obs, info)
        t += 1
    if stage < k:
        return {"status": "not_entered"}
    if stage > k:
        return {"status": "skipped"}
    noise = Noise(kind, level, np.random.default_rng(seed))
    ever_regress = False
    for n in range(1, min(budget, E.MAX_RL_STEPS - t) + 1):
        obs, info = E._step(env, noise(E._expert(policy, obs)))
        stage = det.get_stage(obs, info)
        ever_regress |= stage < k
        if stage > k:
            return {"status": "pass", "steps": n, "ever_regress": ever_regress}
    return {"status": "regress" if stage < k else "timeout", "ever_regress": ever_regress, "final_stage": int(stage)}


def full_episode(args):
    task, tid, kind, level, horizon, seed = args
    K = E.TASKS[task][2]
    env, policy, det, obs, stage = E._reset(task, tid)
    noise = Noise(kind, level, np.random.default_rng(seed))
    max_stage = stage
    for _ in range(horizon):
        obs, info = E._step(env, noise(E._expert(policy, obs)))
        stage = det.get_stage(obs, info)
        max_stage = max(max_stage, stage)
        if stage == K - 1:
            break
    return {"max_stage": int(max_stage), "final_stage": int(stage)}


def budgets(pool):
    clean = pool.map(E.clean_rollout, [(t, i) for t in TASKS for i in range(N_TASKS)])
    out = {}
    for task in TASKS:
        K = E.TASKS[task][2]
        eps = [c for c in clean if c["task"] == task]
        out[task] = {}
        for k in range(K - 1):
            durs = []
            for c in eps:
                seq = np.asarray(c["stages"])
                ge = np.where(seq >= k)[0]
                if len(ge):
                    gt = np.where(seq[ge[0]:] > k)[0]
                    if len(gt):
                        durs.append(int(gt[0]))
            T = float(np.mean(durs))
            out[task][k] = {"T_k": T, "budget": int(math.ceil(max(E.BUDGET_MULT * T, T + E.BUDGET_MIN_EXTRA)))}
    return out


def run(workers: int):
    t0 = time.time()
    prm = E.load_prm_weights()
    with Pool(workers) as pool:
        bud = budgets(pool)
        iso_jobs, iso_keys = [], []
        for ti, task in enumerate(TASKS):
            for k in range(E.TASKS[task][2] - 1):
                for ci, (name, kind, lvl) in enumerate(ISO_CONDS):
                    for tid in range(N_TASKS):
                        for rep in range(N_REPS):
                            seed = int(np.random.SeedSequence([BASE_SEED, 0, ti, k, ci, tid, rep]).generate_state(1)[0])
                            iso_jobs.append((task, tid, k, kind, lvl, bud[task][k]["budget"], seed))
                            iso_keys.append((task, k, name))
        full_jobs, full_keys = [], []
        for ti, task in enumerate(TASKS):
            horizon = min(E.MAX_RL_STEPS, sum(v["budget"] for v in bud[task].values()))
            for ci, (name, kind, lvl) in enumerate(FULL_CONDS):
                for tid in range(N_TASKS):
                    for rep in range(N_REPS):
                        seed = int(np.random.SeedSequence([BASE_SEED, 1, ti, ci, tid, rep]).generate_state(1)[0])
                        full_jobs.append((task, tid, kind, lvl, horizon, seed))
                        full_keys.append((task, name, horizon))
        print(f"[run] {len(iso_jobs)} isolated + {len(full_jobs)} full-episode rollouts on {workers} workers", flush=True)
        iso_res = pool.map(isolated, iso_jobs, chunksize=16)
        full_res = pool.map(full_episode, full_jobs, chunksize=16)
    print(f"[run] done in {time.time() - t0:.1f}s")

    iso = {}
    for (task, k, name), r in zip(iso_keys, iso_res):
        d = iso.setdefault(f"{task}|{k}|{name}", {"task": task, "stage": k, "cond": name, "n": 0, "fail": 0, "timeout": 0,
                                                  "regress": 0, "ever_regress_fail": 0, "ever_regress_pass": 0,
                                                  "skipped": 0, "not_entered": 0})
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
    for d in iso.values():
        d["rate"] = d["fail"] / d["n"] if d["n"] else float("nan")
        d["ci_lo"], d["ci_hi"] = E.wilson(d["fail"], d["n"])
        d["w_prm"] = prm[d["task"]]["w"][d["stage"]]
        d["T_k"] = bud[d["task"]][d["stage"]]["T_k"]
        d["budget"] = bud[d["task"]][d["stage"]]["budget"]

    full = {}
    for (task, name, horizon), r in zip(full_keys, full_res):
        K = E.TASKS[task][2]
        d = full.setdefault(f"{task}|{name}", {"task": task, "cond": name, "horizon": horizon, "n": 0,
                                               "max_stage_hist": [0] * K})
        d["n"] += 1
        d["max_stage_hist"][r["max_stage"]] += 1
    for d in full.values():
        K = len(d["max_stage_hist"])
        h = np.asarray(d["max_stage_hist"])
        d["success"] = int(h[K - 1])
        d["stages"] = []
        for k in range(K - 1):
            reached, passed = int(h[k:].sum()), int(h[k + 1:].sum())
            lo, hi = E.wilson(reached - passed, reached)
            d["stages"].append({"stage": k, "reached": reached, "passed": passed, "fail_at": reached - passed,
                                "cond_fail": (reached - passed) / reached if reached else float("nan"),
                                "ci_lo": lo, "ci_hi": hi, "w_prm": prm[d["task"]]["w"][k]})
    res = {"config": {"tasks": TASKS, "n_task_variations": N_TASKS, "noise_seeds_per_variation": N_REPS,
                      "benchmark": {t: E.BENCHMARK[t] for t in TASKS}, "ou_rho": E.OU_RHO,
                      "budget": f"max({E.BUDGET_MULT}*T_k, T_k+{E.BUDGET_MIN_EXTRA}) RL steps",
                      "isolated_conditions": ISO_CONDS, "full_conditions": FULL_CONDS, "base_seed": BASE_SEED},
           "budgets": bud, "isolated": iso, "full_episode": full}
    OUT.with_suffix(".json").write_text(json.dumps(res, indent=1))
    with open(OUT.with_suffix(".csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["table", "task", "stage", "condition", "w_prm", "n", "fail", "fail_rate", "ci_lo", "ci_hi",
                     "timeout", "regress", "ever_regress_fail", "ever_regress_pass", "skipped", "not_entered",
                     "reached", "passed", "T_k", "budget_or_horizon"])
        for d in iso.values():
            wr.writerow(["isolated", d["task"], d["stage"], d["cond"], round(d["w_prm"], 4), d["n"], d["fail"],
                         round(d["rate"], 4), round(d["ci_lo"], 4), round(d["ci_hi"], 4), d["timeout"], d["regress"],
                         d["ever_regress_fail"], d["ever_regress_pass"], d["skipped"], d["not_entered"], "", "",
                         round(d["T_k"], 2), d["budget"]])
        for d in full.values():
            for s in d["stages"]:
                wr.writerow(["full_episode", d["task"], s["stage"], d["cond"], round(s["w_prm"], 4), d["n"], s["fail_at"],
                             round(s["cond_fail"], 4), round(s["ci_lo"], 4), round(s["ci_hi"], 4), "", "", "", "", "",
                             "", s["reached"], s["passed"], "", d["horizon"]])
    print(f"[saved] {OUT.with_suffix('.json')}, {OUT.with_suffix('.csv')}")
    return res


# ------------------------------------------------------------------------------------------------
def _cell(f, n, lo, hi):
    return f"{f:>3}/{n} ({100 * f / n:4.0f}%) [{100 * lo:3.0f}-{100 * hi:3.0f}]" if n else "n/a"


def print_tables(res):
    iso, full = res["isolated"], res["full_episode"]
    stages = [(t, k) for t in TASKS for k in range(E.TASKS[t][2] - 1)]
    conds = [c[0] for c in ISO_CONDS]
    lab = {t: E.SHORT[t] for t in TASKS}

    print("\n(1) Stage-isolated direct failure rate: fail/n (rate) [95% Wilson CI, %]")
    w0 = 18
    print(f"{'stage':<{w0}}{'w_k':>6} " + " ".join(f"{c:>26}" for c in conds))
    for t, k in stages:
        row = [iso[f"{t}|{k}|{c}"] for c in conds]
        print(f"{lab[t] + ' S' + str(k):<{w0}}{row[0]['w_prm']:6.3f} " +
              " ".join(f"{_cell(d['fail'], d['n'], d['ci_lo'], d['ci_hi']):>26}" for d in row))
    odd = [(k, d) for k, d in iso.items() if d["skipped"] or d["not_entered"]]
    if odd:
        print("  note: skipped / not entered:", {k: (d["skipped"], d["not_entered"]) for k, d in odd})

    print("\n(2) Failure breakdown at the main contrast points (timeout = stuck in S_k; regress = ended below S_k)")
    print(f"{'stage':<{w0}}" + "".join(f"{c + ': fail  timeout  regress  ever-regress':>46}" for c in ("ou_0.6", "eps_0.5")))
    for t, k in stages:
        s = f"{lab[t] + ' S' + str(k):<{w0}}"
        for c in ("ou_0.6", "eps_0.5"):
            d = iso[f"{t}|{k}|{c}"]
            s += f"{'':>14}{d['fail']:>4}  {d['timeout']:>7}  {d['regress']:>7}  {d['ever_regress_fail']:>12}"
        print(s)

    print("\n(3) Full-episode (noise from t=0) bottleneck: reached / passed / conditional fail = fail_at_k / reached_k")
    fconds = [c[0] for c in FULL_CONDS]
    print(f"{'stage':<{w0}}{'w_k':>6} " + " ".join(f"{c:>34}" for c in fconds))
    for t, k in stages:
        cells = []
        for c in fconds:
            s = full[f"{t}|{c}"]["stages"][k]
            cf = f"{100 * s['cond_fail']:.0f}%" if s["reached"] else "n/a"
            cells.append(f"{s['reached']:>3} / {s['passed']:>3} / {cf:>4} [{100 * s['ci_lo']:3.0f}-{100 * s['ci_hi']:3.0f}]")
        print(f"{lab[t] + ' S' + str(k):<{w0}}{full[f'{t}|full_clean']['stages'][k]['w_prm']:6.3f} " +
              " ".join(f"{x:>34}" for x in cells))
    print("  episode success: " + "; ".join(f"{lab[t]} " + ", ".join(
        f"{c}={full[f'{t}|{c}']['success']}/{full[f'{t}|{c}']['n']}" for c in fconds) for t in TASKS))


# ------------------------------------------------------------------------------------------------
def plot(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
    RAMP = ["#84b9f3", "#257de0", "#0f4a96"]      # ordinal blue ramp, steps 250 / 450 / 650
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.labelcolor": INK, "legend.frameon": False,
                         "pdf.fonttype": 42})
    iso = res["isolated"]
    stages = [(t, k) for t in TASKS for k in range(E.TASKS[t][2] - 1)]
    groups = [("Action OU on a[:3] ($\\rho$=0.8)", ["ou_0.3", "ou_0.6", "ou_1.0"], "$\\sigma$"),
              ("Trembling hand: a[:3] ~ U[-1,1] with prob. p", ["eps_0.3", "eps_0.5", "eps_0.7"], "p")]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), sharey=True)
    x = np.arange(len(stages))
    # gaps between tasks
    offs, cur, prev = [], 0.0, None
    for t, _ in stages:
        if prev is not None and t != prev:
            cur += 0.6
        offs.append(cur)
        cur += 1.0
        prev = t
    x = np.asarray(offs)
    width = 0.26
    for ax, (title, conds, sym) in zip(axes, groups):
        for ci, c in enumerate(conds):
            r = np.array([iso[f"{t}|{k}|{c}"]["rate"] for t, k in stages]) * 100
            lo = np.array([iso[f"{t}|{k}|{c}"]["ci_lo"] for t, k in stages]) * 100
            hi = np.array([iso[f"{t}|{k}|{c}"]["ci_hi"] for t, k in stages]) * 100
            xx = x + (ci - 1) * (width + 0.03)
            ax.bar(xx, r, width=width, color=RAMP[ci], edgecolor="white", linewidth=1.0, zorder=3,
                   label=f"{sym} = {c.split('_')[1]}")
            ax.errorbar(xx, r, yerr=[r - lo, hi - r], fmt="none", ecolor=INK, elinewidth=0.9, capsize=2.2, zorder=4)
        clean = np.array([iso[f"{t}|{k}|clean"]["rate"] for t, k in stages]) * 100
        ax.scatter(x, clean, marker="_", s=260, color=INK2, linewidth=1.6, zorder=5, label="clean expert (no noise)")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{E.SHORT[t]}\nS{k}\n$w_k$={iso[f'{t}|{k}|clean']['w_prm']:.2f}" for t, k in stages],
                           fontsize=7.8)
        ax.set_ylim(0, 105)
        ax.set_title(title, loc="left", color=INK, fontsize=10.5)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.legend(loc="upper right", fontsize=8.2, ncol=2)
    axes[0].set_ylabel("Stage-isolated failure rate (%)  — 100 episodes, 95% Wilson CI")
    fig.text(0.01, 0.01, "Clean expert drives to the start of S_k; noise only inside S_k; fail = no transition to S_{k+1} "
             "within max(3·T_k, T_k+20) RL steps. 50 task variations × 2 noise seeds per bar. "
             "MT1 (stick-push, plate-slide) / ML1 (door-open), seed 0.", fontsize=7.4, color=INK2)
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(OUT.with_suffix(".png"), dpi=300)
    plt.close(fig)
    print(f"[plot] saved {OUT.with_suffix('.png')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()
    E.OUT_DIR.mkdir(parents=True, exist_ok=True)
    res = json.loads(OUT.with_suffix(".json").read_text()) if args.plot_only else run(args.workers)
    print_tables(res)
    plot(res)


if __name__ == "__main__":
    main()
