"""
Objective per-stage difficulty of MetaWorld tasks via a *Perturbed Oracle* (CPU only, no g_phi / CLIP).

For every task and every active stage k:
  1. Stage-start isolation: run the noise-free scripted expert until the physical GT detector
     (prm/task_specs.py, identical to the data-generation pipeline) first reports stage >= k.
  2. From that moment inject noise until the detector reports stage > k (success) or a step
     budget is exhausted (failure). N = 50 task variations (ML1(task, seed=0).train_tasks).
Noise modes
  ou_pos  : action OU noise on a[:3] (main),     eps_t = rho*eps_{t-1} + sigma*sqrt(1-rho^2)*xi, rho=0.8
  ou_full : action OU noise on a[:4] (ablation, gripper too)
  obs     : fixed 3D offset delta ~ N(0, sigma_pos^2 I) drawn at stage entry and added to the object
            coordinates the scripted policy reads (the GT detector always sees the true obs)
Also from the clean expert: mean stage duration T_k (RL steps) and the effective action DoF
  DoF_k = (tr S)^2 / tr(S^2) of the per-stage action covariance S.

Benchmark per task as in its generator: MT1(seed=0) for plate-slide / stick-push (goal visible to the
expert), ML1(seed=0) for door-open / basketball.
Pipeline alignment: action_repeat=2 with info from the last physics step, policy actions clipped to
[-1, 1], detector.get_stage(obs, info) after every RL step, exactly as prm/generate_*_data.py.
The scripted policy always receives a *copy* of obs (SawyerDoorOpenV2Policy mutates obs in place).

Usage:
  python prm/eval_objective_difficulty.py                    # full run (+ figure)
  python prm/eval_objective_difficulty.py --plot_only        # re-plot from results.json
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
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))
os.environ.setdefault("MUJOCO_GL", "egl")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core per worker

import numpy as np

OUT_DIR = ROOT_DIR / "prm" / "analysis_objective_difficulty"
ACTION_REPEAT = 2
MAX_RL_STEPS = 250          # env.max_path_length = 500 physics steps
N_SEEDS = 50
OU_RHO = 0.8
SIGMAS_ACT = [0.0, 0.1, 0.2, 0.35, 0.5, 0.7, 1.0]
SIGMAS_OBS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08]
MODES = {"ou_pos": SIGMAS_ACT, "ou_full": SIGMAS_ACT, "obs": SIGMAS_OBS}
# Control obs-bias modes that leave the HELD object untouched (only for post-grasp stages).
#   obs_target: stick-push -> kettle obs[11:14];  basketball -> hoop obs[36:39] (the policy reads only
#               hoop_x = obs[-3]; hoop height is a hard-coded 0.35, so S1 "lift" reads no goal at all)
#   obs_goal  : stick-push -> goal obs[36:39] (the S2 push destination; visible under MT1)
# Seeds use mode indices len(MODES)+i, so the main modes' rollouts are unchanged.
CONTROLS = {
    "obs_target": {("stick-push-v2", 1): [(11, 14)], ("stick-push-v2", 2): [(11, 14)],
                   ("basketball-v3", 1): [(36, 39)], ("basketball-v3", 2): [(36, 39)]},
    "obs_goal": {("stick-push-v2", 1): [(36, 39)], ("stick-push-v2", 2): [(36, 39)]},
}
BUDGET_MULT, BUDGET_MIN_EXTRA = 3.0, 20   # budget_k = max(3 * T_k, T_k + 20) RL steps
BASE_SEED = 20261212

TASKS = {
    # name: (policy class, detector class, K incl. done, object-coordinate slices the policy reads)
    "plate-slide-v2": ("SawyerPlateSlideV2Policy", "PlateSlideStageDetector", 3, [(4, 7)]),
    "door-open-v2": ("SawyerDoorOpenV2Policy", "DoorOpenStageDetector", 3, [(4, 7)]),
    "stick-push-v2": ("SawyerStickPushV2Policy", "StickPushStageDetector", 4, [(4, 7), (11, 14)]),
    "basketball-v3": ("SawyerBasketballV2Policy", "BasketballStageDetector", 4, [(4, 7)]),
}
# Benchmark per task = the one its prm/generate_*_data.py uses. MT1 exposes the goal in obs[-3:]
# (partially_observable=False), which the plate-slide / stick-push experts need; ML1 hides it.
BENCHMARK = {"plate-slide-v2": "MT1", "door-open-v2": "ML1", "stick-push-v2": "MT1", "basketball-v3": "ML1"}
SHORT = {"plate-slide-v2": "plate-slide", "door-open-v2": "door-open",
         "stick-push-v2": "stick-push", "basketball-v3": "basketball"}

# --------------------------------------------------------------------------------------------
# Simulation (runs inside worker processes)
# --------------------------------------------------------------------------------------------
_CACHE: dict = {}


def _get(task: str):
    if task not in _CACHE:
        import metaworld
        import metaworld.policies as P
        import prm.task_specs as TS
        pol_name, det_name, _, _ = TASKS[task]
        ml1 = getattr(metaworld, BENCHMARK[task])(task, seed=0)
        env = ml1.train_classes[task]()
        _CACHE[task] = (ml1, env, getattr(P, pol_name)(), getattr(TS, det_name))
    return _CACHE[task]


def _reset(task: str, tid: int):
    ml1, env, policy, det_cls = _get(task)
    env.set_task(ml1.train_tasks[tid])
    obs = env.reset()
    obs = (obs[0] if isinstance(obs, tuple) else obs).copy()
    det = det_cls()
    stage = det.reset(obs, env)
    return env, policy, det, obs, stage


def _step(env, act):
    obs, info = None, {}
    for _ in range(ACTION_REPEAT):
        out = env.step(act)
        obs, info = out[0], out[-1]
    return obs.copy(), info


def _expert(policy, obs):
    return np.clip(policy.get_action(obs.copy()), -1.0, 1.0).astype(np.float32)


def clean_rollout(args):
    """Noise-free expert episode. Returns stage sequence and actions (with the stage they were taken in)."""
    task, tid = args
    K = TASKS[task][2]
    env, policy, det, obs, stage = _reset(task, tid)
    stages, acts, act_stage = [stage], [], []
    for _ in range(MAX_RL_STEPS):
        a = _expert(policy, obs)
        acts.append(a)
        act_stage.append(stage)
        obs, info = _step(env, a)
        stage = det.get_stage(obs, info)
        stages.append(stage)
        if stage == K - 1:
            break
    return {"task": task, "tid": tid, "stages": stages, "acts": np.asarray(acts).tolist(), "act_stage": act_stage}


def perturbed_rollout(args):
    """Clean expert until stage >= k, then noise until stage > k (success) or budget (failure).

    args = (task, tid, k, mode, sigma, budget, seed[, slices[, trace]])
      mode  : "ou_pos" | "ou_full" | any "obs*" mode (fixed offset on `slices` of the obs the policy reads)
      slices: obs index ranges for obs* modes (default: the task's object slots, TASKS[task][3])
      trace : if True, also return per-step diagnostics of the noisy segment
    """
    task, tid, k, mode, sigma, budget, seed = args[:7]
    slices = args[7] if len(args) > 7 and args[7] is not None else TASKS[task][3]
    trace = bool(args[8]) if len(args) > 8 else False
    is_obs = mode.startswith("obs")
    rng = np.random.default_rng(seed)
    env, policy, det, obs, stage = _reset(task, tid)
    t = 0
    while stage < k and t < MAX_RL_STEPS:          # 1. clean prefix
        obs, info = _step(env, _expert(policy, obs))
        stage = det.get_stage(obs, info)
        t += 1
    if stage < k:
        return {"entered": False, "skipped": False, "success": False, "steps": 0}
    if stage > k:                                    # stage k never observed in isolation
        return {"entered": True, "skipped": True, "success": False, "steps": 0}

    dims = 3 if mode == "ou_pos" else 4
    eps = rng.normal(0.0, sigma, size=dims) if not is_obs else None          # stationary OU start
    deltas = [rng.normal(0.0, sigma, size=hi - lo) for lo, hi in slices] if is_obs else None
    budget = min(budget, MAX_RL_STEPS - t)
    tr = {"deltas": [d.tolist() for d in deltas] if is_obs else None, "obj0": obs[4:7].tolist(),
          "stage": [], "grip": [], "grip_true": [], "hand_obj": [], "obj_dz": [], "obj2": []} if trace else None
    out = None
    for n in range(1, budget + 1):                   # 2. noisy stage k
        if is_obs:
            o = obs.copy()
            for (lo, hi), d in zip(slices, deltas):
                o[lo:hi] += d
            a = _expert(policy, o)
        else:
            a = _expert(policy, obs)
            eps = OU_RHO * eps + sigma * math.sqrt(1.0 - OU_RHO ** 2) * rng.normal(size=dims)
            a[:dims] = a[:dims] + eps
            a = np.clip(a, -1.0, 1.0).astype(np.float32)
        if trace:
            tr["grip"].append(float(a[3]))
            tr["grip_true"].append(float(_expert(policy, obs)[3]))    # what the expert would do with true obs
        obs, info = _step(env, a)
        stage = det.get_stage(obs, info)
        if trace:
            tr["stage"].append(int(stage))
            tr["hand_obj"].append(float(np.linalg.norm(obs[:3] - obs[4:7])))
            tr["obj_dz"].append(float(obs[6] - tr["obj0"][2]))
            tr["obj2"].append(obs[11:14].tolist())
        if stage > k:
            out = {"entered": True, "skipped": False, "success": True, "steps": n}
            break
    if out is None:
        out = {"entered": True, "skipped": False, "success": False, "steps": budget}
    if trace:
        base = getattr(env, "unwrapped", env)
        tr["target"] = np.asarray(base._target_pos).tolist()
        out["trace"] = tr
    return out


# --------------------------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def fit_sigma50(sigmas, succ, n):
    """Binomial-MLE logistic p(s) = 1 / (1 + exp(beta * (s - s50))). Returns (s50, beta, censored)."""
    from scipy.optimize import minimize
    s, y, m = np.asarray(sigmas, float), np.asarray(succ, float), np.asarray(n, float)
    ok = m > 0
    s, y, m = s[ok], y[ok], m[ok]
    smax = float(s.max())
    p = y / m
    if p.min() > 0.5:                                  # never crosses 50 % inside the sweep
        censored = True
    else:
        censored = False

    def nll(th):
        s50, lb = th
        z = np.exp(lb) * (s - s50)
        logp = -np.logaddexp(0.0, z)
        log1mp = -np.logaddexp(0.0, -z)
        return -float(np.sum(y * logp + (m - y) * log1mp))

    best = None
    for s0 in np.linspace(0.1, 2.0, 8) * smax:
        for lb0 in np.log(np.array([2.0, 8.0, 30.0]) / smax):
            r = minimize(nll, x0=[s0, lb0], method="L-BFGS-B",
                         bounds=[(0.0, 5.0 * smax), (np.log(0.1 / smax), np.log(500.0 / smax))])
            if best is None or r.fun < best.fun:
                best = r
    s50, lb = best.x
    return float(s50), float(np.exp(lb)), censored


def failure_auc(sigmas, pass_rate):
    """Normalised area under the failure curve: (1/s_max) * integral_0^s_max (1 - p(s)) ds, in [0, 1]."""
    s = np.asarray(sigmas, float)
    f = 1.0 - np.asarray(pass_rate, float)
    return float(np.trapz(f, s) / s.max())


def spearman(x, y):
    from scipy.stats import spearmanr
    r = spearmanr(x, y)
    return float(r.correlation), float(r.pvalue)


def partial_spearman(x, y, z):
    """Spearman correlation of x and y controlling for z (rank-residual method), with t-test p-value."""
    from scipy.stats import rankdata, t as tdist
    rx, ry, rz = (rankdata(v) for v in (x, y, z))
    Z = np.column_stack([np.ones_like(rz), rz])
    ex = rx - Z @ np.linalg.lstsq(Z, rx, rcond=None)[0]
    ey = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
    r = float(np.corrcoef(ex, ey)[0, 1])
    dof = len(x) - 3
    tt = r * math.sqrt(dof / max(1e-12, 1 - r * r))
    return r, float(2 * tdist.sf(abs(tt), dof))


def eff_dof(acts: np.ndarray) -> float:
    if len(acts) < 2:
        return float("nan")
    S = np.cov(acts, rowvar=False)
    tr2 = float(np.trace(S @ S))
    return float(np.trace(S) ** 2 / tr2) if tr2 > 0 else float("nan")


# --------------------------------------------------------------------------------------------
# Experiment
# --------------------------------------------------------------------------------------------
def load_prm_weights():
    import torch
    out = {}
    for task in TASKS:
        p = ROOT_DIR / "prm_ckpt" / f"{task}_ftheta_with_negproj.pt"
        if not p.exists():
            print(f"[warn] {p} not found: no PRM weights for {task}")
            continue
        c = torch.load(p, map_location="cpu", weights_only=False)
        out[task] = {"w": [float(v) for v in c["stage_weights_w"]], "s": [float(v) for v in c["difficulty_s"]],
                     "instructions": [str(v) for v in c["instructions"]], "weight_mode": c.get("weight_mode"),
                     "ckpt": str(p.relative_to(ROOT_DIR))}
    return out


def clean_stats(clean: list[dict]):
    per = {}
    for task in TASKS:
        K = TASKS[task][2]
        eps = [c for c in clean if c["task"] == task]
        st = {"full_success": int(sum(c["stages"][-1] == K - 1 for c in eps)), "n": len(eps), "stages": {}}
        for k in range(K - 1):
            durs, acts, entered, done = [], [], 0, 0
            for c in eps:
                seq = np.asarray(c["stages"])
                ge = np.where(seq >= k)[0]
                if len(ge) == 0:
                    continue
                entered += 1
                t0 = int(ge[0])
                gt = np.where(seq[t0:] > k)[0]
                if len(gt):
                    done += 1
                    durs.append(int(gt[0]))
                a, s = np.asarray(c["acts"]), np.asarray(c["act_stage"])
                acts.append(a[s == k])
            A = np.concatenate([x for x in acts if len(x)], 0)
            T = float(np.mean(durs)) if durs else float("nan")
            st["stages"][k] = {"entered": entered, "completed": done, "T_mean": T,
                               "T_std": float(np.std(durs)) if durs else float("nan"),
                               "budget": int(math.ceil(max(BUDGET_MULT * T, T + BUDGET_MIN_EXTRA))),
                               "dof_pos": eff_dof(A[:, :3]), "dof_full": eff_dof(A[:, :4]), "n_actions": len(A)}
        per[task] = st
    return per


def run_experiment(workers: int, n_seeds: int):
    t0 = time.time()
    with Pool(workers) as pool:
        clean = pool.map(clean_rollout, [(t, i) for t in TASKS for i in range(n_seeds)])
        cstats = clean_stats(clean)
        print(f"[clean] done in {time.time() - t0:.1f}s")
        for task, st in cstats.items():
            print(f"  {task:15s} full expert success {st['full_success']}/{st['n']}")
            for k, s in st["stages"].items():
                print(f"     S{k}: entered={s['entered']:2d} completed={s['completed']:2d} T={s['T_mean']:.1f}±{s['T_std']:.1f} "
                      f"budget={s['budget']} DoF3={s['dof_pos']:.2f} DoF4={s['dof_full']:.2f}")

        jobs, keys = [], []
        for ti, task in enumerate(TASKS):
            for k in range(TASKS[task][2] - 1):
                budget = cstats[task]["stages"][k]["budget"]
                for mi, (mode, sig) in enumerate(MODES.items()):
                    for si, s in enumerate(sig):
                        for tid in range(n_seeds):
                            seed = int(np.random.SeedSequence([BASE_SEED, ti, k, mi, si, tid]).generate_state(1)[0])
                            jobs.append((task, tid, k, mode, s, budget, seed))
                            keys.append((task, k, mode, s))
                for ci, (cmode, table) in enumerate(CONTROLS.items()):
                    if (task, k) not in table:
                        continue
                    mi = len(MODES) + ci
                    for si, s in enumerate(SIGMAS_OBS):
                        for tid in range(n_seeds):
                            seed = int(np.random.SeedSequence([BASE_SEED, ti, k, mi, si, tid]).generate_state(1)[0])
                            jobs.append((task, tid, k, cmode, s, budget, seed, table[(task, k)]))
                            keys.append((task, k, cmode, s))
        print(f"[perturbed] {len(jobs)} rollouts on {workers} workers ...", flush=True)
        res = pool.map(perturbed_rollout, jobs, chunksize=16)
    print(f"[perturbed] done in {time.time() - t0:.1f}s")

    raw = {}
    for key, r in zip(keys, res):
        d = raw.setdefault(key, {"n": 0, "succ": 0, "skipped": 0, "not_entered": 0, "steps_succ": []})
        if not r["entered"]:
            d["not_entered"] += 1
        elif r["skipped"]:
            d["skipped"] += 1
        else:
            d["n"] += 1
            d["succ"] += int(r["success"])
            if r["success"]:
                d["steps_succ"].append(r["steps"])
    return cstats, raw


def analyse(cstats, raw, prm):
    rows, curves = [], {}
    for task in TASKS:
        for k in range(TASKS[task][2] - 1):
            row = {"task": task, "stage": k, "label": f"{SHORT[task]} S{k}",
                   "instruction": prm.get(task, {}).get("instructions", [""] * 9)[k],
                   "w_prm": prm.get(task, {}).get("w", [float("nan")] * 9)[k],
                   "s_tortuosity": prm.get(task, {}).get("s", [float("nan")] * 9)[k]}
            cs = cstats[task]["stages"][k]
            row.update({"T_k": cs["T_mean"], "dof_pos": cs["dof_pos"], "dof_full": cs["dof_full"],
                        "budget": cs["budget"]})
            mode_list = list(MODES.items()) + [(c, SIGMAS_OBS) for c, tb in CONTROLS.items() if (task, k) in tb]
            for mode, sig in mode_list:
                n = [raw[(task, k, mode, s)]["n"] for s in sig]
                y = [raw[(task, k, mode, s)]["succ"] for s in sig]
                p = [yy / nn if nn else float("nan") for yy, nn in zip(y, n)]
                lo, hi = zip(*[wilson(yy, nn) for yy, nn in zip(y, n)])
                s50, beta, cens = fit_sigma50(sig, y, n)
                slow = [float(np.mean(raw[(task, k, mode, s)]["steps_succ"]) / cs["T_mean"])
                        if raw[(task, k, mode, s)]["steps_succ"] else float("nan") for s in sig]
                curves[f"{task}|{k}|{mode}"] = {"sigma": sig, "n": n, "succ": y, "pass": p, "ci_lo": list(lo),
                                                "ci_hi": list(hi), "sigma50": s50, "beta": beta, "censored": cens,
                                                "slowdown": slow,
                                                "skipped": [raw[(task, k, mode, s)]["skipped"] for s in sig],
                                                "not_entered": [raw[(task, k, mode, s)]["not_entered"] for s in sig]}
                row[f"pass0_{mode}"] = p[0]
                row[f"auc_{mode}"] = failure_auc(sig, p)
                row[f"sigma50_{mode}"] = s50
                row[f"sigma50_{mode}_censored"] = cens
                row[f"n_{mode}"] = min(n)
            rows.append(row)

    # within-task normalised shares (Panel B)
    for task in TASKS:
        tr = [r for r in rows if r["task"] == task]
        for key, src in (("share_w", "w_prm"), ("share_T", "T_k"), ("share_ou", "auc_ou_pos"), ("share_obs", "auc_obs")):
            tot = sum(r[src] for r in tr)
            for r in tr:
                r[key] = r[src] / tot if tot > 0 else float("nan")

    # cross-task correlations
    corr = {}
    ok = [r for r in rows if not math.isnan(r["w_prm"])]
    T = [r["T_k"] for r in ok]
    for xk in ("w_prm", "s_tortuosity", "share_w"):
        for yk in ("auc_ou_pos", "auc_ou_full", "auc_obs", "share_ou", "share_obs", "sigma50_ou_pos", "sigma50_obs"):
            x, y = [r[xk] for r in ok], [r[yk] for r in ok]
            if yk.startswith("sigma50"):     # larger threshold = easier -> flip sign so + means harder
                y = [-v for v in y]
            rho, p = spearman(x, y)
            prho, pp = partial_spearman(x, y, T)
            corr[f"{xk}__{yk}"] = {"spearman": rho, "p": p, "partial_T": prho, "partial_p": pp, "n": len(ok)}
    for yk in ("auc_ou_pos", "auc_obs"):
        rho, p = spearman(T, [r[yk] for r in ok])
        corr[f"T_k__{yk}"] = {"spearman": rho, "p": p, "n": len(ok)}
    simplex_corrected(rows, corr)
    return rows, curves, corr


def concordance(rows, xk, yk):
    """Within-task pairwise ranking agreement between xk and yk, with an exact permutation p-value
    (yk values permuted within each task; all prod(K_t!) permutations enumerated)."""
    from itertools import permutations, product
    groups = [[r for r in rows if r["task"] == t] for t in dict.fromkeys(r["task"] for r in rows)]
    groups = [g for g in groups if len(g) >= 2]

    def score(ys_per_group):
        c = d = 0
        for g, ys in zip(groups, ys_per_group):
            xs = [r[xk] for r in g]
            for i in range(len(g)):
                for j in range(i + 1, len(g)):
                    sx, sy = np.sign(xs[i] - xs[j]), np.sign(ys[i] - ys[j])
                    if sx == 0 or sy == 0:
                        continue
                    c += int(sx == sy)
                    d += int(sx != sy)
        return c, d

    obs_y = [[r[yk] for r in g] for g in groups]
    c, d = score(obs_y)
    rate = c / (c + d) if c + d else float("nan")
    perm_rates = []
    for combo in product(*[list(permutations(ys)) for ys in obs_y]):
        pc, pd = score(combo)
        perm_rates.append(pc / (pc + pd) if pc + pd else 0.0)
    perm_rates = np.asarray(perm_rates)
    return {"concordant": c, "discordant": d, "rate": rate,
            "perm_p": float(np.mean(perm_rates >= rate - 1e-12)), "n_perm": len(perm_rates)}


def simplex_corrected(rows, corr):
    """Remove the 1/K simplex confound: r = K * share (1.0 = uniform baseline within the task)."""
    for task in dict.fromkeys(r["task"] for r in rows):
        tr = [r for r in rows if r["task"] == task]
        K = len(tr)
        for r in tr:
            r["K_active"] = K
            for src, dst in (("share_w", "r_w"), ("share_T", "r_T"), ("share_ou", "r_ou"), ("share_obs", "r_obs")):
                r[dst] = K * r[src]
    ok = [r for r in rows if not math.isnan(r["w_prm"])]
    rT = [r["r_T"] for r in ok]
    sc = {}
    for yk in ("r_obs", "r_ou", "r_T"):
        x, y = [r["r_w"] for r in ok], [r[yk] for r in ok]
        rho, p = spearman(x, y)
        e = {"spearman": rho, "p": p, "n": len(ok)}
        if yk != "r_T":
            e["partial_rT"], e["partial_p"] = partial_spearman(x, y, rT)
        sc[f"r_w__{yk}"] = e
    for yk in ("share_obs", "share_ou", "share_T", "auc_ou_full"):
        c = concordance(ok, "w_prm", yk)
        sc[f"concordance_w__{yk}"] = c
    corr["simplex_corrected"] = sc


def sanity(rows, curves):
    bad = []
    for r in rows:
        for mode in [m for m in list(MODES) + list(CONTROLS) if f"{r['task']}|{r['stage']}|{m}" in curves]:
            c = curves[f"{r['task']}|{r['stage']}|{mode}"]
            if c["pass"][0] < 0.95 or c["n"][0] < 0.9 * N_SEEDS:
                bad.append((r["label"], mode, c["pass"][0], c["n"][0], c["skipped"][0], c["not_entered"][0]))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--n_seeds", type=int, default=N_SEEDS)
    ap.add_argument("--plot_only", action="store_true")
    ap.add_argument("--clean_only", action="store_true", help="only the clean-expert pass (T_k, DoF, sanity)")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.clean_only:
        with Pool(args.workers) as pool:
            clean = pool.map(clean_rollout, [(t, i) for t in TASKS for i in range(args.n_seeds)])
        for task, st in clean_stats(clean).items():
            print(f"{task:15s} full {st['full_success']}/{st['n']}",
                  {k: (s["entered"], s["completed"], round(s["T_mean"], 1), s["budget"]) for k, s in st["stages"].items()})
        return

    if not args.plot_only:
        prm = load_prm_weights()
        cstats, raw = run_experiment(args.workers, args.n_seeds)
        rows, curves, corr = analyse(cstats, raw, prm)
        bad = sanity(rows, curves)
        results = {"config": {"n_seeds": args.n_seeds, "action_repeat": ACTION_REPEAT, "ou_rho": OU_RHO,
                              "sigmas_act": SIGMAS_ACT, "sigmas_obs": SIGMAS_OBS,
                              "budget": f"max({BUDGET_MULT}*T_k, T_k+{BUDGET_MIN_EXTRA}) RL steps",
                              "env": {t: f"metaworld.{b}('{t}', seed=0).train_tasks[0:n_seeds]" for t, b in BENCHMARK.items()},
                              "obs_noise_slots": {t: v[3] for t, v in TASKS.items()}, "base_seed": BASE_SEED,
                              "controls": {m: {f"{t}|{k}": sl for (t, k), sl in tb.items()} for m, tb in CONTROLS.items()}},
                   "prm": prm, "clean": {t: {**v, "stages": {str(k): s for k, s in v["stages"].items()}}
                                         for t, v in cstats.items()},
                   "rows": rows, "curves": curves, "correlations": corr,
                   "sanity_failures": [list(b) for b in bad]}
        (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2))
        cols = ["task", "stage", "instruction", "w_prm", "s_tortuosity", "T_k", "dof_pos", "dof_full", "budget",
                "pass0_ou_pos", "auc_ou_pos", "sigma50_ou_pos", "sigma50_ou_pos_censored",
                "auc_ou_full", "sigma50_ou_full", "auc_obs", "sigma50_obs", "sigma50_obs_censored",
                "share_w", "share_T", "share_ou", "share_obs", "K_active", "r_w", "r_T", "r_ou", "r_obs",
                "auc_obs_target", "sigma50_obs_target", "auc_obs_goal", "sigma50_obs_goal", "n_ou_pos", "n_obs"]
        with open(OUT_DIR / "summary.csv", "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            wr.writeheader()
            for r in rows:
                wr.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()})
        print(f"[saved] {OUT_DIR / 'results.json'}, {OUT_DIR / 'summary.csv'}")
        if bad:
            print("[SANITY] sigma=0 pass < 95% (or too few isolated seeds):")
            for b in bad:
                print("   ", b)
    results = json.loads((OUT_DIR / "results.json").read_text())
    try:
        from prm.objective_difficulty_plot import make_report
    except ImportError:
        print("[plot] prm/objective_difficulty_plot.py not found; skipping figure")
        return
    make_report(results, OUT_DIR)


if __name__ == "__main__":
    main()
