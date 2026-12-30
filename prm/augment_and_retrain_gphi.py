"""stick-push-v2: paired offline augmentation (expert_jitter + neg_table_drag) and g_phi retrain.

Pure-offline main path (no RL run, no old g_phi needed):
    python prm/augment_and_retrain_gphi.py --skip_eval
      reads : prm_data/stick-push-v2_{train,val}.npz            (prm/generate_stick_push_data.py)
      writes: prm_data/stick-push-v2_offline_aug.npz            (consumed by prm/ablate_gphi_aug.py)
              prm_ckpt/stick-push-v2_gphi_aug.pt                (trained from scratch, 60 epochs)

Optional evaluation (section 3, skipped with --skip_eval or when inputs are missing):
    --base_ckpt prm_ckpt/stick-push-v2_gphi_best.pt   OLD model for side-by-side comparison
    --hn_npz    prm_data/stick-push-v2_rl_hn.npz      held-out RL hard negatives (prm/collect_stick_push_hn.py)
    --rl_run_dir <R1_dir> <R2_dir>                    old RL runs with snapshot.pt (live rollouts)
"""
import argparse, glob, os, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path[:0] = [".", "RL"]
import metaworld
from metaworld.policies import SawyerStickPushV2Policy
from suite import metaworld as mw_suite
from prm.task_specs import TASK_SPECS, StickPushStageDetector
from prm.clip_encoder import CLIPViTB16Encoder
from prm.stage_detector import StageDetectorGPhi, StageStateMachine
from prm.train_gphi import load_npz_split, compute_class_weights, compute_macro_f1
from prm.rl_rewarder import DifficultyPRMRewarder
from prm.script_utils import gphi_ckpt_template, require_file, resolve_rl_run_dirs

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data_dir", default="prm_data")
ap.add_argument("--out_ckpt", default="prm_ckpt/stick-push-v2_gphi_aug.pt")
ap.add_argument("--base_ckpt", default=None,
                help="optional old g_phi; only its config/metadata are copied (training is from scratch) "
                     "and it is the OLD model in evaluation. Default: built-in config.")
ap.add_argument("--ftheta_ckpt", default="prm_ckpt/stick-push-v2_ftheta_with_negproj.pt", help="used by live eval only")
ap.add_argument("--hn_npz", default="prm_data/stick-push-v2_rl_hn.npz", help="used by eval only")
ap.add_argument("--rl_run_dir", nargs=2, default=None, metavar=("R1", "R2"),
                help="eval only: RL runs (real-success R1, table-drag R2). Default: last 2 of "
                     "RL/exp_local/*/*prm_stick_push_diff_strict")
ap.add_argument("--skip_eval", action="store_true", help="skip section 3 (pure offline)")
args = ap.parse_args()
DATA = Path(args.data_dir)
Path(args.out_ckpt).parent.mkdir(parents=True, exist_ok=True)
require_file(DATA / "stick-push-v2_train.npz", "run prm/generate_stick_push_data.py --splits train val first")
require_file(DATA / "stick-push-v2_val.npz", "run prm/generate_stick_push_data.py --splits train val first")

torch.manual_seed(42); np.random.seed(42)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def step_ar(env, act, repeat=2):
    act = np.clip(np.asarray(act, dtype=np.float32), -1.0, 1.0)
    suc = 0.0
    for _ in range(repeat):
        res = env.step(act)
        obs, info = res[0], res[-1]
        suc = max(suc, float(info.get("success", 0.0)))
    info = dict(info); info["success"] = suc
    return obs, info

def pd_act(hand, des, grip, p=10.0):
    a = np.zeros(4, dtype=np.float32)
    a[:3] = np.clip((des - hand) * p, -1.0, 1.0)
    a[3] = float(np.clip(grip, -1.0, 1.0))
    return a

def dz_stats(z):
    dz = z[:, 1:] - z[:, :-1]
    n = np.linalg.norm(dz, axis=-1)
    u = dz / np.clip(n[..., None], 1e-8, None)
    return float(n.mean()), float((u[:, 1:] * u[:, :-1]).sum(-1).mean())

def rollout_expert_jitter(env, policy, task, rng, cam):
    env.set_task(task)
    res = env.reset(); obs = res[0] if isinstance(res, tuple) else res
    det = StickPushStageDetector()
    curr = det.reset(obs, env)
    frames = [env.render(offscreen=True, camera_name=cam)]
    stages = [curr]
    xyz_sig = float(rng.uniform(0.22, 0.45))
    pre_steps = int(rng.integers(0, 6))
    prev_eps = np.zeros(3, dtype=np.float32)
    for t in range(63):
        raw = policy.get_action(obs).astype(np.float32)
        if t < pre_steps:
            act = rng.uniform(-0.8, 0.8, size=4).astype(np.float32)
        else:
            in_grasp = (curr == 0 and float(raw[3]) > 0.0)
            sig = xyz_sig * (0.28 if in_grasp else 1.0)
            eps = -0.35 * prev_eps + rng.normal(0.0, sig, size=3).astype(np.float32)
            prev_eps = eps
            act = raw.copy()
            act[:3] = raw[:3] * float(rng.uniform(0.8, 1.15)) + eps
            if curr == 0 and not in_grasp and np.linalg.norm(obs[:3] - obs[4:7]) > 0.06:
                act[3] = float(rng.uniform(-1.0, 1.0))
            elif curr >= 1 and rng.random() < 0.25:
                act[3] = float(np.clip(raw[3] + rng.normal(0.0, 0.15), 0.5, 1.0))
        obs, info = step_ar(env, act, repeat=2)
        curr = det.get_stage(obs, info)
        frames.append(env.render(offscreen=True, camera_name=cam))
        stages.append(curr)
    st = np.asarray(stages, dtype=np.int64)
    ok = (st[-1] == 3) and (st == 1).any() and (st == 2).any()
    return ok, np.stack(frames), st

def rollout_neg_table_drag(env, task, sub, rng, cam):
    env.set_task(task)
    res = env.reset(); obs = res[0] if isinstance(res, tuple) else res
    det = StickPushStageDetector()
    curr = det.reset(obs, env)
    s0, k0 = obs[4:7].copy(), obs[11:14].copy()
    frames = [env.render(offscreen=True, camera_name=cam)]
    stages = [curr]
    low_z = float(s0[2] + rng.uniform(-0.018, 0.002))
    stop_frac = float(rng.uniform(0.35, 0.85))
    mid_pt = s0 + stop_frac * (k0 - s0)
    mid_pt[2] = low_z
    switch_t = int(rng.integers(14, 28))
    prev_eps = np.zeros(3, dtype=np.float32)
    min_hs, max_ds = 1e9, 0.0
    for t in range(63):
        hand, stick, kettle = obs[:3], obs[4:7], obs[11:14]
        min_hs = min(min_hs, float(np.linalg.norm(hand - stick)))
        max_ds = max(max_ds, float(np.linalg.norm(stick - s0)))
        if sub == 0:  # Low stick poke & rapid gripper/xyz jitter
            des = np.array([stick[0], stick[1], low_z], dtype=np.float32) + rng.uniform(-0.04, 0.04, size=3).astype(np.float32)
            des[2] = min(des[2], float(s0[2] + 0.004))
            grip = 1.0 if (t % 2 == 0) else -1.0
        elif sub == 1:  # Table-level drag toward kettle without lifting
            if t < switch_t:
                des = np.array([stick[0] - 0.02, stick[1], low_z], dtype=np.float32)
                grip = float(rng.uniform(-0.5, 1.0))
            else:
                des = mid_pt + rng.uniform(-0.03, 0.03, size=3).astype(np.float32)
                des[2] = min(des[2], float(s0[2] + 0.003))
                grip = float(rng.uniform(0.2, 1.0))
        else:  # Bump stick then low jitter halfway to kettle
            if t < switch_t:
                des = np.array([stick[0], stick[1], low_z], dtype=np.float32)
                grip = 1.0 if (t % 3 != 0) else -1.0
            else:
                des = np.array([mid_pt[0], mid_pt[1], float(rng.uniform(0.005, 0.03))], dtype=np.float32)
                des[:2] += rng.uniform(-0.05, 0.05, size=2).astype(np.float32)
                grip = float(rng.uniform(-1.0, 1.0))
        act = pd_act(hand, des, grip, p=8.0)
        eps = -0.35 * prev_eps + rng.normal(0.0, 0.30, size=3).astype(np.float32)
        prev_eps = eps
        act[:3] += eps
        obs, info = step_ar(env, act, repeat=2)
        curr = det.get_stage(obs, info)
        frames.append(env.render(offscreen=True, camera_name=cam))
        stages.append(curr)
    st = np.asarray(stages, dtype=np.int64)
    ok = (st.max() == 0) and (min_hs < 0.065) and (sub == 0 or max_ds >= 0.015)
    return ok, np.stack(frames), st

def collect_split(env, policy, tasks, n_pos, n_neg, seed, enc, cam):
    rng = np.random.default_rng(seed)
    zs, sts, ets = [], [], []
    # Positives: expert_jitter
    cnt, tries = 0, 0
    while cnt < n_pos and tries < n_pos * 8:
        tries += 1
        ok, fr, st = rollout_expert_jitter(env, policy, tasks[int(rng.integers(len(tasks)))], rng, cam)
        if ok:
            zs.append(enc.encode_images(fr, batch_size=64).cpu().numpy().astype(np.float32))
            sts.append(st); ets.append("expert_jitter"); cnt += 1
    print(f"  collected expert_jitter: {cnt}/{n_pos} (tries={tries})", flush=True)
    # Negatives: neg_table_drag
    cnt, tries = 0, 0
    while cnt < n_neg and tries < n_neg * 8:
        tries += 1
        ok, fr, st = rollout_neg_table_drag(env, tasks[int(rng.integers(len(tasks)))], cnt % 3, rng, cam)
        if ok:
            zs.append(enc.encode_images(fr, batch_size=64).cpu().numpy().astype(np.float32))
            sts.append(st); ets.append("neg_table_drag"); cnt += 1
    print(f"  collected neg_table_drag: {cnt}/{n_neg} (tries={tries})", flush=True)
    return np.stack(zs), np.stack(sts), np.array(ets)

print("=== 1. Collecting Paired Offline Augmentation ===", flush=True)
spec = TASK_SPECS["stick-push-v2"]
mt1 = metaworld.MT1("stick-push-v2")
env_raw = mt1.train_classes["stick-push-v2"]()
policy = SawyerStickPushV2Policy()
clip_enc = CLIPViTB16Encoder(device=dev, model_name="ViT-B/16")

tr_tasks, va_tasks = mt1.train_tasks[:40], mt1.train_tasks[40:]
z_tr_aug, s_tr_aug, et_tr_aug = collect_split(env_raw, policy, tr_tasks, 60, 60, 2026, clip_enc, spec.camera_name)
z_va_aug, s_va_aug, et_va_aug = collect_split(env_raw, policy, va_tasks, 15, 15, 3026, clip_enc, spec.camera_name)
np.savez(DATA / "stick-push-v2_offline_aug.npz",
         z_tr=z_tr_aug, s_tr=s_tr_aug, et_tr=et_tr_aug,
         z_va=z_va_aug, s_va=s_va_aug, et_va=et_va_aug)

print("dz_stats | expert_jitter:", [round(x, 4) for x in dz_stats(z_tr_aug[et_tr_aug == "expert_jitter"])],
      "| neg_table_drag:", [round(x, 4) for x in dz_stats(z_tr_aug[et_tr_aug == "neg_table_drag"])], flush=True)

print("=== 2. Training g_phi_aug from scratch (60 epochs) ===", flush=True)
tr = load_npz_split(DATA / "stick-push-v2_train.npz")
va = load_npz_split(DATA / "stick-push-v2_val.npz")
te = va["text_embs"].to(dev); K = te.shape[0]

z_tr = torch.cat([tr["z_seq"], torch.from_numpy(z_tr_aug).float()], 0)
s_tr = torch.cat([tr["stages"], torch.from_numpy(s_tr_aug).long()], 0)
z_va = torch.cat([va["z_seq"], torch.from_numpy(z_va_aug).float()], 0)
s_va = torch.cat([va["stages"], torch.from_numpy(s_va_aug).long()], 0)
et_va = np.concatenate([va["ep_types"].astype(str), et_va_aug])

cw = compute_class_weights(s_tr, K).to(dev)
ck0 = gphi_ckpt_template(args.base_ckpt, DATA / "stick-push-v2_train.npz", "stick-push-v2", device=dev)
model = StageDetectorGPhi(**ck0["config"]).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
loader = DataLoader(TensorDataset(z_tr, s_tr), batch_size=24, shuffle=True)

best_sc, best_state, best_ep, best_f1 = -1e9, None, 0, 0.0
neg_types = ["neg_empty_grasp", "neg_barehand_push", "neg_table_drag"]
for ep in range(1, 61):
    model.train()
    for zb, sb in loader:
        zb, sb = zb.to(dev), sb.to(dev)
        lg, _, _ = model(zb + torch.randn_like(zb) * 0.02, te)
        loss = F.cross_entropy(lg.reshape(-1, K), sb.reshape(-1), weight=cw)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    sched.step()
    if ep % 5 == 0 or ep >= 40:
        model.eval()
        with torch.no_grad(): _, pr, _ = model(z_va.to(dev), te)
        sm = StageStateMachine(K, 0.5, 2, 2, False, 3)
        pd = np.stack([sm.run_sequence(pr[i], z_va[i].to(dev))[0].cpu().numpy() for i in range(len(z_va))])
        f1, _ = compute_macro_f1(pd, s_va.numpy(), K)
        fps = {nt: float((pd[et_va == nt] >= 1).mean()) for nt in neg_types}
        sc = f1 - 0.5 * max(fps.values())
        if sc > best_sc:
            best_sc, best_ep, best_f1 = sc, ep, f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep in (10, 20, 30, 45, 60):
            print(f"  ep{ep:02d} | ValMacroF1={f1:.4f} | FP empty={fps['neg_empty_grasp']*100:.1f}% bare={fps['neg_barehand_push']*100:.1f}% drag={fps['neg_table_drag']*100:.1f}%", flush=True)

torch.save({**ck0, "model_state_dict": best_state, "best_epoch": best_ep, "val_macro_f1": best_f1},
           args.out_ckpt)
print(f"Saved {args.out_ckpt} (best_ep={best_ep}, ValMacroF1={best_f1:.4f})", flush=True)

if args.skip_eval:
    print("[skip_eval] Done (pure offline). Next: python prm/ablate_gphi_aug.py --skip_eval", flush=True)
    sys.exit(0)

print("=== 3. Dual Blind Online Eval (Held-out R2 HNs + Live R2 + Live R1) ===", flush=True)
model.load_state_dict({k: v.to(dev) for k, v in best_state.items()}); model.eval()
eval_models = [("AUG", model)]
if "model_state_dict" in ck0:  # only when --base_ckpt was given
    old_m = StageDetectorGPhi(**ck0["config"]).to(dev); old_m.load_state_dict(ck0["model_state_dict"]); old_m.eval()
    eval_models.insert(0, ("OLD", old_m))
else:
    print("[skip] OLD comparison (no --base_ckpt)", flush=True)

# 3a. 40 held-out R2 jitter trajectories
z_hn = None
if Path(args.hn_npz).exists():
    z_hn = torch.from_numpy(np.load(args.hn_npz)["z_seq"]).float().to(dev)
else:
    print(f"[skip] 3a held-out HN eval: {args.hn_npz} not found (prm/collect_stick_push_hn.py)", flush=True)
sm_ev = StageStateMachine(K, 0.5, 2, 2, False, 3)
for tag, mdl in (eval_models if z_hn is not None else []):
    with torch.no_grad(): _, pr, _ = mdl(z_hn, te)
    sts = np.stack([sm_ev.run_sequence(pr[i], z_hn[i])[0].cpu().numpy() for i in range(len(z_hn))])
    ms = sts.max(axis=1)
    print(f"  R2_40HN {tag} | ep_fp={(ms>=1).mean()*100:5.1f}% | frame_fp={(sts>=1).mean()*100:5.1f}% | S2_ep={(ms>=2).mean()*100:5.1f}% | hist={np.bincount(ms, minlength=K).tolist()}")

# 3b. Live R1 & R2 with Physical Ground Truth
def eval_live(ckpt_dir, label, n_eps, seed):
    ck = torch.load(f"{ckpt_dir}/snapshot.pt", map_location=dev, weights_only=False)
    enc, act = ck["encoder"].to(dev).eval(), ck["actor"].to(dev).eval()
    env, _ = mw_suite.make("stick-push-v2", frame_stack=3, action_repeat=2, seed=seed)
    re = env
    while hasattr(re, "_env"): re = re._env
    rw_o = (DifficultyPRMRewarder(args.base_ckpt, args.ftheta_ckpt, device=dev, ema_alpha=0.5, fwd_frames=2, bwd_frames=2, fwd_done_frames=3)
            if args.base_ckpt else None)
    rw_a = DifficultyPRMRewarder(args.out_ckpt, args.ftheta_ckpt, device=dev, ema_alpha=0.5, fwd_frames=2, bwd_frames=2, fwd_done_frames=3)
    print(f"--- Live {label} ({n_eps} eps) ---")
    for ep in range(n_eps):
        ts = env.reset()
        det = StickPushStageDetector(); gt = [det.reset(re._get_obs(), re)]
        px, er, ga = [], [], []
        while not ts.last():
            with torch.no_grad():
                o = torch.as_tensor(ts.observation["pixels"], dtype=torch.float32, device=dev).unsqueeze(0)
                a = act(enc(o), 0.1).mean.cpu().numpy()[0]
            ts = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
            px.append(ts.observation["pixels_large"]); er.append(float(ts.reward)); ga.append(float(ts.observation["goal_achieved"]))
            gt.append(det.get_stage(re._get_obs(), {"success": float(ts.observation["goal_achieved"])}))
        px = np.asarray(px)
        if rw_o is not None:
            rw_o.compute_episode_rewards(px, np.zeros(len(px)), 0, False)
        rw_a.compute_episode_rewards(px, np.zeros(len(px)), 0, False)
        so = np.bincount(rw_o.last_diag["stages"], minlength=K).tolist() if rw_o is not None else "n/a"
        sa, sg = np.bincount(rw_a.last_diag["stages"], minlength=K).tolist(), np.bincount(gt, minlength=K).tolist()
        print(f"  ep{ep} | envR={sum(er):5.1f} g={int(sum(ga)>0)} | GT={sg} | OLD={so} | AUG={sa}")
        if ep < 2:
            print(f"      GT : {''.join(map(str, gt))}")
            print(f"      AUG: {''.join(map(str, rw_a.last_diag['stages']))}")

r_dirs = resolve_rl_run_dirs(args.rl_run_dir, 2)
if r_dirs is not None and require_file(args.ftheta_ckpt, "run prm/train_ftheta.py first"):
    eval_live(r_dirs[0], "R1 (Real Success)", 6, seed=1)
    eval_live(r_dirs[1], "R2 (Table Drag)",   4, seed=100)
