"""stick-push-v2: ablate which neg_table_drag subtypes to add when retraining g_phi.

Pure-offline main path (no RL run, no old g_phi needed) -> RL checkpoint stick-push-v2_gphi_sub0_20.pt:
    python prm/ablate_gphi_aug.py --skip_eval
      reads : prm_data/stick-push-v2_{train,val}.npz, prm_data/stick-push-v2_offline_aug.npz
              (the latter from prm/augment_and_retrain_gphi.py)
      writes: prm_ckpt/stick-push-v2_gphi_{sub0_20,sub02_40,sub02_20,all_24}.pt

Optional evaluation (skipped with --skip_eval, or when its inputs are missing):
    --hn_npz prm_data/stick-push-v2_rl_hn.npz      held-out RL hard negatives
    --rl_run_dir <R1_dir> <R2_dir>                 old RL runs with snapshot.pt (live R1/R2 rollouts)
    --base_ckpt / --aug_ckpt                       OLD and AUG_all60 baseline rows
"""
import argparse, glob, os, sys, numpy as np, torch, torch.nn.functional as F
from pathlib import Path
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path[:0] = [".", "RL"]
from prm.stage_detector import StageDetectorGPhi, StageStateMachine
from prm.train_gphi import load_npz_split, compute_class_weights, compute_macro_f1
from prm.script_utils import gphi_ckpt_template, require_file, resolve_rl_run_dirs

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--data_dir", default="prm_data")
ap.add_argument("--out_dir", default="prm_ckpt", help="where stick-push-v2_gphi_<name>.pt are written")
ap.add_argument("--configs", nargs="+", default=["sub0_20", "sub02_40", "sub02_20", "all_24"],
                help="subset of ablation configs to train (sub0_20 is the RL checkpoint)")
ap.add_argument("--base_ckpt", default=None,
                help="optional old g_phi: config/metadata source + OLD eval row. Default: built-in config.")
ap.add_argument("--aug_ckpt", default="prm_ckpt/stick-push-v2_gphi_aug.pt", help="AUG_all60 eval row (eval only)")
ap.add_argument("--ftheta_ckpt", default="prm_ckpt/stick-push-v2_ftheta_with_negproj.pt", help="eval only")
ap.add_argument("--hn_npz", default="prm_data/stick-push-v2_rl_hn.npz", help="eval only")
ap.add_argument("--rl_run_dir", nargs=2, default=None, metavar=("R1", "R2"),
                help="eval only. Default: last 2 of RL/exp_local/*/*prm_stick_push_diff_strict")
ap.add_argument("--skip_eval", action="store_true", help="train the ablation checkpoints only (pure offline)")
args = ap.parse_args()
DATA, OUT = Path(args.data_dir), Path(args.out_dir)
OUT.mkdir(parents=True, exist_ok=True)

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tr = load_npz_split(require_file(DATA / "stick-push-v2_train.npz", "run prm/generate_stick_push_data.py first"))
va = load_npz_split(require_file(DATA / "stick-push-v2_val.npz", "run prm/generate_stick_push_data.py first"))
aug = np.load(require_file(DATA / "stick-push-v2_offline_aug.npz", "run prm/augment_and_retrain_gphi.py --skip_eval first"),
              allow_pickle=True)
te = va["text_embs"].to(dev); K = te.shape[0]
ck0 = gphi_ckpt_template(args.base_ckpt, DATA / "stick-push-v2_train.npz", "stick-push-v2", device=dev)

# ---------------- optional evaluation setup ----------------
EVAL = not args.skip_eval
if EVAL:
    missing = [p for p in (args.hn_npz, args.ftheta_ckpt) if not Path(p).exists()]
    r_dirs = resolve_rl_run_dirs(args.rl_run_dir, 2)
    if missing or r_dirs is None:
        print(f"[skip] evaluation disabled (missing: {missing or ''}{' RL run dirs' if r_dirs is None else ''})", flush=True)
        EVAL = False

if EVAL:
    from suite import metaworld as mw_suite
    from prm.rl_rewarder import DifficultyPRMRewarder

    # 1. Cache identical Live R1 (6 eps) and Live R2 (4 eps) rollouts once
    def collect_live(ckpt_dir, n_eps, seed):
        ck = torch.load(f"{ckpt_dir}/snapshot.pt", map_location=dev, weights_only=False)
        enc, act = ck["encoder"].to(dev).eval(), ck["actor"].to(dev).eval()
        env, _ = mw_suite.make("stick-push-v2", frame_stack=3, action_repeat=2, seed=seed)
        eps = []
        for _ in range(n_eps):
            ts, px, ga = env.reset(), [], []
            while not ts.last():
                with torch.no_grad():
                    o = torch.as_tensor(ts.observation["pixels"], dtype=torch.float32, device=dev).unsqueeze(0)
                    a = act(enc(o), 0.1).mean.cpu().numpy()[0]
                ts = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
                px.append(ts.observation["pixels_large"]); ga.append(float(ts.observation["goal_achieved"]))
            eps.append((np.asarray(px), int(sum(ga) > 0)))
        return eps

    print("Caching live R1 & R2 rollouts...", flush=True)
    live_r1 = collect_live(r_dirs[0], 6, seed=1)
    live_r2 = collect_live(r_dirs[1], 4, seed=100)
    z_hn = torch.from_numpy(np.load(args.hn_npz)["z_seq"]).float().to(dev)
    # Any g_phi file works to build the rewarder: its weights are swapped per evaluate_ckpt() call.
    _proto = next((p for p in (args.base_ckpt, args.aug_ckpt) if p and Path(p).exists()), None)
    if _proto is None:
        _proto = OUT / "_ablate_proto_gphi.pt"
        torch.save({**ck0, "model_state_dict": StageDetectorGPhi(**ck0["config"]).state_dict()}, _proto)
    rw = DifficultyPRMRewarder(str(_proto), args.ftheta_ckpt,
                               device=dev, gamma_pbrs=1.0, ema_alpha=0.5, fwd_frames=2, bwd_frames=2, fwd_done_frames=3)

    # Pre-encode R1/R2 frames for fast raw_argmax inspection
    z_r1 = [rw.clip_enc.encode_images(rw.reconstruct_episode_frames(px), batch_size=64) for px, _ in live_r1]
    z_r2 = [rw.clip_enc.encode_images(rw.reconstruct_episode_frames(px), batch_size=64) for px, _ in live_r2]


def evaluate_ckpt(tag, state_dict):
    if not EVAL:
        return
    rw.g_phi.load_state_dict({k: v.to(dev) for k, v in state_dict.items()}); rw.g_phi.eval()
    sm = StageStateMachine(K, 0.5, 2, 2, False, 3)
    with torch.no_grad(): _, pr_hn, _ = rw.g_phi(z_hn, te)
    sts_hn = np.stack([sm.run_sequence(pr_hn[i], z_hn[i])[0].cpu().numpy() for i in range(len(z_hn))])
    ms_hn = sts_hn.max(axis=1)
    disc15 = 0.9 ** np.arange(63 - 15)

    r1_g15, r1_mid_raw, r1_s3 = [], [], 0
    for (px, g), z in zip(live_r1, z_r1):
        _, _, raw_r, _ = rw.compute_episode_rewards(px, np.zeros(len(px)), 0, False)
        with torch.no_grad(): arg = rw.g_phi(z.unsqueeze(0), te)[1][0].argmax(-1).cpu().numpy()
        if g:
            r1_g15.append(float((raw_r[15:] * disc15).sum()))
            r1_mid_raw.append(int(((arg[15:35] == 1) | (arg[15:35] == 2)).sum()))
            r1_s3 += int(rw.last_diag["max_stage"] == 3)
    r2_g15, r2_ms = [], []
    for px, _ in live_r2:
        _, _, raw_r, _ = rw.compute_episode_rewards(px, np.zeros(len(px)), 0, False)
        r2_g15.append(float((raw_r[15:] * disc15).sum()))
        r2_ms.append(rw.last_diag["max_stage"])
    n_suc = max(len(r1_g15), 1)
    g1, g2 = float(np.mean(r1_g15)), float(np.mean(r2_g15))
    print(f"{tag:10s} | HN_fp={((sts_hn>=1).mean()*100):4.1f}% S2={((ms_hn>=2).mean()*100):4.1f}% "
          f"| R1(g=1,{n_suc}): G15={g1:+.3f} mid12={np.mean(r1_mid_raw):4.1f}f S3={r1_s3}/{n_suc} "
          f"| R2(4): G15={g2:+.3f} ms={r2_ms} | Gap={g1-g2:+.3f}", flush=True)

# Baselines (eval only)
if EVAL and "model_state_dict" in ck0:
    evaluate_ckpt("OLD", ck0["model_state_dict"])
if EVAL and Path(args.aug_ckpt).exists():
    evaluate_ckpt("AUG_all60", torch.load(args.aug_ckpt, map_location=dev, weights_only=False)["model_state_dict"])

# Prepare subtype indices from already-collected offline_aug.npz
pos_idx = np.where(aug["et_tr"] == "expert_jitter")[0]
neg_idx = np.where(aug["et_tr"] == "neg_table_drag")[0]
sub0, sub1, sub2 = neg_idx[0::3], neg_idx[1::3], neg_idx[2::3]
va_pos = np.where(aug["et_va"] == "expert_jitter")[0]
va_neg = np.where(aug["et_va"] == "neg_table_drag")[0]

configs = {
    "sub0_20":  sub0,                                      # 20: low poke/jitter only
    "sub02_40": np.concatenate([sub0, sub2]),              # 40: drop sub1 full kettle-drag
    "sub02_20": np.concatenate([sub0[:10], sub2[:10]]),    # 20: balanced sub0+sub2
    "all_24":   np.concatenate([sub0[:8], sub1[:8], sub2[:8]]),  # 24: all 3 subtypes, light weight
}

z_va_all = torch.cat([va["z_seq"], torch.from_numpy(aug["z_va"]).float()], 0)
s_va_all = torch.cat([va["stages"], torch.from_numpy(aug["s_va"]).long()], 0)
et_va_all = np.concatenate([va["ep_types"].astype(str), aug["et_va"].astype(str)])

unknown = set(args.configs) - set(configs)
if unknown:
    sys.exit(f"[error] unknown --configs {sorted(unknown)}; choose from {list(configs)}")
configs = {k: v for k, v in configs.items() if k in args.configs}

for name, n_idx in configs.items():
    torch.manual_seed(42)
    sel = np.concatenate([pos_idx, n_idx])
    z_tr_c = torch.cat([tr["z_seq"], torch.from_numpy(aug["z_tr"][sel]).float()], 0)
    s_tr_c = torch.cat([tr["stages"], torch.from_numpy(aug["s_tr"][sel]).long()], 0)
    cw = compute_class_weights(s_tr_c, K).to(dev)
    mdl = StageDetectorGPhi(**ck0["config"]).to(dev)
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)
    loader = DataLoader(TensorDataset(z_tr_c, s_tr_c), batch_size=24, shuffle=True)
    best_sc, best_st, best_ep, best_f1 = -1e9, None, 0, 0.0
    for ep in range(1, 61):
        mdl.train()
        for zb, sb in loader:
            zb, sb = zb.to(dev), sb.to(dev)
            lg, _, _ = mdl(zb + torch.randn_like(zb) * 0.02, te)
            loss = F.cross_entropy(lg.reshape(-1, K), sb.reshape(-1), weight=cw)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0); opt.step()
        sched.step()
        if ep % 5 == 0 or ep >= 45:
            mdl.eval()
            with torch.no_grad(): _, pr, _ = mdl(z_va_all.to(dev), te)
            sm = StageStateMachine(K, 0.5, 2, 2, False, 3)
            pd = np.stack([sm.run_sequence(pr[i], z_va_all[i].to(dev))[0].cpu().numpy() for i in range(len(z_va_all))])
            f1, _ = compute_macro_f1(pd, s_va_all.numpy(), K)
            fp_old = max(float((pd[et_va_all == nt] >= 1).mean()) for nt in ("neg_empty_grasp", "neg_barehand_push"))
            sc = f1 - 0.5 * fp_old
            if sc > best_sc:
                best_sc, best_ep, best_f1 = sc, ep, f1
                best_st = {k: v.cpu().clone() for k, v in mdl.state_dict().items()}
    torch.save({**ck0, "model_state_dict": best_st, "best_epoch": best_ep, "val_macro_f1": best_f1},
               OUT / f"stick-push-v2_gphi_{name}.pt")
    print(f"Saved {OUT / f'stick-push-v2_gphi_{name}.pt'} (best_ep={best_ep}, ValMacroF1={best_f1:.4f})", flush=True)
    evaluate_ckpt(name, best_st)
