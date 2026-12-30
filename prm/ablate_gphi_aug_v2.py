"""stick-push-v2 (v2 pointer-supervised): ablate which neg_table_drag subtypes to add when retraining g_phi.

Pure-offline main path (no RL run, no old g_phi needed) -> RL checkpoint stick-push-v2_gphi_sub0_20_ztk.pt:
    python prm/ablate_gphi_aug_v2.py --skip_eval --configs sub0_20
      reads : prm_data/stick-push-v2_{train,val}.npz, prm_data/stick-push-v2_offline_aug.npz
              (the latter from prm/augment_and_retrain_gphi_v2.py --skip_eval)
      writes: prm_ckpt/stick-push-v2_gphi_{sub0_20,sub02_40,sub02_20,all_24}_ztk.pt

Negative-augmentation ablation (paper Table 9): the same training without any neg_table_drag negatives
    python prm/ablate_gphi_aug_v2.py --skip_eval --configs noneg
      writes: prm_ckpt/stick-push-v2_gphi_noneg_ztk.pt

Optional evaluation (skipped with --skip_eval, or when its inputs are missing):
    --hn_npz prm_data/stick-push-v2_rl_hn.npz      held-out RL hard negatives
    --rl_run_dir <R1_dir> <R2_dir>                 old RL runs with snapshot.pt (live R1/R2 rollouts)
    --base_ckpt / --aug_ckpt                       OLD and AUG_all60 baseline rows
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from prm.script_utils import gphi_ckpt_template, require_file, resolve_rl_run_dirs
from prm.stage_detector_v2 import (
    StageDetectorGPhi,
    StageStateMachine,
    compute_gphi_pointer_loss,
)
from prm.train_gphi_v2 import compute_class_weights, compute_macro_f1, load_npz_split

TASK_NAME = "stick-push-v2"


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data_dir", default="prm_data")
    ap.add_argument("--out_dir", default="prm_ckpt", help="where stick-push-v2_gphi_<name>_ztk.pt are written")
    ap.add_argument("--configs", nargs="+", default=["sub0_20", "sub02_40", "sub02_20", "all_24"],
                    help="subset of ablation configs to train (sub0_20 is the RL checkpoint; noneg is the "
                         "no-negatives ablation, not trained by default)")
    ap.add_argument("--base_ckpt", default=None,
                    help="optional old g_phi: config/metadata source + OLD eval row. Default: built-in config.")
    ap.add_argument("--aug_ckpt", default=f"prm_ckpt/{TASK_NAME}_gphi_aug_ztk.pt", help="AUG_all60 eval row (eval only)")
    ap.add_argument("--ftheta_ckpt", default=f"prm_ckpt/{TASK_NAME}_ftheta_with_negproj_gphi_ztk_Lstark.pt", help="eval only")
    ap.add_argument("--hn_npz", default=f"prm_data/{TASK_NAME}_rl_hn.npz", help="eval only")
    ap.add_argument("--rl_run_dir", nargs=2, default=None, metavar=("R1", "R2"),
                    help="eval only. Default: last 2 of RL/exp_local/*/*prm_stick_push_diff_strict")
    ap.add_argument("--skip_eval", action="store_true", help="train the ablation checkpoints only (pure offline)")
    ap.add_argument("--seed", type=int, default=42, help="training seed (42 trained the checkpoints used in the paper)")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lambda_ptr", type=float, default=1.0)
    return ap.parse_args()


def main():
    args = parse_args()
    DATA, OUT = Path(args.data_dir), Path(args.out_dir)
    OUT.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr = load_npz_split(require_file(DATA / f"{TASK_NAME}_train.npz", "run prm/generate_stick_push_data.py first"))
    va = load_npz_split(require_file(DATA / f"{TASK_NAME}_val.npz", "run prm/generate_stick_push_data.py first"))
    aug = np.load(
        require_file(DATA / f"{TASK_NAME}_offline_aug.npz", "run prm/augment_and_retrain_gphi_v2.py --skip_eval first"),
        allow_pickle=True,
    )
    te = va["text_embs"].to(dev)
    K = te.shape[0]
    ck0 = gphi_ckpt_template(args.base_ckpt, DATA / f"{TASK_NAME}_train.npz", TASK_NAME, device=dev)
    model_cfg = dict(ck0["config"])

    # ---------------- optional evaluation setup ----------------
    EVAL = not args.skip_eval
    r_dirs = None
    if EVAL:
        missing = [p for p in (args.hn_npz, args.ftheta_ckpt) if not Path(p).exists()]
        r_dirs = resolve_rl_run_dirs(args.rl_run_dir, 2)
        if missing or r_dirs is None:
            print(f"[skip] evaluation disabled (missing: {missing or ''}{' RL run dirs' if r_dirs is None else ''})", flush=True)
            EVAL = False

    live_r1 = live_r2 = z_r1 = z_r2 = z_hn = None
    if EVAL:
        from suite import metaworld as mw_suite
        from prm.rl_rewarder_v2 import DifficultyPRMRewarder

        def collect_live(ckpt_dir: Path, n_eps: int, seed: int):
            ck = torch.load(f"{ckpt_dir}/snapshot.pt", map_location=dev, weights_only=False)
            enc, act = ck["encoder"].to(dev).eval(), ck["actor"].to(dev).eval()
            env, _ = mw_suite.make(TASK_NAME, frame_stack=3, action_repeat=2, seed=seed)
            eps = []
            for _ in range(n_eps):
                ts, px, ga = env.reset(), [], []
                while not ts.last():
                    with torch.no_grad():
                        o = torch.as_tensor(ts.observation["pixels"], dtype=torch.float32, device=dev).unsqueeze(0)
                        a = act(enc(o), 0.1).mean.cpu().numpy()[0]
                    ts = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
                    px.append(ts.observation["pixels_large"])
                    ga.append(float(ts.observation["goal_achieved"]))
                eps.append((np.asarray(px), int(sum(ga) > 0)))
            return eps

        print("Caching live R1 & R2 rollouts...", flush=True)
        live_r1 = collect_live(r_dirs[0], 6, seed=1)
        live_r2 = collect_live(r_dirs[1], 4, seed=100)
        z_hn = torch.from_numpy(np.load(args.hn_npz)["z_seq"]).float().to(dev)

    def evaluate_saved_ckpt(tag: str, gphi_path: Path):
        if not EVAL:
            return
        from prm.rl_rewarder_v2 import DifficultyPRMRewarder

        rw = DifficultyPRMRewarder(
            gphi_ckpt=gphi_path,
            ftheta_ckpt=args.ftheta_ckpt,
            device=str(dev),
            gamma_pbrs=1.0,
            ema_alpha=0.5,
            fwd_frames=2,
            bwd_frames=2,
            fwd_done_frames=3,
        )
        nonlocal z_r1, z_r2
        if z_r1 is None:
            z_r1 = [rw.clip_enc.encode_images(rw.reconstruct_episode_frames(px), batch_size=64) for px, _ in live_r1]
            z_r2 = [rw.clip_enc.encode_images(rw.reconstruct_episode_frames(px), batch_size=64) for px, _ in live_r2]

        sm = StageStateMachine(K, 0.5, 2, 2, False, 3)
        with torch.no_grad():
            _, pr_hn, _ = rw.g_phi(z_hn, te)
        sts_hn = np.stack([sm.run_sequence(pr_hn[i], z_hn[i])[0].cpu().numpy() for i in range(len(z_hn))])
        ms_hn = sts_hn.max(axis=1)
        disc15 = 0.9 ** np.arange(63 - 15)

        r1_g15, r1_mid_raw, r1_s3 = [], [], 0
        for (px, g), z in zip(live_r1, z_r1):
            _, _, raw_r, _ = rw.compute_episode_rewards(px, np.zeros(len(px)), 0, False)
            with torch.no_grad():
                arg = rw.g_phi(z.unsqueeze(0), te)[1][0].argmax(-1).cpu().numpy()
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
        print(
            f"{tag:12s} | HN_fp={((sts_hn>=1).mean()*100):4.1f}% S2={((ms_hn>=2).mean()*100):4.1f}% "
            f"| R1(g=1,{n_suc}): G15={g1:+.3f} mid12={np.mean(r1_mid_raw):4.1f}f S3={r1_s3}/{n_suc} "
            f"| R2(4): G15={g2:+.3f} ms={r2_ms} | Gap={g1-g2:+.3f}",
            flush=True,
        )

    if EVAL and args.base_ckpt and Path(args.base_ckpt).exists():
        evaluate_saved_ckpt("OLD", Path(args.base_ckpt))
    if EVAL and Path(args.aug_ckpt).exists():
        evaluate_saved_ckpt("AUG_all60", Path(args.aug_ckpt))

    pos_idx = np.where(aug["et_tr"] == "expert_jitter")[0]
    neg_idx = np.where(aug["et_tr"] == "neg_table_drag")[0]
    sub0, sub1, sub2 = neg_idx[0::3], neg_idx[1::3], neg_idx[2::3]

    configs = {
        "sub0_20": sub0,
        "sub02_40": np.concatenate([sub0, sub2]),
        "sub02_20": np.concatenate([sub0[:10], sub2[:10]]),
        "all_24": np.concatenate([sub0[:8], sub1[:8], sub2[:8]]),
        "noneg": neg_idx[:0],  # no neg_table_drag negatives; everything else as sub0_20
    }

    unknown = set(args.configs) - set(configs)
    if unknown:
        sys.exit(f"[error] unknown --configs {sorted(unknown)}; choose from {list(configs)}")
    configs = {k: v for k, v in configs.items() if k in args.configs}

    z_va_all = torch.cat([va["z_seq"], torch.from_numpy(aug["z_va"]).float()], 0)
    s_va_all = torch.cat([va["stages"], torch.from_numpy(aug["s_va"]).long()], 0)
    et_va_all = np.concatenate([va["ep_types"].astype(str), aug["et_va"].astype(str)])
    z_va_dev = z_va_all.to(dev)
    s_va_dev = s_va_all.to(dev)
    s_va_np = s_va_all.numpy()

    for name, n_idx in configs.items():
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        sel = np.concatenate([pos_idx, n_idx])
        z_tr_c = torch.cat([tr["z_seq"], torch.from_numpy(aug["z_tr"][sel]).float()], 0)
        s_tr_c = torch.cat([tr["stages"], torch.from_numpy(aug["s_tr"][sel]).long()], 0)
        cw = compute_class_weights(s_tr_c, K).to(dev)
        mdl = StageDetectorGPhi(**model_cfg).to(dev)
        opt = torch.optim.AdamW(mdl.parameters(), lr=args.lr, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
        loader = DataLoader(TensorDataset(z_tr_c, s_tr_c), batch_size=args.batch_size, shuffle=True)

        out_path = OUT / f"{TASK_NAME}_gphi_{name}_ztk.pt"
        best_sc, best_st, best_ep, best_meta = -float("inf"), None, -1, {}

        for ep in range(1, args.epochs + 1):
            mdl.train()
            for zb, sb in loader:
                zb, sb = zb.to(dev), sb.to(dev)
                zb = F.normalize(zb + torch.randn_like(zb) * 0.02, dim=-1, eps=1e-6)
                lg, _, _, pointer = mdl(zb, te, return_pointer=True)
                cls_loss = F.cross_entropy(lg.reshape(-1, K), sb.reshape(-1), weight=cw, label_smoothing=0.02)
                ptr_loss, _ = compute_gphi_pointer_loss(pointer["attn_logits"], pointer["z_hat_tk_all"], zb, sb)
                loss = cls_loss + args.lambda_ptr * ptr_loss
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
            sched.step()

            if ep == 1 or ep % 5 == 0 or ep >= 15:
                mdl.eval()
                with torch.no_grad():
                    val_lg, val_pr, _, val_ptr = mdl(z_va_dev, te, return_pointer=True)
                    val_cls = float(
                        F.cross_entropy(val_lg.reshape(-1, K), s_va_dev.reshape(-1), weight=cw, label_smoothing=0.02).item()
                    )
                    val_ptr_t, _ = compute_gphi_pointer_loss(
                        val_ptr["attn_logits"], val_ptr["z_hat_tk_all"], z_va_dev, s_va_dev
                    )
                    val_ptr_loss = float(val_ptr_t.item())
                sm = StageStateMachine(K, 0.5, 2, 2, False, 3)
                pd = np.stack([sm.run_sequence(val_pr[i], z_va_dev[i])[0].cpu().numpy() for i in range(len(z_va_all))])
                f1, _ = compute_macro_f1(pd, s_va_np, K)
                fp_old = max(float((pd[et_va_all == nt] >= 1).mean()) for nt in ("neg_empty_grasp", "neg_barehand_push"))
                sc = -(val_cls + args.lambda_ptr * val_ptr_loss)
                if sc > best_sc:
                    best_sc, best_ep = sc, ep
                    best_st = {k: v.cpu().clone() for k, v in mdl.state_dict().items()}
                    best_meta = {
                        "val_macro_f1": f1,
                        "val_fp_old": fp_old,
                        "val_classification_loss": val_cls,
                        "val_pointer_loss": val_ptr_loss,
                    }

        torch.save(
            {
                "model_state_dict": best_st,
                "config": model_cfg,
                "task_name": TASK_NAME,
                "num_stages": K,
                "instructions": tr["instructions"],
                "neg_subset": name,
                "best_epoch": best_ep,
                "val_macro_f1": best_meta["val_macro_f1"],
                "pointer_supervision_version": 1,
                "pointer_loss_version": 1,
                "val_classification_loss": best_meta["val_classification_loss"],
                "val_pointer_loss": best_meta["val_pointer_loss"],
            },
            out_path,
        )
        print(
            f"Saved {out_path} (best_ep={best_ep}, ValMacroF1={best_meta['val_macro_f1']:.4f}, "
            f"fp_old={best_meta['val_fp_old']*100:.1f}%, cls={best_meta['val_classification_loss']:.4f}, "
            f"ptr={best_meta['val_pointer_loss']:.4f})",
            flush=True,
        )
        evaluate_saved_ckpt(name, out_path)


if __name__ == "__main__":
    main()
