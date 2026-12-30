#!/usr/bin/env python3
"""Offline check for the g_phi negative-augmentation ablation (stick-push-v2, paper Table 9).

Each g_phi checkpoint is run inside DifficultyPRMRewarder with the stick-push prm_diff f_theta and the paper's
stick-push state machine (EMA 0.5 on probabilities, 2 forward / 2 backward / 3 done frames, no done regression,
PBRS gamma 1.0), on stored CLIP embeddings. The CLIP encoder is bypassed: compute_episode_rewards() receives the
stored embeddings, so the g_phi -> state machine -> f_theta -> PBRS path is the one used during RL.

Reported per checkpoint:
  val split (stick-push-v2_val.npz + the val part of stick-push-v2_offline_aug.npz), per episode type:
      frame accuracy and macro-F1 of the state-machine stage, episodes whose stage ever exceeds the true stage
      ("false advance"), episodes that reach the done stage without a true done;
  stick-push-v2_rl_hn.npz (RL hard negatives, true stage always 0):
      fraction of frames / episodes with predicted stage >= 1, >= 2, = 3;
  progress P (P_end, P_max) and the episode's summed dense reward.

Example (checkpoints from prm/ablate_gphi_aug_v2.py --configs sub0_20 noneg):
    python prm/eval_gphi_negatives.py --data prm_data \\
        --gphi with_negatives=prm_ckpt/stick-push-v2_gphi_sub0_20_ztk.pt \\
               without_negatives=prm_ckpt/stick-push-v2_gphi_noneg_ztk.pt \\
        --ftheta prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark_v1w.pt \\
        --out reports/rq4/gphi_negatives_offline.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "RL"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from prm.rl_rewarder_v2 import DifficultyPRMRewarder  # noqa: E402

K = 4  # stick-push-v2 stages: 0, 1, 2 and done


def macro_f1(pred, gt):
    f = []
    for k in range(K):
        tp = ((pred == k) & (gt == k)).sum()
        fp = ((pred == k) & (gt != k)).sum()
        fn = ((pred != k) & (gt == k)).sum()
        if tp + fp + fn:
            f.append(2 * tp / max(2 * tp + fp + fn, 1))
    return float(np.mean(f))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path, help="directory with the stick-push-v2 .npz files")
    ap.add_argument("--gphi", nargs="+", required=True, help="one or more tag=path pairs")
    ap.add_argument("--ftheta", required=True, help="f_theta checkpoint (the prm_diff one used in RL)")
    ap.add_argument("--out", required=True, type=Path, help="output JSON")
    a = ap.parse_args()

    va = np.load(a.data / "stick-push-v2_val.npz", allow_pickle=False)
    aug = np.load(a.data / "stick-push-v2_offline_aug.npz", allow_pickle=False)
    hn = np.load(a.data / "stick-push-v2_rl_hn.npz", allow_pickle=False)
    sets = {
        "val": (np.concatenate([va["z_seq"], aug["z_va"]]), np.concatenate([va["stages"], aug["s_va"]]),
                np.concatenate([va["ep_types"].astype(str), aug["et_va"].astype(str)])),
        "rl_hn": (hn["z_seq"], hn["stages"], hn["ep_types"].astype(str)),
    }

    res = {"ftheta": Path(a.ftheta).name, "sm": "0.5/2/2/3/false", "rows": {}}
    for spec in a.gphi:
        tag, path = spec.split("=", 1)
        rw = DifficultyPRMRewarder(gphi_ckpt=path, ftheta_ckpt=a.ftheta, device="cpu", ema_alpha=0.5, fwd_frames=2,
                                   bwd_frames=2, gamma_pbrs=1.0, reward_scale=1.0, uniform_weights=False,
                                   suc_signal_scale=10.0, suc_scale_calib_episodes=100, min_suc_scale=0.05,
                                   fwd_done_frames=3, allow_done_regression=False, p_ema_alpha=1.0)
        rw.reconstruct_episode_frames = lambda px, init_frame=None: px  # pass the stored embedding through
        rw.clip_enc.encode_images = lambda z, batch_size=64: z
        row = {"path": Path(path).name, "stage_weights": [round(float(x), 4) for x in rw.stage_weights]}
        for sname, (Z, S, ET) in sets.items():
            per = []
            for i in range(len(Z)):
                z = torch.from_numpy(Z[i]).float()
                T = z.shape[0] - 1
                _, _, raw, _ = rw.compute_episode_rewards(z, np.zeros(T, np.float32), 10**7, False,
                                                          update_calib=False)
                d = rw.last_diag
                st = np.asarray(d["stages"]).reshape(-1)[: len(S[i])]
                per.append(dict(et=ET[i], pred=st, gt=S[i], P_end=float(d["P_end"]), P_max=float(d["P_max"]),
                                dense_sum=float(np.sum(raw))))
            out = {}
            for et in ["ALL"] + sorted(set(ET)):
                g = [p for p in per if et == "ALL" or p["et"] == et]
                pred = np.concatenate([p["pred"] for p in g])
                gt = np.concatenate([p["gt"] for p in g])
                out[et] = dict(
                    n=len(g),
                    frame_acc=float((pred == gt).mean()),
                    macro_f1=macro_f1(pred, gt),
                    ep_false_advance=float(np.mean([(p["pred"] > p["gt"]).any() for p in g])),
                    frames_over=float((pred > gt).mean()),
                    ep_false_done=float(np.mean([(p["pred"] == 3).any() and not (p["gt"] == 3).any() for p in g])),
                    ep_reach_ge1=float(np.mean([(p["pred"] >= 1).any() for p in g])),
                    ep_reach_ge2=float(np.mean([(p["pred"] >= 2).any() for p in g])),
                    frames_ge1=float((pred >= 1).mean()),
                    P_end=float(np.mean([p["P_end"] for p in g])),
                    P_max=float(np.mean([p["P_max"] for p in g])),
                    dense_sum=float(np.mean([p["dense_sum"] for p in g])),
                )
            row[sname] = out
        res["rows"][tag] = row
        print("%s  val macro-F1 %.4f acc %.4f | table_drag false advance %.2f | rl_hn frames>=1 %.3f "
              "ep>=1 %.2f ep>=2 %.2f P_max %.3f" % (
                  tag, row["val"]["ALL"]["macro_f1"], row["val"]["ALL"]["frame_acc"],
                  row["val"].get("neg_table_drag", {}).get("ep_false_advance", float("nan")),
                  row["rl_hn"]["ALL"]["frames_ge1"], row["rl_hn"]["ALL"]["ep_reach_ge1"],
                  row["rl_hn"]["ALL"]["ep_reach_ge2"], row["rl_hn"]["ALL"]["P_max"]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
