"""[Optional diagnostic path] Collect RL hard negatives (episodes that fool g_phi) -> prm_data/stick-push-v2_rl_hn.npz.

Needs outputs of an earlier RL run (NOT required by the pure-offline training path):
  --rl_run_dir R2   an RL run (with snapshot.pt) trained with the old stick-push-v2_gphi_best.pt
  --gphi_ckpt       the g_phi being probed (default prm_ckpt/stick-push-v2_gphi_best.pt)
"""
import argparse, glob, sys, numpy as np, torch
sys.path[:0] = [".", "RL"]
from suite import metaworld as mw_suite
from prm.rl_rewarder import DifficultyPRMRewarder
from prm.script_utils import require_file, resolve_rl_run_dirs

ap = argparse.ArgumentParser()
ap.add_argument("--rl_run_dir", nargs=1, default=None, metavar="R2",
                help="default: last match of RL/exp_local/*/*prm_stick_push_diff_strict")
ap.add_argument("--gphi_ckpt", default="prm_ckpt/stick-push-v2_gphi_best.pt")
ap.add_argument("--ftheta_ckpt", default="prm_ckpt/stick-push-v2_ftheta_with_negproj.pt")
args = ap.parse_args()
require_file(args.gphi_ckpt, "train it with: python prm/train_gphi.py --task_name stick-push-v2")
require_file(args.ftheta_ckpt, "run prm/train_ftheta.py --task_name stick-push-v2 --include_neg_proj first")
require_file("prm_data/stick-push-v2_train.npz", "run prm/generate_stick_push_data.py first")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
r2 = resolve_rl_run_dirs(args.rl_run_dir, 1, required=True)[0]
ckpt = torch.load(f"{r2}/snapshot.pt", map_location=device, weights_only=False)
enc, act = ckpt["encoder"].to(device).eval(), ckpt["actor"].to(device).eval()
rw = DifficultyPRMRewarder(
    gphi_ckpt=args.gphi_ckpt,
    ftheta_ckpt=args.ftheta_ckpt,
    device=device, ema_alpha=0.7, fwd_frames=1, bwd_frames=2, fwd_done_frames=3,
)

env, _ = mw_suite.make("stick-push-v2", frame_stack=3, action_repeat=2, seed=100)
raw_env = env
while hasattr(raw_env, "_env"):
    raw_env = raw_env._env

z_list, er_list, ms_list = [], [], []
stds = [0.05, 0.1, 0.15, 0.2]
for ep in range(80):
    if len(z_list) >= 40: break
    ts = env.reset()
    raw_frames = [raw_env.render(offscreen=True, camera_name="corner")]
    assert raw_frames[0].shape == (480, 640, 3), raw_frames[0].shape
    er, ga, std = [], [], stds[ep % len(stds)]
    while not ts.last():
        with torch.no_grad():
            o = torch.as_tensor(ts.observation["pixels"], dtype=torch.float32, device=device).unsqueeze(0)
            d = act(enc(o), std)
            a = (d.sample() if hasattr(d, "sample") else d).cpu().numpy()[0]
        ts = env.step(np.clip(a, -1.0, 1.0).astype(np.float32))
        raw_frames.append(raw_env.render(offscreen=True, camera_name="corner"))
        er.append(float(ts.reward)); ga.append(float(ts.observation["goal_achieved"]))
    if sum(er) >= 150.0 or max(er) >= 3.2 or sum(ga) > 0: continue
    z = rw.clip_enc.encode_images(np.stack(raw_frames), batch_size=64)
    _, raw_p, _ = rw.g_phi(z.unsqueeze(0), rw.text_embs)
    st, _, _ = rw.sm.run_sequence(raw_p[0], z)
    ms = int(st.max().item())
    if ms >= 1 and z.shape == (64, 512):
        z_list.append(z.cpu().numpy().astype(np.float32))
        er_list.append(sum(er)); ms_list.append(ms)
        if len(z_list) % 10 == 0:
            print(f"[collected {len(z_list)}/40 at ep {ep+1}] envR={sum(er):.1f}, fooled={ms}", flush=True)

np.savez("prm_data/stick-push-v2_rl_hn.npz",
         z_seq=np.stack(z_list), stages=np.zeros((len(z_list), 64), dtype=np.int64),
         ep_types=np.array(["neg_rl_jitter"] * len(z_list)), env_rewards=np.array(er_list))
tr0 = np.load("prm_data/stick-push-v2_train.npz", allow_pickle=True)["z_seq"][:, 0]
hn0 = np.stack(z_list)[:, 0]
mA, mB = tr0.mean(0), hn0.mean(0)
w, mid = mA - mB, 0.5 * (mA + mB)
print(f"Saved {len(z_list)} HNs | fooled={np.bincount(ms_list, minlength=4).tolist()}")
print(f"t=0 align check: cos(A-B)={(tr0@hn0.T).mean():.5f} | sep={((tr0-mid)@w>0).mean()*100:.1f}%/{((hn0-mid)@w<0).mean()*100:.1f}%")
