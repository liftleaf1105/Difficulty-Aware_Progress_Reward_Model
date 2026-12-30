from __future__ import annotations

import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import metaworld
from metaworld.policies import SawyerPlateSlideV2Policy
from metaworld.policies.policy import move

from prm.clip_encoder import CLIPViTB16Encoder
from prm.stage_detector import StageDetectorGPhi as LegacyStageDetectorGPhi
from prm.stage_detector_v2 import StageDetectorGPhi, StageStateMachine, compute_gphi_pointer_loss
from prm.task_specs import TASK_SPECS, PlateSlideStageDetector

TASK_NAME = "plate-slide-v2"
NUM_RL_STEPS = 63
ACTION_REPEAT = 2


def step_action_repeat(env, act, repeat=ACTION_REPEAT):
    obs, info = None, {}
    for _ in range(repeat):
        obs, _, _, info = env.step(act)
    return obs, info


def rollout_neg_miss_gate(env, policy, task, rng: np.random.Generator, camera_name: str):
    """
    Hard negative generator for plate-slide-v2:
      - Mode A (65%): angled_miss -> push the plate forcefully off-axis beside/into the side of the gate frame.
      - Mode B (35%): near_gate_deflect -> follow expert until right outside success_radius (0.085..0.13m),
                      then deflect hand laterally/hover near gate without pushing puck inside.
    Filtered strictly for: max(success) == 0 AND max_puck_displacement >= 0.035m.
    """
    for _attempt in range(25):
        env.set_task(task)
        obs0 = env.reset().copy()
        obs = obs0.copy()

        detector = PlateSlideStageDetector()
        s0 = detector.reset(obs0, env)
        puck_init = obs0[4:7].copy()
        target_pos = env._target_pos.copy()

        frames = [env.render(offscreen=True, camera_name=camera_name)]
        stages = [s0]
        obj_pos_list = [obs0[4:7].copy()]
        hand_pos_list = [obs0[:3].copy()]
        success_list = [0.0]

        mode = "angled_miss" if rng.random() < 0.65 else "near_gate_deflect"
        side = float(rng.choice([-1.0, 1.0]))
        lat_offset = side * float(rng.uniform(0.11, 0.20))
        y_target = float(target_pos[1]) + float(rng.uniform(-0.04, 0.05))
        miss_tgt = np.array([target_pos[0] + lat_offset, y_target, puck_init[2]], dtype=np.float32)

        push_dir = miss_tgt[:2] - puck_init[:2]
        push_dir = push_dir / max(float(np.linalg.norm(push_dir)), 1e-6)
        phase = 0

        deflect_dist = float(rng.uniform(0.088, 0.135))
        deflected = False
        deflect_pt = None

        for _rl_t in range(NUM_RL_STEPS):
            hand = obs[:3]
            puck = obs[4:7]
            if mode == "angled_miss":
                behind_xy = puck[:2] - push_dir * 0.055
                behind_pt = np.array([behind_xy[0], behind_xy[1], puck_init[2] + 0.012], dtype=np.float32)
                if phase == 0:
                    des = behind_pt + np.array([0.0, 0.0, 0.08], dtype=np.float32)
                    if np.linalg.norm(hand[:2] - behind_pt[:2]) < 0.035:
                        phase = 1
                elif phase == 1:
                    des = behind_pt
                    if np.linalg.norm(hand - behind_pt) < 0.03:
                        phase = 2
                else:
                    # Push diagonally toward miss_tgt and linger near gate edge
                    des = np.array([miss_tgt[0], miss_tgt[1], puck_init[2] + 0.015], dtype=np.float32)
                delta = move(hand, to_xyz=des, p=10.0) * float(rng.uniform(0.75, 1.0))
                act = np.clip(np.concatenate([delta, [-1.0]]), -1.0, 1.0)
            else:
                curr_dist = float(np.linalg.norm(puck - target_pos))
                if (not deflected) and curr_dist <= deflect_dist:
                    deflected = True
                    # Move hand near/over the gate edge sideways so scene looks close to Done without puck entering
                    deflect_pt = np.array(
                        [
                            target_pos[0] + side * float(rng.uniform(0.08, 0.15)),
                            target_pos[1] - float(rng.uniform(0.02, 0.07)),
                            puck_init[2] + float(rng.uniform(0.03, 0.09)),
                        ],
                        dtype=np.float32,
                    )
                if deflected:
                    delta = move(hand, to_xyz=deflect_pt, p=8.0)
                    act = np.clip(np.concatenate([delta, [-1.0]]), -1.0, 1.0)
                else:
                    act = np.clip(policy.get_action(obs), -1.0, 1.0)

            obs, info = step_action_repeat(env, act, repeat=ACTION_REPEAT)
            st = detector.get_stage(obs, info)
            frames.append(env.render(offscreen=True, camera_name=camera_name))
            stages.append(st)
            obj_pos_list.append(obs[4:7].copy())
            hand_pos_list.append(obs[:3].copy())
            success_list.append(float(info.get("success", 0.0)))

        obj_arr = np.asarray(obj_pos_list, dtype=np.float32)
        st_arr = np.asarray(stages, dtype=np.int64)
        suc_arr = np.asarray(success_list, dtype=np.float32)
        max_disp = float(np.linalg.norm(obj_arr - obj_arr[0], axis=-1).max())
        if suc_arr.max() == 0.0 and st_arr.max() < 2 and max_disp >= 0.035:
            return {
                "frames": np.asarray(frames, dtype=np.uint8),
                "stages": st_arr,
                "obj_pos": obj_arr,
                "hand_pos": np.asarray(hand_pos_list, dtype=np.float32),
                "target_pos": np.asarray(target_pos, dtype=np.float32),
                "success": suc_arr,
            }
    raise RuntimeError("Failed to generate valid neg_miss_gate episode after 25 attempts")


def build_v2_dataset(enc: CLIPViTB16Encoder, data_dir: Path):
    spec = TASK_SPECS[TASK_NAME]
    mt1 = metaworld.MT1(TASK_NAME)
    env = mt1.train_classes[TASK_NAME]()
    policy = SawyerPlateSlideV2Policy()

    splits = [
        ("train", list(range(0, 40)), 40, 2026),
        ("val", list(range(40, 50)), 10, 3026),
    ]
    out_paths = {}
    for split_name, task_ids, count, seed in splits:
        base_path = data_dir / f"{TASK_NAME}_{split_name}.npz"
        base = dict(np.load(base_path, allow_pickle=True))
        rng = np.random.default_rng(seed)

        z_new, st_new, obj_new, hand_new, tgt_new, suc_new, tid_new = [], [], [], [], [], [], []
        t0 = time.perf_counter()
        for i in range(count):
            tid = int(task_ids[i % len(task_ids)])
            ep = rollout_neg_miss_gate(env, policy, mt1.train_tasks[tid], rng, spec.camera_name)
            z = enc.encode_images(ep["frames"], batch_size=32).cpu().numpy().astype(np.float32)
            z_new.append(z)
            st_new.append(ep["stages"])
            obj_new.append(ep["obj_pos"])
            hand_new.append(ep["hand_pos"])
            tgt_new.append(ep["target_pos"])
            suc_new.append(ep["success"])
            tid_new.append(tid)

        st_stack = np.stack(st_new, axis=0)
        print(
            f"[{split_name:5s}] Generated {count} neg_miss_gate eps in {time.perf_counter()-t0:.1f}s | "
            f"frames(S0,S1,S2)={[int((st_stack==k).sum()) for k in range(3)]}"
        )

        merged = {
            "z_seq": np.concatenate([base["z_seq"], np.stack(z_new, axis=0)], axis=0),
            "stages": np.concatenate([base["stages"], st_stack], axis=0),
            "obj_pos": np.concatenate([base["obj_pos"], np.stack(obj_new, axis=0)], axis=0),
            "hand_pos": np.concatenate([base["hand_pos"], np.stack(hand_new, axis=0)], axis=0),
            "target_pos": np.concatenate([base["target_pos"], np.stack(tgt_new, axis=0)], axis=0),
            "success": np.concatenate([base["success"], np.stack(suc_new, axis=0)], axis=0),
            "ep_types": np.concatenate([base["ep_types"], np.asarray(["neg_miss_gate"] * count)], axis=0),
            "task_ids": np.concatenate([base["task_ids"], np.asarray(tid_new, dtype=np.int64)], axis=0),
            "text_embs": base["text_embs"],
            "instructions": base["instructions"],
        }
        out_path = data_dir / f"{TASK_NAME}_v2_{split_name}.npz"
        np.savez_compressed(out_path, **merged)
        out_paths[split_name] = out_path
        print(f"==> Saved {out_path} (total eps={len(merged['z_seq'])})")
    return out_paths


@torch.no_grad()
def eval_model(
    model,
    data: dict,
    device: torch.device,
    use_sm: bool = False,
    class_weights: torch.Tensor | None = None,
    include_pointer_loss: bool = False,
):
    model.eval()
    z = torch.from_numpy(data["z_seq"]).float().to(device)
    st_gt = torch.from_numpy(data["stages"]).long().to(device)
    text = torch.from_numpy(data["text_embs"]).float().to(device)
    if include_pointer_loss:
        logits, probs, _, pointer = model(z, text, return_pointer=True)
        pointer_loss, _ = compute_gphi_pointer_loss(
            pointer["attn_logits"], pointer["z_hat_tk_all"], z, st_gt
        )
        class_loss = F.cross_entropy(
            logits.reshape(-1, text.shape[0]),
            st_gt.reshape(-1),
            weight=class_weights,
            label_smoothing=0.02,
        )
    else:
        logits, probs, _ = model(z, text)
    if not use_sm:
        preds = logits.argmax(dim=-1).cpu().numpy()
    else:
        sm = StageStateMachine(
            num_stages=text.shape[0],
            ema_alpha=0.7,
            fwd_frames=1,
            bwd_frames=2,
            allow_done_regression=True,
            fwd_done_frames=3,
        )
        preds_list = []
        for i in range(z.shape[0]):
            st_p, _, _ = sm.run_sequence(probs[i], z[i])
            preds_list.append(st_p.cpu().numpy())
        preds = np.stack(preds_list, axis=0)

    # Macro F1
    f1s = []
    st_gt_np = st_gt.cpu().numpy()
    for k in range(text.shape[0]):
        tp = int(((preds == k) & (st_gt_np == k)).sum())
        fp = int(((preds == k) & (st_gt_np != k)).sum())
        fn = int(((preds != k) & (st_gt_np == k)).sum())
        f1s.append((2 * tp) / max(2 * tp + fp + fn, 1))
    macro_f1 = float(np.mean(f1s))
    acc = float((preds == st_gt_np).mean())

    ep_types = np.asarray([str(x) for x in data["ep_types"]])
    m_empty = ep_types == "neg_empty_push"
    m_miss = ep_types == "neg_miss_gate"
    m_stall = ep_types == "neg_partial_stall"

    empty_fp = float((preds[m_empty] > 0).mean()) if m_empty.any() else 0.0
    miss_done_frame_fp = float((preds[m_miss] == 2).mean()) if m_miss.any() else 0.0
    miss_done_ep_fp = float((preds[m_miss] == 2).any(axis=1).mean()) if m_miss.any() else 0.0
    stall_done_ep_fp = float((preds[m_stall] == 2).any(axis=1).mean()) if m_stall.any() else 0.0

    result = {
        "acc": acc,
        "macro_f1": macro_f1,
        "f1s": f1s,
        "empty_fp": empty_fp,
        "miss_done_frame_fp": miss_done_frame_fp,
        "miss_done_ep_fp": miss_done_ep_fp,
        "stall_done_ep_fp": stall_done_ep_fp,
    }
    if include_pointer_loss:
        result["classification_loss"] = float(class_loss.item())
        result["pointer_loss"] = float(pointer_loss.item())
    return result


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = ROOT_DIR / "prm_data"
    ckpt_dir = ROOT_DIR / "prm_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    enc = CLIPViTB16Encoder(device=device, model_name="ViT-B/16")
    paths = build_v2_dataset(enc, data_dir)
    del enc
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tr = dict(np.load(paths["train"], allow_pickle=True))
    va = dict(np.load(paths["val"], allow_pickle=True))

    # Baseline check: evaluate existing v1 g_phi on v2 val set (with neg_miss_gate)
    v1_ckpt_path = ckpt_dir / f"{TASK_NAME}_gphi_best.pt"
    if v1_ckpt_path.exists():
        v1_ckpt = torch.load(str(v1_ckpt_path), map_location=device, weights_only=False)
        v1_model = LegacyStageDetectorGPhi(**v1_ckpt["config"]).to(device)
        v1_model.load_state_dict(v1_ckpt["model_state_dict"])
        r_v1_raw = eval_model(v1_model, va, device, use_sm=False)
        r_v1_sm = eval_model(v1_model, va, device, use_sm=True)
        print("\n=== Baseline v1 g_phi on v2 Val (including neg_miss_gate) ===")
        print(f"  v1 RAW | acc={r_v1_raw['acc']*100:.2f}% | F1={r_v1_raw['macro_f1']:.4f} | empty_FP={r_v1_raw['empty_fp']*100:.1f}% | miss_Done_frame={r_v1_raw['miss_done_frame_fp']*100:.1f}% | miss_Done_ep={r_v1_raw['miss_done_ep_fp']*100:.0f}%")
        print(f"  v1 SM2 | acc={r_v1_sm['acc']*100:.2f}% | F1={r_v1_sm['macro_f1']:.4f} | empty_FP={r_v1_sm['empty_fp']*100:.1f}% | miss_Done_frame={r_v1_sm['miss_done_frame_fp']*100:.1f}% | miss_Done_ep={r_v1_sm['miss_done_ep_fp']*100:.0f}%\n")
    else:
        print(f"\n=== Skipping v1 baseline: checkpoint not found at {v1_ckpt_path} ===\n")

    # Train v2 g_phi
    K = tr["text_embs"].shape[0]
    embed_dim = tr["z_seq"].shape[-1]
    st_t = torch.from_numpy(tr["stages"]).long()
    counts = torch.bincount(st_t.reshape(-1), minlength=K).float()
    class_weights = (counts.sum() / (K * counts.clamp(min=1.0))).to(device)

    model = StageDetectorGPhi(embed_dim=embed_dim, hidden_dim=256, num_layers=2, dropout=0.15, init_temp=0.1).to(device)
    epochs = 80
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
    loader = DataLoader(TensorDataset(torch.from_numpy(tr["z_seq"]), st_t), batch_size=16, shuffle=True)
    text_tr = torch.from_numpy(tr["text_embs"]).to(device)

    best_score = -float("inf")
    best_ep = -1
    out_ckpt = ckpt_dir / f"{TASK_NAME}_gphi_ztk.pt"

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = tot_cls_loss = tot_pointer_loss = 0.0
        nb = 0
        for zb, stb in loader:
            zb, stb = zb.to(device), stb.to(device)
            zb = F.normalize(zb + torch.randn_like(zb) * 0.015, dim=-1, eps=1e-6)
            logits, _, _, pointer = model(zb, text_tr, return_pointer=True)
            classification_loss = F.cross_entropy(
                logits.reshape(-1, K),
                stb.reshape(-1),
                weight=class_weights,
                label_smoothing=0.02,
            )
            pointer_loss, _ = compute_gphi_pointer_loss(
                pointer["attn_logits"], pointer["z_hat_tk_all"], zb, stb
            )
            loss = classification_loss + pointer_loss
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tot_loss += loss.item()
            tot_cls_loss += classification_loss.item()
            tot_pointer_loss += pointer_loss.item()
            nb += 1
        scheduler.step()

        if ep == 1 or ep >= 15:
            vr = eval_model(
                model,
                va,
                device,
                use_sm=False,
                class_weights=class_weights,
                include_pointer_loss=True,
            )
            sel = -(vr["classification_loss"] + vr["pointer_loss"])
            mark = ""
            if sel > best_score:
                best_score, best_ep = sel, ep
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "config": {"embed_dim": embed_dim, "hidden_dim": 256, "num_layers": 2, "dropout": 0.15},
                        "task_name": TASK_NAME,
                        "instructions": [str(x) for x in tr["instructions"]],
                        "best_epoch": best_ep,
                        "val_macro_f1": vr["macro_f1"],
                        "val_miss_done_frame_fp": vr["miss_done_frame_fp"],
                        "pointer_supervision_version": 1,
                        "pointer_loss_version": 1,
                        "val_classification_loss": vr["classification_loss"],
                        "val_pointer_loss": vr["pointer_loss"],
                    },
                    out_ckpt,
                )
                mark = " <-- BEST"
            if ep == 1 or ep % 10 == 0 or ep == epochs:
                print(
                    f"Epoch {ep:03d}/{epochs} | loss={tot_loss/nb:.4f} "
                    f"(cls={tot_cls_loss/nb:.4f}, pointer={tot_pointer_loss/nb:.4f}) | "
                    f"val(cls={vr['classification_loss']:.4f}, pointer={vr['pointer_loss']:.4f}) | "
                    f"acc={vr['acc']*100:5.2f}% | "
                    f"F1={vr['macro_f1']:.4f} | empty_FP={vr['empty_fp']*100:4.1f}% | "
                    f"miss_Done={vr['miss_done_frame_fp']*100:4.1f}% (ep {vr['miss_done_ep_fp']*100:3.0f}%){mark}"
                )

    best_ckpt = torch.load(str(out_ckpt), map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    r_v2_raw = eval_model(model, va, device, use_sm=False)
    r_v2_sm = eval_model(model, va, device, use_sm=True)
    r_v2_pointer = eval_model(
        model,
        va,
        device,
        use_sm=False,
        class_weights=class_weights,
        include_pointer_loss=True,
    )
    print(f"\n=== Final v2 g_phi (best_ep={best_ep}) saved to {out_ckpt} ===")
    print(
        f"  Pointer validation | cls_loss={r_v2_pointer['classification_loss']:.4f} | "
        f"pointer_loss={r_v2_pointer['pointer_loss']:.4f}"
    )
    print(f"  v2 RAW | acc={r_v2_raw['acc']*100:.2f}% | F1={r_v2_raw['macro_f1']:.4f} | empty_FP={r_v2_raw['empty_fp']*100:.1f}% | miss_Done_frame={r_v2_raw['miss_done_frame_fp']*100:.1f}% | miss_Done_ep={r_v2_raw['miss_done_ep_fp']*100:.0f}%")
    print(f"  v2 SM2 | acc={r_v2_sm['acc']*100:.2f}% | F1={r_v2_sm['macro_f1']:.4f} | empty_FP={r_v2_sm['empty_fp']*100:.1f}% | miss_Done_frame={r_v2_sm['miss_done_frame_fp']*100:.1f}% | miss_Done_ep={r_v2_sm['miss_done_ep_fp']*100:.0f}% | stall_Done_ep={r_v2_sm['stall_done_ep_fp']*100:.0f}%")


if __name__ == "__main__":
    main()
