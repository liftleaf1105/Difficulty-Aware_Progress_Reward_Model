from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(ROOT_DIR / "RL"))

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from prm.stage_detector_v2 import (
    StageDetectorGPhi,
    StageStateMachine,
    compute_gphi_pointer_loss,
)

# Checkpoint-selection penalties per task (used when --selection_mode f1):
#   fp_frame_rate   : fraction of frames predicted at stage >= 1 (for ep_types whose GT never leaves S0)
#   false_done_rate : fraction of frames predicted as Done (stage == K - 1) while GT is not Done
SELECTION_PENALTIES: dict[str, list[tuple[str, str, float]]] = {
    "plate-slide-v2": [
        ("neg_empty_push", "fp_frame_rate", 0.5),
        ("neg_partial_stall", "false_done_rate", 0.5),
    ],
    "stick-push-v2": [
        ("neg_empty_grasp", "fp_frame_rate", 0.5),
        ("neg_barehand_push", "fp_frame_rate", 0.5),
        ("neg_partial_stall", "false_done_rate", 0.5),
    ],
    "basketball-v3": [
        ("neg_empty_grasp", "fp_frame_rate", 0.5),
        ("neg_empty_hoop", "fp_frame_rate", 0.5),
        ("neg_partial_stall", "false_done_rate", 0.5),
    ],
    "door-open-v2": [
        ("neg_empty_pull", "fp_frame_rate", 0.5),
        ("neg_low_near_door", "fp_frame_rate", 0.5),
        ("neg_partial_stall", "false_done_rate", 0.5),
    ],
}


def load_npz_split(path: Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {
        "z_seq": torch.from_numpy(data["z_seq"]).float(),          # (N, T, 512)
        "stages": torch.from_numpy(data["stages"]).long(),         # (N, T)
        "text_embs": torch.from_numpy(data["text_embs"]).float(),  # (K, 512)
        "ep_types": np.asarray([str(e) for e in data["ep_types"]]),
        "instructions": [str(s) for s in data["instructions"]],
    }


def ordered_ep_types(ep_types: np.ndarray) -> list[str]:
    """Unique ep_types in first-appearance order, experts first."""
    seen = list(dict.fromkeys(str(e) for e in ep_types))
    return [e for e in seen if e.startswith("expert")] + [e for e in seen if not e.startswith("expert")]


def compute_class_weights(stages: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(stages.reshape(-1), minlength=num_classes).float().clamp(min=1.0)
    # Sqrt inverse frequency: balances stages without over-penalizing S0 negatives
    inv = torch.sqrt(counts.sum() / (num_classes * counts))
    return inv / inv.mean()


def compute_macro_f1(preds: np.ndarray, targets: np.ndarray, num_classes: int) -> tuple[float, list[float]]:
    f1s = []
    for c in range(num_classes):
        tp = np.sum((preds == c) & (targets == c))
        fp = np.sum((preds == c) & (targets != c))
        fn = np.sum((preds != c) & (targets == c))
        denom = 2 * tp + fp + fn
        f1s.append(float(2 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)), f1s


def first_occurrence(seq: np.ndarray, target_stage: int) -> int | None:
    idx = np.where(seq >= target_stage)[0]
    return int(idx[0]) if len(idx) > 0 else None


@torch.no_grad()
def evaluate_detailed(
    model: StageDetectorGPhi,
    val_data: dict,
    device: torch.device,
    use_state_machine: bool = False,
    ema_alpha: float = 0.5,
    fwd_frames: int = 2,
    bwd_frames: int = 3,
    fwd_done_frames: int | None = None,
    allow_done_regression: bool = False,
    class_weights: torch.Tensor | None = None,
    include_pointer_loss: bool = False,
) -> dict:
    model.eval()
    z_seq = val_data["z_seq"].to(device)
    st_gt_t = val_data["stages"].to(device)
    gt_stages = val_data["stages"].numpy()
    text_embs = val_data["text_embs"].to(device)
    ep_types = val_data["ep_types"]
    N, _, _ = z_seq.shape
    K = text_embs.shape[0]
    done = K - 1

    if include_pointer_loss:
        logits, raw_probs, _, pointer = model(z_seq, text_embs, return_pointer=True)
        pointer_loss, ptr_metrics = compute_gphi_pointer_loss(
            pointer["attn_logits"], pointer["z_hat_tk_all"], z_seq, st_gt_t
        )
        cls_loss = F.cross_entropy(
            logits.reshape(-1, K),
            st_gt_t.reshape(-1),
            weight=class_weights,
            label_smoothing=0.02,
        )
        loss = float(cls_loss.item())
    else:
        logits, raw_probs, _ = model(z_seq, text_embs)
        pointer_loss = None
        ptr_metrics = None
        loss = float(F.cross_entropy(logits.reshape(-1, K), st_gt_t.reshape(-1)).item())

    if not use_state_machine:
        pred_stages = raw_probs.argmax(dim=-1).cpu().numpy()
    else:
        sm = StageStateMachine(
            num_stages=K,
            ema_alpha=ema_alpha,
            fwd_frames=fwd_frames,
            bwd_frames=bwd_frames,
            allow_done_regression=allow_done_regression,
            fwd_done_frames=fwd_done_frames,
        )
        preds_list = []
        for i in range(N):
            st_i, _, _ = sm.run_sequence(raw_probs[i], z_seq[i])
            preds_list.append(st_i.cpu().numpy())
        pred_stages = np.stack(preds_list, axis=0)

    overall_acc = float((pred_stages == gt_stages).mean())
    macro_f1, per_class_f1 = compute_macro_f1(pred_stages.reshape(-1), gt_stages.reshape(-1), K)

    by_type = {}
    for et in ordered_ep_types(ep_types):
        mask = ep_types == et
        p_sub = pred_stages[mask]
        g_sub = gt_stages[mask]
        entry = {
            "n_eps": int(mask.sum()),
            "frame_acc": float((p_sub == g_sub).mean()),
            "gt_max_stage": int(g_sub.max()),
        }
        if et.startswith("expert"):
            trans = {}
            for k in range(1, K):
                errs, miss = [], 0
                for p_ep, g_ep in zip(p_sub, g_sub):
                    gk, pk = first_occurrence(g_ep, k), first_occurrence(p_ep, k)
                    if gk is None:
                        continue
                    if pk is None:
                        miss += 1
                    else:
                        errs.append(pk - gk)
                trans[k] = {
                    "mae": float(np.mean(np.abs(errs))) if errs else -1.0,
                    "bias": float(np.mean(errs)) if errs else 0.0,
                    "miss": miss,
                }
            entry["trans"] = trans
        else:
            entry["fp_frame_rate"] = float((p_sub >= 1).mean())
            entry["fp_eps"] = int((p_sub.max(axis=1) >= 1).sum())
            entry["over_rate"] = float((p_sub > g_sub).mean())
            false_done = (p_sub == done) & (g_sub != done)
            entry["false_done_rate"] = float(false_done.mean())
            entry["false_done_eps"] = int(false_done.any(axis=1).sum())
        by_type[et] = entry

    result = {
        "loss": loss,
        "overall_acc": overall_acc,
        "macro_f1": macro_f1,
        "per_class_f1": per_class_f1,
        "by_type": by_type,
        "K": K,
    }
    if include_pointer_loss and pointer_loss is not None and ptr_metrics is not None:
        result["classification_loss"] = float(loss)
        result["pointer_loss"] = float(pointer_loss.item())
        result["l_ptr"] = ptr_metrics["l_ptr"]
        result["l_anchor"] = ptr_metrics["l_anchor"]
        result["l_cos"] = ptr_metrics["l_cos"]
    return result


def f1_selection_score(res: dict, task_name: str) -> tuple[float, dict]:
    score = res["macro_f1"]
    parts = {}
    for et, metric, wgt in SELECTION_PENALTIES.get(task_name, []):
        if et in res["by_type"]:
            val = res["by_type"][et][metric]
            score -= wgt * val
            parts[f"{et}:{metric}"] = val
    return score, parts


def print_report(title: str, res: dict):
    K = res["K"]
    f1_str = ", ".join(f"S{k}:{v:.3f}" for k, v in enumerate(res["per_class_f1"]))
    print(f"\n=== {title} ===")
    extra_loss = ""
    if "pointer_loss" in res:
        extra_loss = (
            f" | cls_loss={res['classification_loss']:.4f} | "
            f"ptr_loss={res['pointer_loss']:.4f} (l_ptr={res['l_ptr']:.4f}, l_anc={res['l_anchor']:.4f})"
        )
    print(f"Stage Acc: {res['overall_acc']*100:.2f}% | Macro F1: {res['macro_f1']:.4f} ({f1_str}){extra_loss}")
    for et, m in res["by_type"].items():
        head = f"  {et:18s} ({m['n_eps']:2d} eps) | acc={m['frame_acc']*100:5.1f}%"
        if et.startswith("expert"):
            tr = " | ".join(
                f"T{k} MAE={v['mae']:.2f}f (bias={v['bias']:+.2f}, miss={v['miss']})" for k, v in m["trans"].items()
            )
            print(f"{head} | {tr}")
        else:
            extra = ""
            if m["gt_max_stage"] == 0:
                extra = f" | FP(>=S1) frames={m['fp_frame_rate']*100:4.1f}% leaked_eps={m['fp_eps']}/{m['n_eps']}"
            print(
                f"{head}{extra} | ahead-of-GT frames={m['over_rate']*100:4.1f}% | "
                f"False Done(S{K-1}) frames={m['false_done_rate']*100:4.1f}% eps={m['false_done_eps']}/{m['n_eps']}"
            )


def parse_args():
    p = argparse.ArgumentParser(description="Train pointer-supervised v2 StageDetectorGPhi for any task.")
    p.add_argument("--task_name", type=str, default="door-open-v2")
    p.add_argument("--data_prefix", type=str, default=None,
                   help="Dataset filename prefix under prm_data/ (default: <task_name>)")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda_ptr", type=float, default=1.0,
                   help="Weight on pointer supervision loss (L_ptr + L_anchor)")
    p.add_argument("--selection_mode", type=str, default="loss", choices=("loss", "f1"),
                   help="Checkpoint selection criterion: 'loss' = -(cls_loss + lambda_ptr * pointer_loss) (v2 default); 'f1' = penalized Macro-F1")
    p.add_argument("--sm_ema", type=float, default=0.7)
    p.add_argument("--sm_fwd", type=int, default=1)
    p.add_argument("--sm_fwd_done", type=int, default=3)
    p.add_argument("--sm_bwd", type=int, default=2)
    p.add_argument("--sm_allow_done_regression", action="store_true")
    p.add_argument("--ckpt_path", type=str, default=None,
                   help="Override output path (default: prm_ckpt/<task_name>_gphi_ztk.pt)")
    p.add_argument("--data_dir", type=str, default=None,
                   help="Directory with <data_prefix>_{train,val}.npz (default: prm_data/)")
    return p.parse_args()


def main():
    args = parse_args()
    task_name = args.task_name
    data_prefix = args.data_prefix or task_name
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir) if args.data_dir else ROOT_DIR / "prm_data"
    ckpt_dir = ROOT_DIR / "prm_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_data = load_npz_split(data_dir / f"{data_prefix}_train.npz")
    val_data = load_npz_split(data_dir / f"{data_prefix}_val.npz")

    K = train_data["text_embs"].shape[0]
    embed_dim = train_data["z_seq"].shape[-1]
    class_weights = compute_class_weights(train_data["stages"], K).to(device)
    stage_names = ", ".join(f"S{k}" for k in range(K))
    print(f"Task: {task_name} (data={data_prefix}) | K={K} (Done=S{K-1}) | Device: {device}")
    print(f"Train eps: {len(train_data['z_seq'])} | Val eps: {len(val_data['z_seq'])}")
    print(f"Train ep_types: {ordered_ep_types(train_data['ep_types'])}")
    print(f"Class weights ({stage_names}): {class_weights.cpu().numpy().round(3).tolist()}")
    print(f"Selection mode: {args.selection_mode} | lambda_ptr={args.lambda_ptr}")

    model_cfg = {
        "embed_dim": embed_dim,
        "hidden_dim": 256,
        "num_layers": 2,
        "dropout": 0.15,
    }
    model = StageDetectorGPhi(**model_cfg, init_temp=0.1).to(device)

    epochs = args.epochs
    feature_noise_std = 0.015
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    train_loader = DataLoader(
        TensorDataset(train_data["z_seq"], train_data["stages"]),
        batch_size=args.batch_size,
        shuffle=True,
    )
    text_embs_train = train_data["text_embs"].to(device)

    best_score = -float("inf")
    best_epoch = -1
    ckpt_path = Path(args.ckpt_path) if args.ckpt_path else ckpt_dir / f"{task_name}_gphi_ztk.pt"
    t0 = time.perf_counter()

    def save_ckpt(epoch: int, val_res: dict):
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "config": model_cfg,
                "task_name": task_name,
                "num_stages": K,
                "instructions": train_data["instructions"],
                "best_epoch": epoch,
                "val_macro_f1": val_res["macro_f1"],
                "pointer_supervision_version": 1,
                "pointer_loss_version": 1,
                "val_classification_loss": val_res["classification_loss"],
                "val_pointer_loss": val_res["pointer_loss"],
            },
            ckpt_path,
        )

    for ep in range(1, epochs + 1):
        model.train()
        tot_loss = tot_cls_loss = tot_ptr_loss = 0.0
        n_batches = 0

        for z_b, st_b in train_loader:
            z_b = z_b.to(device)
            st_b = st_b.to(device)

            if feature_noise_std > 0:
                z_b = F.normalize(z_b + torch.randn_like(z_b) * feature_noise_std, dim=-1, eps=1e-6)

            logits, _, _, pointer = model(z_b, text_embs_train, return_pointer=True)
            classification_loss = F.cross_entropy(
                logits.reshape(-1, K),
                st_b.reshape(-1),
                weight=class_weights,
                label_smoothing=0.02,
            )
            pointer_loss, _ = compute_gphi_pointer_loss(
                pointer["attn_logits"], pointer["z_hat_tk_all"], z_b, st_b
            )
            loss = classification_loss + args.lambda_ptr * pointer_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            tot_loss += loss.item()
            tot_cls_loss += classification_loss.item()
            tot_ptr_loss += pointer_loss.item()
            n_batches += 1

        scheduler.step()

        verbose = ep == 1 or ep % 10 == 0 or ep == epochs
        if verbose or ep >= 15:
            val_res = evaluate_detailed(
                model,
                val_data,
                device,
                use_state_machine=False,
                class_weights=class_weights,
                include_pointer_loss=True,
            )
            if args.selection_mode == "loss":
                sel_score = -(val_res["classification_loss"] + args.lambda_ptr * val_res["pointer_loss"])
                parts = {}
            else:
                sel_score, parts = f1_selection_score(val_res, task_name)

            saved = ""
            if sel_score > best_score:
                best_score = sel_score
                best_epoch = ep
                save_ckpt(ep, val_res)
                saved = "  <-- BEST"
            if verbose:
                pen = (
                    " | " + " | ".join(f"{k.split(':')[0]}={v*100:4.1f}%" for k, v in parts.items())
                    if parts
                    else ""
                )
                print(
                    f"Epoch {ep:03d}/{epochs} | loss={tot_loss/n_batches:.4f} "
                    f"(cls={tot_cls_loss/n_batches:.4f}, ptr={tot_ptr_loss/n_batches:.4f}) | "
                    f"val(cls={val_res['classification_loss']:.4f}, ptr={val_res['pointer_loss']:.4f}) | "
                    f"acc={val_res['overall_acc']*100:5.2f}% | F1={val_res['macro_f1']:.4f} | "
                    f"sel={sel_score:.4f}{pen}{saved}",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(f"\nTraining finished in {elapsed:.1f}s. Best checkpoint @ epoch {best_epoch} -> {ckpt_path}")

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])

    raw_report = evaluate_detailed(
        model,
        val_data,
        device,
        use_state_machine=False,
        class_weights=class_weights,
        include_pointer_loss=True,
    )
    print_report("BEST CHECKPOINT — RAW ARGMAX (Val: unseen task_ids)", raw_report)

    sm_configs = [(args.sm_ema, args.sm_fwd, args.sm_bwd, args.sm_fwd_done)]
    if task_name == "plate-slide-v2":
        sm_configs.insert(0, (0.5, 2, 3, None))
    for ema, fwd, bwd, fwd_done in sm_configs:
        sm_report = evaluate_detailed(
            model,
            val_data,
            device,
            use_state_machine=True,
            ema_alpha=ema,
            fwd_frames=fwd,
            bwd_frames=bwd,
            fwd_done_frames=fwd_done,
            allow_done_regression=args.sm_allow_done_regression,
        )
        fd = fwd if fwd_done is None else fwd_done
        print_report(
            f"BEST CHECKPOINT — WITH STATE MACHINE (ema={ema}, fwd={fwd}, fwd_done={fd}, bwd={bwd})",
            sm_report,
        )


if __name__ == "__main__":
    main()
