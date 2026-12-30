import time
import numpy as np
import torch

from prm import (
    CLIPViTB16Encoder,
    DifficultyAwarePRM,
    TASK_SPECS,
    compute_hl_gauss_target,
)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[1/3] Loading frozen CLIP ViT-B/16 on {device} ...")
    enc = CLIPViTB16Encoder(device=device, model_name="ViT-B/16")
    print(f"      Backend: {enc.backend} | embed_dim: {enc.embed_dim}")

    prm = DifficultyAwarePRM(clip_encoder=enc, device=device)

    # Simulate one plate-slide-v2 episode (action_repeat=2 -> 64 frames: t=0..63)
    dummy_frames = np.random.randint(0, 255, size=(64, 224, 224, 3), dtype=np.uint8)
    t0 = time.perf_counter()
    out = prm.infer_episode(dummy_frames, task_name="plate-slide-v2", gamma=0.9)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[2/3] plate-slide-v2 (K=3) episode inference OK in {dt_ms:.1f} ms")
    print(
        f"      stages={tuple(out['stages'].shape)}, "
        f"global_progress={tuple(out['global_progress'].shape)}, "
        f"pbrs_rewards={tuple(out['pbrs_rewards'].shape)}"
    )

    # Verify multi-task variable-K compatibility (e.g., K=4 task with same weights)
    out_k4 = prm.infer_episode(
        dummy_frames[:16],
        task_name="plate-slide-v2",
        instructions=("reach ball", "lift ball", "move above hoop", "done"),
        stage_weights=(0.3, 0.35, 0.35),
        gamma=0.9,
    )
    assert out_k4["raw_probs"].shape == (16, 4)
    # Verify HL-Gauss target helper
    tgt = compute_hl_gauss_target(torch.tensor([0.0, 0.5, 1.0], device=device))
    assert tgt.shape == (3, 51) and torch.allclose(tgt.sum(dim=-1), torch.ones(3, device=device))
    print(f"[3/3] Variable-K (K=4) & HL-Gauss checks passed! Zero issues.")


if __name__ == "__main__":
    main()
