# Vendored PRM v1 inference code

Copied from the PRM v1 development branch `prm_timerewarder`, commit `2826636` ("Add Difficulty-Aware PRM
training and DrQ-v2 integration", 2026-12-06). These four files did not change up to the branch tip `e248e909`.
The PRM v1 RL runs started after this commit.

| File | Original path | sha256 of the original | Change here |
|---|---|---|---|
| `clip_encoder.py` | `prm/clip_encoder.py` | `f4e393a7178c4971d1553ca6edb85c6980dc6b7f7a5d4588782667c5bd874f26` | none |
| `stage_detector.py` | `prm/stage_detector.py` | `4e3e0da2d279f466959c00a63f5c63ebb64d184da174894d039b4f9e1f3450d4` | none |
| `progress_estimator.py` | `prm/progress_estimator.py` | `1b37411346338010dbab73cbb703860632b5a42aa07936ecb167c844f5f4a5de` | none |
| `rl_rewarder.py` | `prm/rl_rewarder.py` | `25937d679976a5eb495642b5116bcf85122a4bd1b07568099c2f35fe643905d5` | lines 7–9: `from prm.X import` → `from .X import` |

Not copied, because the RL reward path does not use them:
- `prm/prm_model.py`
- `prm/task_specs.py`
- the training and data scripts

The adapter is `../__init__.py`. Do not edit these files: the sha256 values above identify the originals, and the
PRM v1 checkpoints were trained and evaluated with exactly this code.
