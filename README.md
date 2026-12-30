<h1 align="center">DAPRM: Difficulty-Aware Progress Reward Model</h1>

<p align="center">
  Bing-Chen Hsieh, Meng-En Jiang, Chen-Chia Chang, Hung-Yu Shih<br>
  National Taiwan University
</p>

<p align="center">
  <a href="RESULTS.md">Results</a> &nbsp;|&nbsp;
  <a href="#reproducing-the-paper">Reproducing the paper</a> &nbsp;|&nbsp;
  <a href="#citation">Citation</a>
</p>

This repository contains the code, run logs and result tables for **DAPRM**, a progress reward model (PRM) for
sparse-reward visual manipulation. DAPRM derives fixed subtask difficulty weights from the tortuosity of
action-free expert demonstrations in a frozen CLIP embedding space. It combines them with a causal subtask
detector and a subtask-conditioned local progress estimator into a dense progress estimate. That estimate
shapes the reward of a DrQ-v2 agent through potential-based reward shaping (PBRS).

Our implementation builds upon the official [TimeRewarder](https://github.com/CowAndSheep/TimeRewarder)
codebase (commit [`f54234b`](https://github.com/CowAndSheep/TimeRewarder/tree/f54234b67bd3f1fa190f62498d38513a2140f23f))
and extends it with a difficulty-aware progress reward model for robotic manipulation tasks. TimeRewarder
also provides the DrQ-v2 agent, the vendored Meta-World environments and the primary baseline. See
[Acknowledgments](#acknowledgments) for what is inherited and what is ours.

## Overview

<p align="center"><img src="assets/framework.jpg" width="95%" alt="DAPRM overview"></p>

Progress targets based on elapsed time, subtask durations or uniform subtask weights do not track stalled or
backward progress. They also give short, contact-rich precision subtasks the same or less weight than long
free-space reaching. DAPRM addresses both points:

- **Difficulty weights from latent tortuosity.** For each subtask *k* of a clean expert demonstration, the
  latent path length *L<sub>k</sub>* = Σ‖z<sub>t</sub> − z<sub>t−1</sub>‖ and net displacement *D<sub>k</sub>* are
  computed on frozen CLIP ViT-B/16 embeddings. The difficulty score is
  *s<sub>k</sub>* = *D<sub>k</sub>* log(1 + *L<sub>k</sub>* / *D<sub>k</sub>*). The weights *w<sub>k</sub>* are the
  normalized means of *s<sub>k</sub>* over the clean demonstrations; they are computed once and never trained.
- **Causal subtask detector g<sub>φ</sub>.** A two-layer causal GRU over the frame embedding, the
  episode-origin displacement and a short-term difference predicts the active subtask. A pointer-attention head
  predicts the start anchor of that subtask.
- **Time-free local progress f<sub>θ</sub>.** Targets project the displacement since the subtask start onto the
  subtask's net displacement, so pauses leave progress unchanged and backward motion reduces it. A residual MLP
  with a 51-bin HL-Gauss head predicts this local progress.
- **Global progress and RL reward.** *P̂<sub>t</sub>* = Σ<sub>i&lt;k̂<sub>t</sub></sub> *w<sub>i</sub>* +
  *w<sub>k̂<sub>t</sub></sub>* · *p̂*<sup>loc</sup><sub>t</sub>. The RL reward is
  *r<sub>t</sub>* = α · (γ<sub>pbrs</sub> *P̂<sub>t+1</sub>* − *P̂<sub>t</sub>*) + *B*<sub>suc</sub> *I<sub>t</sub>*,
  where an EMA and a hysteresis state machine filter the subtask index and *B*<sub>suc</sub> is a calibrated
  success bonus.

Method names used throughout the repository:

| Name | Subtask weights | Role |
|---|---|---|
| `prm_diff` | *D<sub>k</sub>* log(1 + *L<sub>k</sub>* / *D<sub>k</sub>*) | proposed method |
| `prm_diff_va` | *D<sub>k</sub>* log(1 + *L<sub>k</sub>* / *L*<sup>*</sup><sub>k</sub>), *L*<sup>*</sup><sub>k</sub> = 10th-percentile path length | ablation |
| `prm_unif` | 1/*K* | matched uniform-weight baseline |
| `TimeRewarder` | none (frame-wise temporal distance) | baseline |
| `Sparse-only` | PRM loaded with reward scale α = 0 (success bonus only) | ablation |

All PRM variants of a task share the same frozen CLIP backbone, pointer architecture and trained networks. Only
the subtask weights differ.

## Main findings

The paper evaluates DAPRM on three multi-subtask Meta-World tasks: `stick-push-v2`, `plate-slide-v2` and
`door-open-v2`.

- **RQ1, stalls and backward progress.** On `stick-push-v2`, progress stays flat when the agent stalls. It
  stays inside the highest subtask reached in every scripted failure. Under within-subtask reversal it ends
  lower in 10/10 validation demonstrations.
- **RQ2, what latent path length measures.** Frozen CLIP path length tracks physical end-effector travel across
  all 8 subtasks (*r* = 0.926, ρ = 0.838). It agrees with arm travel in 76 % of same-subtask demonstration
  pairs.
- **RQ3, difficulty.** The `prm_diff` weights rank subtasks the same way as the conditional failure rates of a
  noise-perturbed scripted expert in 7/7 within-task comparisons.
- **RQ4, downstream RL.** With DrQ-v2 (250k frames, seeds 100/200/300), `prm_diff` outperforms the matched
  uniform-weight baseline on two tasks and ties it on the third:

| Method | stick-push-v2 | plate-slide-v2 | door-open-v2 |
|---|---|---|---|
| TimeRewarder | 66.7 ± 57.7 (2/3) | 100.0 ± 0.0 (3/3) | 100.0 ± 0.0 (3/3) |
| prm_unif | 66.7 ± 57.7 (2/3) | 100.0 ± 0.0 (3/3) | 0.0 ± 0.0 (0/3) |
| **prm_diff** | **98.9 ± 1.9 (3/3)** | **100.0 ± 0.0 (3/3)** | 61.1 ± 53.6 (2/3) |

<sub>Final success rate (%) = mean of the evaluations at 230k, 240k and 250k frames (10 episodes each); mean ±
sample standard deviation over seeds; seeds with final success ≥ 50 % in parentheses. All runs on A40 GPUs.</sub>

<p align="center"><img src="assets/learning_curves.png" width="95%" alt="Learning curves of TimeRewarder, prm_unif and prm_diff"></p>

<p align="center">
  <img src="assets/latent_path_vs_arm_travel.png" width="45%" alt="Latent path length vs arm travel">
  &nbsp;
  <img src="assets/conditional_failure_vs_weight.png" width="45%" alt="Conditional failure rate vs prm_diff weight">
</p>

All tables, ablations and per-run numbers are in [RESULTS.md](RESULTS.md).

### Evaluation rollouts on `stick-push-v2`

| Clip | What it shows |
|---|---|
| [stick-push_expert_demo.mp4](assets/videos/stick-push_expert_demo.mp4) | A scripted expert demonstration (the PRM's training data) |
| [stick-push_prm_diff_s200_80k_success.mp4](assets/videos/stick-push_prm_diff_s200_80k_success.mp4) | `prm_diff`, seed 200, evaluation at 80k frames: a success, with the PRM overlay (subtask probabilities, local and global progress, reward) |
| [stick-push_prm_unif_s100_250k_failure_S0.mp4](assets/videos/stick-push_prm_unif_s100_250k_failure_S0.mp4) | `prm_unif`, seed 100, at 250k frames: the policy never grasps the stick, yet g<sub>φ</sub> misclassifies the subtask and progress rises |
| [stick-push_timerewarder_s100_250k_failure_S0.mp4](assets/videos/stick-push_timerewarder_s100_250k_failure_S0.mp4) | TimeRewarder, seed 100, at 250k frames: the failing seed never leaves the first subtask |

## Repository structure

```
.
├── README.md, RESULTS.md, LICENSE, THIRD_PARTY_NOTICES, environment.yml
├── prm/                       DAPRM: data generation, g_phi / f_theta training, RL reward wrapper, analyses
├── RL/                        DrQ-v2 training with the DAPRM reward (cost_encoder=difficulty_prm) and TimeRewarder
├── RL_prm_v1/                 DrQ-v2 training of the PRM v1 study (RESULTS.md, Appendix B)
├── models/                    TimeRewarder model definition; checkpoint folder models/ckpt/
├── training/                  TimeRewarder training (upstream)
├── metaworld_generate_expert/ Meta-World scripted-expert video generation (upstream)
├── scripts/                   launchers: PRM training, every RL experiment of the paper, smoke test
├── reports/
│   ├── results_table/         per-run evaluation logs, run manifest, build_results.py (writes the RESULTS.md tables)
│   └── rq4/                   figure script and the offline g_phi negative-augmentation check
└── assets/                    figures and demonstration videos
```

`RL_prm_v1/` holds the DrQ-v2 code used by the earlier PRM v1 study. It reaches the reward model through a
separate reward-model interface. It is kept so that the study's 21 runs can be re-launched with the code that
produced them; its `metaworld/` is a symbolic link to `RL/metaworld/`.

## Installation

```bash
conda env create -f environment.yml    # environment "timerewarder": Python 3.8, PyTorch 2.4.1 (CUDA 12.1), open_clip_torch
conda activate timerewarder
export MUJOCO_GL=egl                   # GPU rendering; MUJOCO_GL=osmesa renders on the CPU
```

`mujoco-py` additionally needs the native MuJoCo 2.1.0 binaries (see the
[DrQ-v2 instructions](https://github.com/facebookresearch/drqv2)) and the system libraries
`libosmesa6-dev libgl1-mesa-glx libglfw3 patchelf`. Meta-World is vendored under `RL/metaworld/`. `open_clip`
downloads the frozen CLIP ViT-B/16 weights on first use.

## Data and checkpoints

| Asset | Source | Location |
|---|---|---|
| TimeRewarder checkpoints `<task>_20bins.pth` | public, from the TimeRewarder authors: `huggingface-cli download CowAndSheep/timerewarder --local-dir models/ckpt` | `models/ckpt/` |
| PRM training data (CLIP embeddings, subtask labels, negatives) | generated by the scripts below | `prm_data/` |
| PRM checkpoints (g<sub>φ</sub>, f<sub>θ</sub>) | trained by the scripts below | `prm_ckpt/` |

The PRM data and checkpoints used in the paper are not distributed with this repository. The scripts below
regenerate them from the Meta-World scripted experts. Retrained checkpoints are not bit-identical to the
paper's, because GPU training is nondeterministic.

**1. Train the PRM for all three tasks** (data generation, then g<sub>φ</sub> and f<sub>θ</sub>):

```bash
bash scripts/train_prm_v2.sh
```

This writes each task's g<sub>φ</sub> (`<task>_gphi*_ztk.pt`) and f<sub>θ</sub>
(`<task>_ftheta_with_negproj_gphi_ztk_Lstark.pt`) to `prm_ckpt/`. These f<sub>θ</sub> files store the
`prm_diff_va` weights. As in the paper, f<sub>θ</sub> on stick-push and plate-slide is trained with those
weights and paired with the `prm_diff` weights at inference (step 2).

**2. Derived checkpoints used in the paper.** Each one changes only the stage weights or retrains one component:

```bash
# prm_diff on stick-push and plate-slide: set the stage weights to D*log(1+L/D), no retraining
for t in stick-push-v2 plate-slide-v2; do
  python prm/make_v1w_ckpt.py --v2_ckpt prm_ckpt/${t}_ftheta_with_negproj_gphi_ztk_Lstark.pt \
      --data prm_data/${t}_train.npz --keep_v2_label           # writes ..._Lstark_v1w.pt
done

# duration-proportional weights (weighting ablation on stick-push)
python prm/make_duration_weight_ckpt.py \
    --v2_ckpt prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \
    --data prm_data/stick-push-v2_train.npz \
    --out prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark_durw.pt

# negative-augmentation ablation (Table 9): g_phi retrained with and without the 20 scripted negatives
python prm/ablate_gphi_aug_v2.py --skip_eval --configs sub0_20 noneg --out_dir prm_ckpt/gphi_retrained
cp prm_ckpt/gphi_retrained/stick-push-v2_gphi_sub0_20_ztk.pt prm_ckpt/stick-push-v2_gphi_sub0_20cpu_ztk.pt
cp prm_ckpt/gphi_retrained/stick-push-v2_gphi_noneg_ztk.pt   prm_ckpt/stick-push-v2_gphi_noneg_ztk.pt

# 3-subtask door-open PRM (prm_diff weights, distance-to-goal local progress target)
python prm/relabel_door_open_3stage.py
python prm/train_gphi_v2.py --task_name door-open-v2 --data_prefix door-open-v2-3stage \
    --ckpt_path prm_ckpt/door-open-v2-3stage_gphi_ztk.pt
python prm/train_ftheta_v2_3stage.py --task_name door-open-v2-3stage --include_neg_proj \
    --gphi_ckpt prm_ckpt/door-open-v2-3stage_gphi_ztk.pt \
    --ckpt_path prm_ckpt/door-open-v2-3stage_ftheta_v2arch_v1w_dist.pt \
    --use_pointer_anchors --midpoint_bins --scheduled_sampling --rewind_prob 0.5
```

Notes on these recipes:

- `make_v1w_ckpt.py --data` reproduces the `prm_diff` weights of the paper's runs to five decimals:
  [0.3774, 0.4101, 0.2125] on stick-push and [0.4839, 0.5161] on plate-slide. The run checkpoints themselves
  took the same weights from a PRM v1 f<sub>θ</sub> (option `--v1_ckpt`).
- The paper's 3-subtask door-open g<sub>φ</sub> was trained with a launch command that was not archived. The
  command above uses the training-script defaults, which Table 4 of the paper reports.
- The PRM v1 checkpoints of the PRM v1 study come from `scripts/train_prm_v1_stick_push.sh`, which writes to
  `prm_ckpt/`. `scripts/run_prm_v1_study.sh` reads them from `models/ckpt/prm/`, and its config pins the
  sha256 of the original files. For retrained files, pass their sha256 through `EXTRA_OVERRIDES` (see the
  script header).

## Quick start

A 600-frame end-to-end check of the RL pipeline (environment, rendering, reward model, logging):

```bash
bash scripts/smoke_test.sh                                   # TimeRewarder reward on stick-push, GPU 0
DEVICE=cpu MUJOCO_GL=osmesa bash scripts/smoke_test.sh       # without a GPU (about 10 minutes)
METHOD=prm_diff bash scripts/smoke_test.sh                   # DAPRM reward; needs the checkpoints in prm_ckpt/
```

A single full run goes through the same launcher as every run in the paper:

```bash
TASKS=stick_push METHODS=prm_unif SEEDS=100 bash scripts/run_rl_suite.sh
```

The outputs (`eval.csv`, `eval_stages.csv`, `snapshot.pt` and the Hydra config) go to
`runs/<task>/<method>/seed_<seed>/`.

## Reproducing the paper

Each RL experiment of the paper is one call of `scripts/run_paper_experiments.sh`. Every call trains DrQ-v2 for
250k frames on seeds 100/200/300 and evaluates every 10k frames over 10 episodes. `DRY_RUN=1` prints the
`train.py` commands without running them; `GPUS=0,1 JOBS_PER_GPU=2` runs several seeds in parallel.

| Experiment | Command | Paper |
|---|---|---|
| TimeRewarder, `prm_unif`, `prm_diff_va` on all tasks (door-open: 2-subtask PRM) | `bash scripts/run_paper_experiments.sh main` | Table 1 (TimeRewarder; `prm_unif` on stick-push and plate-slide), Table 2 |
| `prm_diff`, stick-push | `bash scripts/run_paper_experiments.sh prm_diff_stick_push` | Tables 1, 2, 9 |
| `prm_diff`, plate-slide | `bash scripts/run_paper_experiments.sh prm_diff_plate_slide` | Table 1 |
| `prm_diff` and `prm_unif`, 3-subtask door-open PRM | `bash scripts/run_paper_experiments.sh door_open_3stage` | Table 1 |
| Sparse-only (α = 0), all tasks | `bash scripts/run_paper_experiments.sh sparse_only` | Tables 2, 8 |
| g<sub>φ</sub> retrained with / without the scripted negatives | `bash scripts/run_paper_experiments.sh gphi_negatives` | Table 9 |

In `main`, the `prm_diff_va` runs are written to folders named `prm_diff`. The launcher's `prm_diff` method uses
whatever stage weights the f<sub>θ</sub> file stores: the `prm_diff_va` weights in the default files, and the
`prm_diff` weights in the `_v1w` files. The further runs listed in [RESULTS.md](RESULTS.md) have their own
entries: `plate_slide_prm_diff_sm05`, `door_open_3stage_sm07`, `door_open_2stage_sm05`,
`door_open_2stage_prm_v1` and `stick_push_duration_weights`. The PRM v1 study (RESULTS.md, Appendix B) runs
with `bash scripts/run_prm_v1_study.sh`.

Within a task, every method uses the same shared settings (Table 4 of the paper):

- state machine EMA / forward / backward / done frames: 0.5 / 2 / 2 / 3 on stick-push and door-open,
  0.7 / 1 / 2 / 3 on plate-slide;
- PBRS γ = 1.0 and reward scale α = 1.0;
- success bonus calibrated over the first 100 episodes (multiplier 10, floor 0.05);
- DrQ-v2 with n-step 3, batch 512, learning rate 10<sup>−4</sup>, action repeat 2 and discount 0.9.

**Tables and figures from the retained logs.** The evaluation logs of all 65 RL runs are in
`reports/results_table/runs/`. These commands rebuild every RL table of RESULTS.md and Figures 5 and 8 from those
logs, without simulation or a GPU:

```bash
python reports/results_table/build_results.py      # all_runs.csv and the RESULTS.md tables (--check: verify only)
python reports/rq4/make_figures.py                 # assets/learning_curves.png, assets/sparse_only_per_seed.png
```

**Offline analyses (RQ1–RQ3).** These scripts need the PRM data and checkpoints; their outputs are not stored in
the repository.

| Analysis | Scripts |
|---|---|
| RQ1: stalls, regressions, counterfactual rollouts | `prm/export_diagnostic_videos.py`, `prm/eval_tr_vs_prm.py` |
| RQ2: latent path length vs arm travel (Figure 3) | `prm/analyze_arm_vs_z_correlation.py`, `prm/plot_pooled_subtask_3tasks.py` |
| RQ3: conditional failure rates (Figure 4, Table 5) | `prm/eval_direct_failure_100.py`, then `prm/eval_direct_failure_100_door3stage.py`, then `prm/plot_weight_vs_cond_fail_split.py` |
| g<sub>φ</sub> false advances on RL hard negatives (Table 9) | `prm/eval_gphi_negatives.py`, with `prm_data/stick-push-v2_rl_hn.npz` from `prm/collect_stick_push_hn.py` |

**Reproducibility.** DrQ-v2 training with EGL rendering is not bit-reproducible on GPU: the same seed and
configuration give different learning curves, so each seed is an independent draw. The main-table runs were
trained on A40 GPUs and the supplementary ablations (Tables 8, 9) on RTX 6000 Ada GPUs. Learning speed (AUC)
is compared only within one GPU type.

## Acknowledgments

This repository is built on the official [TimeRewarder](https://github.com/CowAndSheep/TimeRewarder) codebase
by Yuyang Liu, Chuan Wen, Yihang Hu, Dinesh Jayaraman and Yang Gao, starting from commit
[`f54234b67bd3f1fa190f62498d38513a2140f23f`](https://github.com/CowAndSheep/TimeRewarder/tree/f54234b67bd3f1fa190f62498d38513a2140f23f).
TimeRewarder is also the primary baseline of our experiments, for which we use the checkpoints released by its
authors. We thank them for making their code and models available.

**Inherited code.** These parts come from TimeRewarder:

- `RL/`: the DrQ-v2 pixel agent, replay buffer and training loop, the Meta-World suite wrapper, the BC, GAIfO
  and optimal-transport baselines, and the vendored Meta-World environments (`RL/metaworld/`). TimeRewarder
  built this code on [IL_ADS](https://github.com/dwjshift/IL_ADS), which builds on
  [ROT](https://github.com/siddhanthaldar/ROT) and [DrQ-v2](https://github.com/facebookresearch/drqv2). The
  environments are from [Meta-World](https://github.com/Farama-Foundation/Metaworld).
- `models/` and `training/`: the TimeRewarder reward model and its training code, based on
  [X-CLIP](https://github.com/microsoft/VideoX/tree/master/X-CLIP) and [CLIP](https://github.com/openai/CLIP),
  with data transforms from [MMAction2](https://github.com/open-mmlab/mmaction2) and
  [timm](https://github.com/huggingface/pytorch-image-models).
- `metaworld_generate_expert/` (scripted-expert video generation) and `environment.yml`.

**Our contributions.**

- `prm/`: DAPRM, namely the subtask difficulty weights from CLIP path length, the causal subtask detector
  g<sub>φ</sub>, the subtask-conditioned local progress estimator f<sub>θ</sub> and the PBRS reward used during
  RL, together with data generation and the offline analyses of the paper. It also contains the `prm_unif`
  baseline, which adapts the uniform subtask weighting of Grana to the DAPRM architecture.
- Changes to the inherited RL code: the `difficulty_prm` cost encoder (`RL/modules/cost_encoder.py`,
  `RL/train.py`, `RL/cfgs/config.yaml`); snapshot, final-evaluation and diagnostic-logging options in
  `RL/train.py`; ground-truth subtask logging (`RL/gt_stage_eval.py`); and, in `RL/suite/metaworld.py`, a
  `stick-push-v2` success flag that also requires an environment reward of at least 9.9. `open_clip_torch` was
  added to `environment.yml`.
- `RL_prm_v1/`: a modified copy of `RL/` with the reward-model interface of the PRM v1 study.
- `scripts/`, `reports/`, `assets/` and `RESULTS.md`.

The frozen CLIP ViT-B/16 encoder of DAPRM is loaded through [OpenCLIP](https://github.com/mlfoundations/open_clip).
The copyright notices and license terms of all third-party code in this repository are listed in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES).

## Citation

If you use this code, please cite:

```bibtex
@unpublished{hsieh2026daprm,
  title  = {{DAPRM}: Difficulty-Aware Progress Reward Model},
  author = {Hsieh, Bing-Chen and Jiang, Meng-En and Chang, Chen-Chia and Shih, Hung-Yu},
  note   = {Unpublished manuscript},
  year   = {2026}
}
```

Please also cite TimeRewarder, whose codebase and baseline this work uses:

```bibtex
@InProceedings{pmlr-v306-liu26et,
  title     = {{T}ime{R}ewarder: Learning Dense Reward from Passive Videos via Frame-wise Temporal Distance},
  author    = {Liu, Yuyang and Wen, Chuan and Hu, Yihang and Jayaraman, Dinesh and Gao, Yang},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  pages     = {79029--79049},
  year      = {2026},
  editor    = {Zhang, Tong and Dudik, Miroslav and Jaggi, Martin and Agarwal, Alekh and Li, Sharon and Schuurmans, Dale and Zhu, Jerry and Berkenkamp, Felix and Dong, Hanze and Bietti, Alberto},
  volume    = {306},
  series    = {Proceedings of Machine Learning Research},
  month     = {06--11 Jul},
  publisher = {PMLR},
  pdf       = {https://raw.githubusercontent.com/mlresearch/v306/main/assets/liu26et/liu26et.pdf},
  url       = {https://proceedings.mlr.press/v306/liu26et.html}
}
```

The RL agent and the benchmark come from DrQ-v2 and Meta-World:

```bibtex
@article{yarats2021drqv2,
  title   = {Mastering Visual Continuous Control: Improved Data-Augmented Reinforcement Learning},
  author  = {Denis Yarats and Rob Fergus and Alessandro Lazaric and Lerrel Pinto},
  journal = {arXiv preprint arXiv:2107.09645},
  year    = {2021}
}

@inproceedings{yu2019meta,
  title         = {Meta-World: A Benchmark and Evaluation for Multi-Task and Meta Reinforcement Learning},
  author        = {Tianhe Yu and Deirdre Quillen and Zhanpeng He and Ryan Julian and Karol Hausman and Chelsea Finn and Sergey Levine},
  booktitle     = {Conference on Robot Learning (CoRL)},
  year          = {2019},
  eprint        = {1910.10897},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/1910.10897}
}
```

## License

Our contributions are released under the [MIT License](LICENSE). This repository incorporates code from
TimeRewarder and other third-party projects. Their respective copyright notices and license terms are
preserved; see [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights and training data are not distributed
with this repository and are not covered by these licenses.
