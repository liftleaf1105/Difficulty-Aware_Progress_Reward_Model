# Results

This page collects the experimental results of DAPRM, organized by the research questions of the paper. The
offline analyses of RQ1–RQ3 are summarized with the paper's numbers. Every downstream RL number (RQ4, the
ablations and the appendices) is computed from the evaluation logs in
[reports/results_table/runs/](reports/results_table/runs/) by
[build_results.py](reports/results_table/build_results.py). The tables between `<!-- generated:... -->` markers
are written by that script and should not be edited by hand. The same per-run data is also available as
[all_runs.csv](reports/results_table/all_runs.csv).

Contents:

1. [Setup](#1-setup)
2. [RQ1–RQ3: offline analyses](#2-rq1rq3-offline-analyses)
3. [RQ4: downstream RL](#3-rq4-downstream-rl)
4. [Ablations](#4-ablations)
5. [Failure analysis](#5-failure-analysis)
6. [Additional runs](#6-additional-runs)
7. [Limitations and notes](#7-limitations-and-notes)
- [Appendix A: every RL run](#appendix-a-every-rl-run)
- [Appendix B: PRM v1 study](#appendix-b-prm-v1-study)

## 1. Setup

**Tasks.** Three multi-subtask Meta-World tasks, rendered from a fixed third-person camera:

| Task | Subtasks |
|---|---|
| `stick-push-v2` | S0 Grasp the stick, S1 Carry it to the kettle, S2 Push the kettle to the target |
| `plate-slide-v2` | S0 Approach the plate, S1 Push it into the goal region |
| `door-open-v2` | S0 Lift the hand above the handle, S1 Grasp the handle, S2 Pull the door open |

**Methods.** All PRM variants of a task share the frozen CLIP ViT-B/16 backbone, the pointer architecture and
the trained g<sub>φ</sub> / f<sub>θ</sub> networks; only the subtask weights *w<sub>k</sub>* differ.

| Method | Subtask weights | stick-push-v2 (S0 / S1 / S2) | plate-slide-v2 (S0 / S1) | door-open-v2 (S0 / S1 / S2) |
|---|---|---|---|---|
| `prm_diff` (proposed) | *D<sub>k</sub>* log(1 + *L<sub>k</sub>* / *D<sub>k</sub>*) | 0.377 / 0.410 / 0.213 | 0.484 / 0.516 | 0.202 / 0.329 / 0.469 |
| `prm_diff_va` | *D<sub>k</sub>* log(1 + *L<sub>k</sub>* / *L*<sup>*</sup><sub>k</sub>) | 0.361 / 0.369 / 0.270 | 0.445 / 0.555 | – |
| `prm_unif` | 1/*K* | 0.333 / 0.333 / 0.333 | 0.500 / 0.500 | 0.333 / 0.333 / 0.333 |
| `TimeRewarder` | none: frame-wise temporal distance, no subtasks | | | |
| `Sparse-only` | PRM reward scale α = 0: the success bonus is the only reward | | | |

The door-open results of the paper use a 3-subtask PRM. It has its own g<sub>φ</sub>, the `prm_diff` weights
and a distance-to-goal local progress target. The earlier 2-subtask door-open PRM, in which S0 combines lift
and grasp, appears only in [section 6](#6-additional-runs).

**Protocol.** Each run trains DrQ-v2 for 250k environment frames, on seeds 100, 200 and 300. The agent is
evaluated every 10k frames over 10 episodes.

| Metric | Definition |
|---|---|
| Final success | mean success rate of the evaluations at 230k, 240k and 250k frames (30 episodes per seed) |
| Passing seed | a seed whose final success is ≥ 50 % |
| AUC | trapezoidal mean of the success-rate curve over [0, 250k] frames |
| First ≥ *x* | first evaluation frame with a success rate ≥ *x* |

Tables give the mean ± sample standard deviation over seeds, with the passing seeds in parentheses. All methods
of a task use the same shared settings:

- state machine (EMA / forward / backward / done frames): 0.5 / 2 / 2 / 3 on stick-push and door-open,
  0.7 / 1 / 2 / 3 on plate-slide;
- PBRS γ = 1.0, reward scale α = 1.0;
- success bonus calibrated over the first 100 episodes (multiplier 10, floor 0.05);
- DrQ-v2: n-step 3, batch 512, learning rate 10<sup>−4</sup>, action repeat 2, discount 0.9.

Table 4 of the paper lists the full hyperparameters. The Hydra configuration of every run is summarized in
[runs.csv](reports/results_table/runs.csv).

**Runs.** This page covers 65 RL runs (all logs in `reports/results_table/runs/`) and the 21 runs of the PRM v1
study (Appendix B).

| Group | Runs | GPU | Paper |
|---|---|---|---|
| TimeRewarder, `prm_unif`, `prm_diff` (Table 1 arms) | 27 | A40 | Table 1 |
| `prm_diff_va` on stick-push and plate-slide | 6 | A40 | Table 2, Appendix A.11 |
| Sparse-only on the three tasks | 9 | RTX 6000 Ada | Tables 2, 8 |
| g<sub>φ</sub> retrained with / without the scripted negatives | 6 | RTX 6000 Ada | Table 9 |
| Additional runs (duration weights, state-machine settings, 2-subtask door-open PRM) | 17 | A40, RTX 6000 Ada (duration weights) | – |

## 2. RQ1–RQ3: offline analyses

These analyses run on the PRM data and checkpoints, which are not stored in this repository. The numbers below
are quoted from the paper. The scripts that compute them are listed in the
[README](README.md#reproducing-the-paper).

**RQ1: Can `prm_diff` capture stalls and backward progress?** These tests use the stick-push `prm_diff`
checkpoint; the subtask boundaries in progress are 0.377 and 0.788.

- Expert demonstrations climb smoothly to *P̂<sub>T</sub>* = 1.00, while stalling after the grasp stays flat
  inside S1 (*P̂<sub>T</sub>* = 0.59).
- In all six scripted failure trajectories (mid-task stalls, missed grasps, `barehand_push`), terminal
  progress stays within the interval of the highest subtask actually reached.
- Under within-subtask reversal, starting four frames before the S1/S2 boundary, progress ends lower in 10/10
  validation demonstrations (mean 0.64 → 0.42).

**RQ2: What does latent path length *L<sub>k</sub>* measure?** Across all 8 subtasks of the clean
demonstrations, *L<sub>k</sub>* tracks 3D end-effector travel with *r* = 0.926 and ρ = 0.838. The within-subtask
concordance (the fraction of same-subtask pairs in which longer arm travel gives a longer latent path; chance
0.50) is *C*<sub>within</sub> = 0.760.

| Task | Demos | *L<sub>k</sub>* *C*<sub>within</sub> [95 % CI] | *τ<sub>k</sub>* *r* / ρ | *τ<sub>k</sub>* *C*<sub>within</sub> [95 % CI] |
|---|---|---|---|---|
| plate-slide-v2 | 32 | 0.612 [0.540, 0.686] | 0.705 / 0.573 | 0.418 [0.312, 0.511] |
| door-open-v2 | 40 | 0.864 [0.824, 0.896] | 0.515 / 0.569 | 0.687 [0.633, 0.735] |
| stick-push-v2 | 40 | 0.721 [0.673, 0.774] | 0.908 / 0.791 | 0.611 [0.552, 0.669] |
| All subtasks (n = 304) | 112 | 0.760 [0.730, 0.787] | 0.641 / 0.683 | 0.608 [0.573, 0.640] |

**RQ3: Do subtasks with higher conditional failure rates receive larger weights?** Failure rates come from the
scripted expert with action noise: Ornstein–Uhlenbeck (σ = 0.6) and ε-random (p = 0.5). Each task has 100
episodes per noise type, pooled. `prm_diff` gives the larger weight to the subtask with the higher conditional
failure rate in all 7/7 within-task pairs.

| Task | Subtask | Failed / reached | Conditional failure rate (%) | `prm_diff` weight |
|---|---|---|---|---|
| stick-push-v2 | S0 Grasp | 134 / 200 | 67.0 | 0.38 |
| | S1 Carry | 46 / 66 | 69.7 | 0.41 |
| | S2 Push | 9 / 20 | 45.0 | 0.21 |
| plate-slide-v2 | S0 Approach | 37 / 200 | 18.5 | 0.48 |
| | S1 Push | 89 / 163 | 54.6 | 0.52 |
| door-open-v2 | S0 Lift | 0 / 200 | 0.0 | 0.20 |
| | S1 Grasp | 1 / 200 | 0.5 | 0.33 |
| | S2 Pull | 42 / 199 | 21.1 | 0.47 |

The other weighting schemes compare as follows (paper, Table 3):

- Time proportion, path length *L* and pure tortuosity *L*/*D* each invert the plate-slide pair (6/7).
- The displacement-anchored schemes (*D*, `prm_diff_va`, `prm_diff`) recover all 7/7 rankings.

## 3. RQ4: downstream RL

Final success (%) of DrQ-v2 with each reward (paper, Table 1 and Figure 5), followed by the per-seed values,
the AUC and the first frame at ≥ 80 % success:

<!-- generated:main -->
| Method | stick-push-v2 | plate-slide-v2 | door-open-v2 |
|---|---|---|---|
| TimeRewarder | 66.7 ± 57.7 (2/3) | 100.0 ± 0.0 (3/3) | 100.0 ± 0.0 (3/3) |
| prm_unif | 66.7 ± 57.7 (2/3) | 100.0 ± 0.0 (3/3) | 0.0 ± 0.0 (0/3) |
| prm_diff | 98.9 ± 1.9 (3/3) | 100.0 ± 0.0 (3/3) | 61.1 ± 53.6 (2/3) |
| TimeRewarder, per seed | 0.0 / 100.0 / 100.0 | 100.0 / 100.0 / 100.0 | 100.0 / 100.0 / 100.0 |
| prm_unif, per seed | 0.0 / 100.0 / 100.0 | 100.0 / 100.0 / 100.0 | 0.0 / 0.0 / 0.0 |
| prm_diff, per seed | 100.0 / 96.7 / 100.0 | 100.0 / 100.0 / 100.0 | 83.3 / 100.0 / 0.0 |
| TimeRewarder, AUC | 0.553 ± 0.480 | 0.873 ± 0.060 | 0.844 ± 0.091 |
| prm_unif, AUC | 0.329 ± 0.287 | 0.845 ± 0.006 | 0.000 ± 0.000 |
| prm_diff, AUC | 0.671 ± 0.057 | 0.721 ± 0.125 | 0.367 ± 0.397 |
| TimeRewarder, first ≥ 80 % | never / 50k / 40k | 20k / 50k / 50k | 40k / 20k / 30k |
| prm_unif, first ≥ 80 % | never / 160k / 140k | 60k / 50k / 40k | never / never / never |
| prm_diff, first ≥ 80 % | 110k / 80k / 110k | 90k / 110k / 40k | 220k / 60k / never |
<!-- /generated:main -->

<p align="center"><img src="assets/learning_curves.png" width="95%" alt="Learning curves"></p>

- **stick-push-v2.** `prm_diff` and `prm_unif` share the same trained networks and settings; only the subtask
  weights differ. Difficulty weighting raises success from 66.7 % (2/3 seeds; the same for TimeRewarder) to
  98.9 % (3/3).
- **plate-slide-v2.** The two subtasks have nearly balanced weights (0.48 / 0.52). All methods reach 100 % on
  every seed. On the seed-mean curve, TimeRewarder first reaches 100 % at 50k frames, `prm_unif` at 60k and
  `prm_diff` at 110k (per seed, `prm_diff` first reaches 100 % at 90k / 110k / 50k).
- **door-open-v2.** The subtask-free TimeRewarder reaches 100 %. Among the matched PRMs, `prm_diff` reaches
  61.1 % (2/3 seeds), while `prm_unif` stays at 0 %.

With three seeds per task, larger runs are needed to establish statistical significance.

## 4. Ablations

### 4.1 Subtask weighting (stick-push-v2, paper Table 2)

The trained PRM networks are fixed; only the subtask weights in the global progress change. Sparse-only is
listed for reference.

<!-- generated:ablation_weights -->
| Method | Subtask weights (w0, w1, w2) | Final success (%) | Per seed (%) | AUC | First ≥ 80 % |
|---|---|---|---|---|---|
| Sparse-only | – | 0.0 ± 0.0 (0/3) | 0.0 / 0.0 / 0.0 | 0.000 ± 0.000 | never / never / never |
| prm_unif | [0.333, 0.333, 0.333] | 66.7 ± 57.7 (2/3) | 0.0 / 100.0 / 100.0 | 0.329 ± 0.287 | never / 160k / 140k |
| prm_diff_va | [0.361, 0.369, 0.270] | 58.9 ± 52.3 (2/3) | 76.7 / 0.0 / 100.0 | 0.219 ± 0.315 | 250k / never / 110k |
| prm_diff | [0.377, 0.410, 0.213] | 98.9 ± 1.9 (3/3) | 100.0 / 96.7 / 100.0 | 0.671 ± 0.057 | 110k / 80k / 110k |
<!-- /generated:ablation_weights -->

Both alternative weightings move weight from the Grasp and Carry bottlenecks to the easier final Push. Each of
them fails on one seed.

### 4.2 Dense shaping (Sparse-only, paper Table 8 and Figure 8)

Setting the PRM reward scale to α = 0 leaves only the terminal success bonus. With no shaping reward to
calibrate against, the bonus stays at its floor: *B*<sub>suc</sub> = 10 × 0.05 = 0.5 per success step.

<!-- generated:ablation_sparse -->
| Task | Per seed (%) | Final success (%) | AUC | Training episodes with a success |
|---|---|---|---|---|
| stick-push-v2 | 0.0 / 0.0 / 0.0 | 0.0 ± 0.0 (0/3) | 0.000 ± 0.000 | 0 / 0 / 0 |
| plate-slide-v2 | 0.0 / 100.0 / 0.0 | 33.3 ± 57.7 (1/3) | 0.092 ± 0.159 | 0 / 520 / 0 |
| door-open-v2 | 0.0 / 0.0 / 0.0 | 0.0 ± 0.0 (0/3) | 0.000 ± 0.000 | 0 / 0 / 0 |
<!-- /generated:ablation_sparse -->

<p align="center"><img src="assets/sparse_only_per_seed.png" width="95%" alt="Sparse-only learning curves per seed"></p>

8 of 9 runs never complete a training episode within 250k frames. The exception is plate-slide seed 200: it
first succeeds during training at frame 7,182 and holds 100 % evaluation success from 200k frames onward.
For comparison, the plate-slide AUC is 0.817 ± 0.061 for `prm_diff_va` and 0.873 ± 0.060 for TimeRewarder
([Appendix A](#appendix-a-every-rl-run)).

### 4.3 Negative augmentation for g<sub>φ</sub> (stick-push-v2, paper Table 9)

The stick-push g<sub>φ</sub> is trained with 20 scripted negative rollouts that imitate failed grasps near the
stick (table-drag jitter). Both arms of this ablation retrain g<sub>φ</sub> with the same code, data splits and
classifier seed (42), with and without these negatives. Their RL runs were trained on the same RTX 6000 Ada node.
The main-table `prm_diff` runs (A40) are listed for reference only.

<!-- generated:ablation_negatives -->
| Variant | Final success (%) | Per seed (%) | AUC | AUC per seed |
|---|---|---|---|---|
| g_φ retrained with the negatives (RTX 6000 Ada) | 98.9 ± 1.9 (3/3) | 100.0 / 96.7 / 100.0 | 0.380 ± 0.142 | 0.544 / 0.300 / 0.296 |
| g_φ retrained without the negatives (RTX 6000 Ada) | 66.7 ± 57.7 (2/3) | 100.0 / 100.0 / 0.0 | 0.411 ± 0.356 | 0.640 / 0.592 / 0.000 |
| prm_diff, main-table g_φ (A40) | 98.9 ± 1.9 (3/3) | 100.0 / 96.7 / 100.0 | 0.671 ± 0.057 | 0.636 / 0.736 / 0.640 |
<!-- /generated:ablation_negatives -->

The offline check below ([prm/eval_gphi_negatives.py](prm/eval_gphi_negatives.py); data
[gphi_negatives_offline_seeds.json](reports/rq4/gphi_negatives_offline_seeds.json)) covers three classifier
seeds. *False advance* is the share of frames that g<sub>φ</sub>, filtered by the state machine, assigns to S1
or later on 40 held-out RL hard negatives whose true subtask is S0 throughout:

<!-- generated:negatives_offline -->
| g_φ | Validation macro-F1 (mean) | False advance, per classifier seed (%) | False advance, mean ± SD (%) |
|---|---|---|---|
| g_φ with the negatives | 0.920 | 31.37 / 7.89 / 37.54 | 25.60 ± 15.64 |
| g_φ without the negatives | 0.918 | 43.36 / 41.48 / 42.62 | 42.49 ± 0.94 |
| main-table g_φ (single checkpoint) | 0.923 | 23.75 | 23.75 |
<!-- /generated:negatives_offline -->

Removing the negatives leaves validation macro-F1 unchanged but raises false advances from 25.6 % to 42.5 %. In
RL, the arm with negatives solves 3/3 seeds and the arm without solves 2/3 (Fisher's exact test, *p* = 1.0). The
two successful seeds without negatives learn no slower than the matched control.

Both retrained arms on the RTX 6000 Ada node have a lower AUC than the A40 reference, which is why the
comparison is restricted to one GPU type ([section 7](#7-limitations-and-notes)).

## 5. Failure analysis

The evaluation episodes also log the ground-truth subtask each episode reaches (`eval_stages.csv`). The column
*Reached S1 / S2 …* of [Appendix A](#appendix-a-every-rl-run) gives, for the last three evaluations, the share
of episodes that reach each subtask; the last value is the done stage. The logger uses the environment's subtask
labels:

- stick-push: S1 Carry, S2 Push, S3 done;
- plate-slide: S1 Push, S2 done;
- door-open: the 2-subtask labels, S1 Pull (the handle is grasped) and S2 done, also for the runs with the
  3-subtask PRM.

The failures group as follows:

- **stick-push-v2.** Most failing runs never leave S0 (Grasp), with 0 % reaching S1: TimeRewarder seed 100,
  `prm_unif` seed 100, the g<sub>φ</sub>-without-negatives seed 300 and all Sparse-only seeds. The
  `prm_diff_va` seed 200 is different: it reaches Carry in 50 % of the episodes but never reaches Push. In the `prm_unif` seed-100 rollout of [the README](README.md#evaluation-rollouts-on-stick-push-v2),
  g<sub>φ</sub> misclassifies the policy's motion as S1, so progress rises while the stick is never grasped.
- **door-open-v2.** With the 3-subtask PRM, `prm_unif` grasps the handle in 36.7–53.3 % of the episodes on
  every seed but never opens the door. `prm_diff` fails only on seed 300, where 30.0 % of the episodes grasp the
  handle. With the 2-subtask PRM, both weightings grasp the handle in at most 16.7 % of the episodes
  ([section 6](#6-additional-runs)).
  TimeRewarder, which has no subtask detector, succeeds on every seed; door-open performance therefore still
  depends on accurate subtask classification.
- **plate-slide-v2.** Only Sparse-only fails (seeds 100 and 300), never reaching S1.

## 6. Additional runs

These runs are not in the paper's tables. Each changes one setting relative to a paper configuration and is
kept because it was part of the same study.

<!-- generated:additional -->
| Run group | Seeds | Final success (%) | Per seed (%) | AUC |
|---|---|---|---|---|
| stick-push-v2, prm_diff with duration-proportional weights | 100 / 200 / 300 | 98.9 ± 1.9 (3/3) | 100.0 / 100.0 / 96.7 | 0.419 ± 0.167 |
| plate-slide-v2, prm_diff, state machine EMA 0.5 / fwd 2 | 100 / 200 / 300 | 100.0 ± 0.0 (3/3) | 100.0 / 100.0 / 100.0 | 0.627 ± 0.285 |
| door-open-v2 (3 subtasks), prm_diff, state machine EMA 0.7 / fwd 1 | 100 / 200 / 300 | 0.0 ± 0.0 (0/3) | 0.0 / 0.0 / 0.0 | 0.000 ± 0.000 |
| door-open-v2 (2 subtasks), prm_diff_va | 100 / 200 / 300 | 0.0 ± 0.0 (0/3) | 0.0 / 0.0 / 0.0 | 0.000 ± 0.000 |
| door-open-v2 (2 subtasks), prm_unif | 100 / 200 / 300 | 0.0 ± 0.0 (0/3) | 0.0 / 0.0 / 0.0 | 0.000 ± 0.000 |
| door-open-v2 (2 subtasks), prm_diff_va, state machine EMA 0.5 / fwd 2 | 100 | 0.0 (0/1) | 0.0 | 0.000 |
| door-open-v2 (2 subtasks), PRM v1 checkpoints, difficulty weights | 100 | 66.7 (1/1) | 66.7 | 0.098 |
<!-- /generated:additional -->

- **Duration-proportional weights** on stick-push ([0.401, 0.446, 0.153], the "Time" row of the paper's
  Table 3) solve 3/3 seeds. They ran on RTX 6000 Ada, so their AUC is not comparable with the A40 rows.
- **State-machine settings.** Plate-slide `prm_diff` also succeeds on every seed with the stick-push setting
  (EMA 0.5 / forward 2). The 3-subtask door-open `prm_diff` with the plate-slide setting (EMA 0.7 / forward 1)
  fails on all three seeds.
- **2-subtask door-open PRM.** `prm_diff_va` and `prm_unif` fail on all seeds, and so does `prm_diff_va` with
  EMA 0.5 / forward 2 (one seed). The same 2-subtask setup with the PRM v1 checkpoints reaches 66.7 % on its
  single seed.

## 7. Limitations and notes

**Reproducibility.**

- DrQ-v2 with EGL rendering is not bit-reproducible on GPU: the same seed and configuration give different
  curves. Each seed is therefore an independent draw, and three seeds per arm cannot establish significance.
- GPU type affects learning speed. The main-table runs used A40 GPUs; the Sparse-only, negative-augmentation and
  duration-weight runs used RTX 6000 Ada GPUs. AUC and frames-to-success are compared only within one GPU type.

**Data and code not in this repository.**

- The PRM data and checkpoints used in the paper are not distributed. The README describes how to regenerate
  them; retrained checkpoints will differ numerically.
- The launch command of the paper's 3-subtask door-open g<sub>φ</sub> was not archived. Table 4 of the paper and
  the README recipe use the training-script defaults. The relabelling script `prm/relabel_door_open_3stage.py`
  was rebuilt from the documented rule after the original was lost.
- The outputs of the offline analyses (RQ1–RQ3) are not included. The repository does not contain the scripts
  for the paper's Figures 2, 6 and 7, Table 7, the bootstrap confidence intervals and τ correlations of
  Table 6, or the Time / *L* / *τ* / *D* rows of Table 3. The scripts that compute the underlying quantities
  are in `prm/`.
- The PRM v1 study evaluated 26 saved snapshots per run post hoc; the script that drove this sweep is not
  included. `prm/eval_stick_push_std_vs_strict.py` evaluates one snapshot under both success criteria.

**Run conventions and checkpoint names.**

- The door-open Sparse-only runs loaded the 2-subtask door-open PRM with its state machine (EMA 0.7 / forward 1).
  With α = 0 the PRM adds no reward, so this does not affect the result.
- The checkpoints of the 3-subtask door-open runs had the same file names as the 2-subtask ones in their own
  directory. The column `prm_checkpoint_set` of `runs.csv` distinguishes them. The release launcher uses the
  distinct names `door-open-v2-3stage_*`.
- The f<sub>θ</sub> files with `prm_diff` weights keep the `prm_diff_va` label in their `weight_mode` field. The
  runtime weights are the `prm_diff` ones (`make_v1w_ckpt.py --keep_v2_label`).

**Paper text versus the retained data.**

- In Table 1 of the paper, the plate-slide `prm_diff` entry carries a footnote mark (a) without a footnote text.
- The "≈ 110k frames" for plate-slide `prm_diff` in section 5.2 refers to the seed-mean curve (section 3 above);
  per seed, the first 100 % evaluations are at 90k, 110k and 50k frames.
- The false-advance rate of the main-table g<sub>φ</sub> is 23.75 % in the retained data; the paper's Table 9
  rounds it to 23.7 %.

**Excluded runs.** Earlier exploratory runs are not part of this page:

- four preliminary GPU runs of 200k frames;
- three CPU runs stopped early;
- PRM v1 development runs evaluated under a different protocol.

## Appendix A: every RL run

One row per run. *SM* is the state machine's EMA / forward-frames setting. *Reached S1 / S2 …* is the share of
evaluation episodes (last three evaluations) that reach each ground-truth subtask, up to the done stage (labels
as in [section 5](#5-failure-analysis)). *Paper* names the table that uses the run.

<!-- generated:all_runs -->
| Run | GPU | SM (EMA / fwd) | Final (%) | AUC | First ≥ 50 % | First ≥ 80 % | First 100 % | Reached S1 / S2 … (%) | Paper |
|---|---|---|---|---|---|---|---|---|---|
| `stick-push_prm_diff_duration_weights_s100` | RTX 6000 Ada | 0.5 / 2 | 100.0 | 0.324 | 170k | 190k | 190k | 100.0 / 100.0 / 100.0 | – |
| `stick-push_prm_diff_duration_weights_s200` | RTX 6000 Ada | 0.5 / 2 | 100.0 | 0.612 | 100k | 100k | 110k | 100.0 / 100.0 / 100.0 | – |
| `stick-push_prm_diff_duration_weights_s300` | RTX 6000 Ada | 0.5 / 2 | 96.7 | 0.320 | 150k | 150k | 230k | 100.0 / 100.0 / 96.7 | – |
| `stick-push_prm_diff_gphi_noneg_s100` | RTX 6000 Ada | 0.5 / 2 | 100.0 | 0.640 | 80k | 80k | 140k | 100.0 / 100.0 / 100.0 | Table 9 |
| `stick-push_prm_diff_gphi_noneg_s200` | RTX 6000 Ada | 0.5 / 2 | 100.0 | 0.592 | 110k | 110k | 130k | 100.0 / 100.0 / 100.0 | Table 9 |
| `stick-push_prm_diff_gphi_noneg_s300` | RTX 6000 Ada | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 / 0.0 | Table 9 |
| `stick-push_prm_diff_gphi_retrained_s100` | RTX 6000 Ada | 0.5 / 2 | 100.0 | 0.544 | 110k | 120k | 160k | 100.0 / 100.0 / 100.0 | Table 9 |
| `stick-push_prm_diff_gphi_retrained_s200` | RTX 6000 Ada | 0.5 / 2 | 96.7 | 0.300 | 170k | 190k | 200k | 100.0 / 100.0 / 96.7 | Table 9 |
| `stick-push_prm_diff_gphi_retrained_s300` | RTX 6000 Ada | 0.5 / 2 | 100.0 | 0.296 | 170k | 210k | 230k | 100.0 / 100.0 / 100.0 | Table 9 |
| `stick-push_prm_diff_s100` | A40 | 0.5 / 2 | 100.0 | 0.636 | 80k | 110k | 120k | 100.0 / 100.0 / 100.0 | Table 1; Table 2; Table 9 |
| `stick-push_prm_diff_s200` | A40 | 0.5 / 2 | 96.7 | 0.736 | 50k | 80k | 80k | 100.0 / 100.0 / 96.7 | Table 1; Table 2; Table 9 |
| `stick-push_prm_diff_s300` | A40 | 0.5 / 2 | 100.0 | 0.640 | 90k | 110k | 120k | 100.0 / 100.0 / 100.0 | Table 1; Table 2; Table 9 |
| `stick-push_prm_diff_va_s100` | A40 | 0.5 / 2 | 76.7 | 0.076 | 230k | 250k | 250k | 96.7 / 96.7 / 76.7 | Table 2 |
| `stick-push_prm_diff_va_s200` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 50.0 / 0.0 / 0.0 | Table 2 |
| `stick-push_prm_diff_va_s300` | A40 | 0.5 / 2 | 100.0 | 0.580 | 110k | 110k | 110k | 100.0 / 100.0 / 100.0 | Table 2 |
| `stick-push_prm_unif_s100` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 / 0.0 | Table 1; Table 2 |
| `stick-push_prm_unif_s200` | A40 | 0.5 / 2 | 100.0 | 0.460 | 140k | 160k | 160k | 100.0 / 100.0 / 100.0 | Table 1; Table 2 |
| `stick-push_prm_unif_s300` | A40 | 0.5 / 2 | 100.0 | 0.528 | 130k | 140k | 140k | 100.0 / 100.0 / 100.0 | Table 1; Table 2 |
| `stick-push_sparse_only_s100` | RTX 6000 Ada | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 / 0.0 | Table 2; Table 8 |
| `stick-push_sparse_only_s200` | RTX 6000 Ada | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 / 0.0 | Table 2; Table 8 |
| `stick-push_sparse_only_s300` | RTX 6000 Ada | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 / 0.0 | Table 2; Table 8 |
| `stick-push_timerewarder_s100` | A40 | – | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 / 0.0 | Table 1 |
| `stick-push_timerewarder_s200` | A40 | – | 100.0 | 0.804 | 50k | 50k | 80k | 100.0 / 100.0 / 100.0 | Table 1 |
| `stick-push_timerewarder_s300` | A40 | – | 100.0 | 0.856 | 40k | 40k | 40k | 100.0 / 100.0 / 100.0 | Table 1 |
| `plate-slide_prm_diff_s100` | A40 | 0.7 / 1 | 100.0 | 0.700 | 80k | 90k | 90k | 100.0 / 100.0 | Table 1 |
| `plate-slide_prm_diff_s200` | A40 | 0.7 / 1 | 100.0 | 0.608 | 100k | 110k | 110k | 100.0 / 100.0 | Table 1 |
| `plate-slide_prm_diff_s300` | A40 | 0.7 / 1 | 100.0 | 0.856 | 40k | 40k | 50k | 100.0 / 100.0 | Table 1 |
| `plate-slide_prm_diff_sm05_s100` | A40 | 0.5 / 2 | 100.0 | 0.700 | 80k | 80k | 80k | 100.0 / 100.0 | – |
| `plate-slide_prm_diff_sm05_s200` | A40 | 0.5 / 2 | 100.0 | 0.868 | 40k | 40k | 40k | 100.0 / 100.0 | – |
| `plate-slide_prm_diff_sm05_s300` | A40 | 0.5 / 2 | 100.0 | 0.312 | 170k | 180k | 190k | 100.0 / 100.0 | – |
| `plate-slide_prm_diff_va_s100` | A40 | 0.7 / 1 | 100.0 | 0.748 | 70k | 70k | 70k | 100.0 / 100.0 | Appendix A.11 (AUC) |
| `plate-slide_prm_diff_va_s200` | A40 | 0.7 / 1 | 100.0 | 0.864 | 30k | 50k | 50k | 100.0 / 100.0 | Appendix A.11 (AUC) |
| `plate-slide_prm_diff_va_s300` | A40 | 0.7 / 1 | 100.0 | 0.840 | 30k | 60k | 60k | 100.0 / 100.0 | Appendix A.11 (AUC) |
| `plate-slide_prm_unif_s100` | A40 | 0.7 / 1 | 100.0 | 0.844 | 40k | 60k | 60k | 100.0 / 100.0 | Table 1 |
| `plate-slide_prm_unif_s200` | A40 | 0.7 / 1 | 100.0 | 0.840 | 50k | 50k | 50k | 100.0 / 100.0 | Table 1 |
| `plate-slide_prm_unif_s300` | A40 | 0.7 / 1 | 100.0 | 0.852 | 40k | 40k | 50k | 100.0 / 100.0 | Table 1 |
| `plate-slide_sparse_only_s100` | RTX 6000 Ada | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | Table 8 |
| `plate-slide_sparse_only_s200` | RTX 6000 Ada | 0.7 / 1 | 100.0 | 0.276 | 190k | 190k | 200k | 100.0 / 100.0 | Table 8 |
| `plate-slide_sparse_only_s300` | RTX 6000 Ada | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | Table 8 |
| `plate-slide_timerewarder_s100` | A40 | – | 100.0 | 0.940 | 20k | 20k | 20k | 100.0 / 100.0 | Table 1 |
| `plate-slide_timerewarder_s200` | A40 | – | 100.0 | 0.856 | 40k | 50k | 50k | 100.0 / 100.0 | Table 1 |
| `plate-slide_timerewarder_s300` | A40 | – | 100.0 | 0.824 | 50k | 50k | 50k | 100.0 / 100.0 | Table 1 |
| `door-open-2stage_prm_diff_va_s100` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | – |
| `door-open-2stage_prm_diff_va_s200` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | – |
| `door-open-2stage_prm_diff_va_s300` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 16.7 / 0.0 | – |
| `door-open-2stage_prm_diff_va_sm05_s100` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 16.7 / 0.0 | – |
| `door-open-2stage_prm_unif_s100` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 6.7 / 0.0 | – |
| `door-open-2stage_prm_unif_s200` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 13.3 / 0.0 | – |
| `door-open-2stage_prm_unif_s300` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 6.7 / 0.0 | – |
| `door-open-2stage_prm_v1_diff_s100` | A40 | 0.7 / 1 | 66.7 | 0.098 | 220k | 250k | never | 86.7 / 66.7 | – |
| `door-open_prm_diff_s100` | A40 | 0.5 / 2 | 83.3 | 0.312 | 150k | 220k | 250k | 100.0 / 83.3 | Table 1 |
| `door-open_prm_diff_s200` | A40 | 0.5 / 2 | 100.0 | 0.788 | 60k | 60k | 60k | 100.0 / 100.0 | Table 1 |
| `door-open_prm_diff_s300` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 30.0 / 0.0 | Table 1 |
| `door-open_prm_diff_sm07_s100` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | – |
| `door-open_prm_diff_sm07_s200` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | – |
| `door-open_prm_diff_sm07_s300` | A40 | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 43.3 / 0.0 | – |
| `door-open_prm_unif_s100` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 36.7 / 0.0 | Table 1 |
| `door-open_prm_unif_s200` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 53.3 / 0.0 | Table 1 |
| `door-open_prm_unif_s300` | A40 | 0.5 / 2 | 0.0 | 0.000 | never | never | never | 53.3 / 0.0 | Table 1 |
| `door-open_sparse_only_s100` | RTX 6000 Ada | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | Table 8 |
| `door-open_sparse_only_s200` | RTX 6000 Ada | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | Table 8 |
| `door-open_sparse_only_s300` | RTX 6000 Ada | 0.7 / 1 | 0.0 | 0.000 | never | never | never | 0.0 / 0.0 | Table 8 |
| `door-open_timerewarder_s100` | A40 | – | 100.0 | 0.760 | 40k | 40k | 40k | 100.0 / 100.0 | Table 1 |
| `door-open_timerewarder_s200` | A40 | – | 100.0 | 0.832 | 20k | 20k | 90k | 100.0 / 100.0 | Table 1 |
| `door-open_timerewarder_s300` | A40 | – | 100.0 | 0.940 | 10k | 30k | 30k | 100.0 / 100.0 | Table 1 |
<!-- /generated:all_runs -->

## Appendix B: PRM v1 study

Before the pointer architecture, an earlier PRM (v1) was compared with TimeRewarder on stick-push. PRM v1 uses a
causal GRU g<sub>φ</sub> without the pointer head and the v1 f<sub>θ</sub>, with difficulty weights
*D<sub>k</sub>* log(1 + *L<sub>k</sub>* / *D<sub>k</sub>*) or uniform weights. The study comprises 21 runs:

- seeds 3, 4 and 5, 250k frames, code in [RL_prm_v1/](RL_prm_v1/), launcher `scripts/run_prm_v1_study.sh`;
- Track A uses the dense reward plus the success bonus, Track B the dense reward only;
- the PRM receives cubic-resized 224 px frames, as in its training.

Each run was evaluated after training: 26 saved snapshots, 50 episodes each, evaluation seed 1000. The table
reports the last snapshot (248k frames) under two success criteria:

- **Standard**: the environment's success flag, as in training.
- **Strict**: additionally requires the gripper to keep holding the stick (within 5.5 cm of the hand and
  lifted) for at least 90 % of the push period and of the success steps, and at the first success step. The
  exact rule is in [prm/eval_stick_push_std_vs_strict.py](prm/eval_stick_push_std_vs_strict.py).

The per-snapshot curves are in [prm_v1_study.csv](reports/results_table/prm_v1_study.csv).

<!-- generated:prm_v1_study -->
| Track | Method | Standard success at 248k (s3 / s4 / s5, %) | Strict success at 248k (s3 / s4 / s5, %) | Seeds ≥ 50 % (strict) |
|---|---|---|---|---|
| A: dense + success bonus | TimeRewarder | 100.0 / 100.0 / 100.0 | 38.0 / 86.0 / 98.0 | 2/3 |
| A: dense + success bonus | PRM v1, difficulty weights | 100.0 / 100.0 / 10.0 | 88.0 / 66.0 / 0.0 | 2/3 |
| A: dense + success bonus | PRM v1, uniform weights | 100.0 / 100.0 / 100.0 | 50.0 / 12.0 / 98.0 | 2/3 |
| A: dense + success bonus | Sparse-only | 0.0 / 10.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0/3 |
| B: dense only | TimeRewarder | 38.0 / 62.0 / 0.0 | 36.0 / 62.0 / 0.0 | 1/3 |
| B: dense only | PRM v1, difficulty weights | 2.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0/3 |
| B: dense only | PRM v1, uniform weights | 8.0 / 4.0 / 76.0 | 6.0 / 0.0 / 4.0 | 0/3 |
<!-- /generated:prm_v1_study -->

With the success bonus (Track A), the PRM v1 did not learn more reliably than TimeRewarder under the strict
criterion: 2/3 seeds for each method. With the dense reward alone (Track B), PRM v1 with difficulty weights
learned on no seed, against 1/3 for TimeRewarder.
