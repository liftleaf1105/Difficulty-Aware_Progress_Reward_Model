# Reports

Data and scripts behind [RESULTS.md](../RESULTS.md), by research question.

| RQ | Contents |
|---|---|
| RQ1–RQ3 (offline analyses) | Not stored here: they need the PRM data and checkpoints. The scripts are in [prm/](../prm/); see the README, [Reproducing the paper](../README.md#reproducing-the-paper). |
| RQ4 and the ablations (downstream RL) | [results_table/](results_table/) and [rq4/](rq4/) |

## results_table/

| File | Contents |
|---|---|
| `runs/<run_id>/eval.csv` | Evaluation every 10k frames (10 episodes) of each of the 65 RL runs: success rate, episode reward |
| `runs/<run_id>/eval_stages.csv` | Ground-truth subtask reached in the same evaluation episodes |
| `runs.csv` | One row per run: task, method, seed, GPU, checkpoint file names and the settings read from the run's Hydra config |
| `prm_v1_study.csv` | Post-hoc evaluation curves of the PRM v1 study (21 runs; RESULTS.md, Appendix B) |
| `build_results.py` | Computes every metric, writes `all_runs.csv` and refreshes the generated tables of RESULTS.md |
| `all_runs.csv` | Output of `build_results.py`: one row per run with final success, AUC and frames to 50 / 80 / 100 % |

Run ids follow `<task>[-2stage]_<method>[_<variant>]_s<seed>`. `door-open-2stage` marks the runs with the
2-subtask door-open PRM; all other door-open PRM runs use the 3-subtask PRM.

```bash
python reports/results_table/build_results.py           # refresh all_runs.csv and RESULTS.md
python reports/results_table/build_results.py --check   # exit 1 if either is out of date
```

## rq4/

| File | Contents |
|---|---|
| `make_figures.py` | Learning curves (paper Figures 5 and 8) from `results_table/runs/`, written to `assets/` |
| `gphi_negatives_offline.json` | Offline g<sub>φ</sub> check of the negative-augmentation ablation (paper Table 9): the main-table g<sub>φ</sub> and the two seed-42 retrainings |
| `gphi_negatives_offline_seeds.json` | The same check over classifier seeds 42 / 43 / 44 (the numbers in Table 9 and RESULTS.md, section 4.3) |

Both JSON files were computed with the same code as [prm/eval_gphi_negatives.py](../prm/eval_gphi_negatives.py).
Their checkpoint paths are reduced to file names, and each row carries a short description.
