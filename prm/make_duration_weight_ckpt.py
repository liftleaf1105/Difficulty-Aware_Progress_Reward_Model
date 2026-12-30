#!/usr/bin/env python3
"""Build the duration-weighted stick-push f_theta used in the weighting-scheme ablation (paper Table 3).

w_k = mean(T_k) / sum_j mean(T_j), where T_k is the number of frames labelled stage k (k = 0 .. K-2; the last stage
is "done" and not a subtask) in each clean expert demonstration (ep_type expert_clean) of the PRM training split.
The exact ratio of the means is used, unrounded.

The output is a copy of the v2 f_theta checkpoint in which only stage_weights_w and stage_offsets_u (its cumulative
sum) change, plus two provenance keys (stage_weights_source, stage_weights_original_w). Network tensors, config and
all other metadata stay identical, which is checked before and after saving. weight_mode keeps its v2 value, so the
checkpoint loads in prm/rl_rewarder_v2.py exactly like the files used in the paper's runs.

    python prm/make_duration_weight_ckpt.py \\
        --v2_ckpt prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark.pt \\
        --data prm_data/stick-push-v2_train.npz \\
        --out prm_ckpt/stick-push-v2_ftheta_with_negproj_gphi_ztk_Lstark_durw.pt
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

V2_LABEL = "p6_D_log_1_plus_L_over_L_star_p10"
NEW_KEYS = {"stage_weights_w", "stage_offsets_u", "stage_weights_source", "stage_weights_original_w"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2_ckpt", type=Path, required=True, help="v2 f_theta checkpoint (not modified)")
    ap.add_argument("--data", type=Path, required=True, help="PRM training split, e.g. stick-push-v2_train.npz")
    ap.add_argument("--out", type=Path, required=True, help="output checkpoint")
    a = ap.parse_args()
    if a.out.resolve() == a.v2_ckpt.resolve():
        raise SystemExit("[error] --out would overwrite --v2_ckpt")

    v2 = torch.load(a.v2_ckpt, map_location="cpu", weights_only=True)
    if v2.get("weight_mode") != V2_LABEL:
        raise SystemExit(f"[error] {a.v2_ckpt}: weight_mode={v2.get('weight_mode')!r}, expected {V2_LABEL!r}")
    n_active = len(v2["stage_weights_w"])

    d = np.load(a.data, allow_pickle=False)
    m = d["ep_types"] == "expert_clean"
    S = d["stages"][m]
    if not m.any():
        raise SystemExit(f"[error] no expert_clean episodes in {a.data}")
    if not all((np.diff(s) >= 0).all() for s in S):
        raise SystemExit("[error] expert_clean stage labels are not monotone")
    if not (d["success"][m][:, -1] == 1).all():
        raise SystemExit("[error] an expert_clean demonstration does not end in success")
    T = np.stack([(S == k).sum(1) for k in range(n_active)], 1).astype(np.float64)  # (episodes, n_active)
    if not (T > 0).all():
        raise SystemExit("[error] a demonstration has an empty subtask")
    mean_T = T.mean(0)
    w = [float(x) for x in mean_T / mean_T.sum()]
    u = [0.0]
    for x in w[:-1]:
        u.append(u[-1] + x)

    s_data, s_v2 = sha256(a.data), sha256(a.v2_ckpt)
    new = dict(v2)
    new["stage_weights_w"] = w
    new["stage_offsets_u"] = u
    new["stage_weights_source"] = (f"duration weights w_k = mean(T_k)/sum_j mean(T_j) over the {int(m.sum())} "
                                   f"expert_clean demos of {a.data.name} (sha256 {s_data}); everything else from "
                                   f"{a.v2_ckpt.name} (sha256 {s_v2})")
    new["stage_weights_original_w"] = [float(x) for x in v2["stage_weights_w"]]

    changed = {k for k in set(new) | set(v2)
               if k not in v2 or k not in new or (k != "model_state_dict" and new[k] != v2[k])}
    assert changed <= NEW_KEYS, changed
    assert all(torch.equal(new["model_state_dict"][k], v2["model_state_dict"][k]) for k in v2["model_state_dict"])
    assert abs(sum(w) - 1.0) < 1e-12

    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new, a.out)
    back = torch.load(a.out, map_location="cpu", weights_only=True)
    assert back["stage_weights_w"] == w
    assert all(torch.equal(back["model_state_dict"][k], v2["model_state_dict"][k]) for k in v2["model_state_dict"])

    rec = dict(data=a.data.name, data_sha256=s_data, n_demos=int(m.sum()), mean_T=[float(x) for x in mean_T],
               sd_T=[float(x) for x in T.std(0, ddof=1)], w_duration=w, u_duration=u,
               w_original=new["stage_weights_original_w"], source_v2=a.v2_ckpt.name, source_v2_sha256=s_v2,
               out=a.out.name, out_sha256=sha256(a.out))
    a.out.with_suffix(".json").write_text(json.dumps(rec, indent=1))
    print(f"mean T_k = {mean_T.tolist()}  (sd {np.round(T.std(0, ddof=1), 3).tolist()}, n = {int(m.sum())})")
    print(f"duration w = {w}")
    print(f"{a.out}  sha256 {rec['out_sha256']}")


if __name__ == "__main__":
    main()
