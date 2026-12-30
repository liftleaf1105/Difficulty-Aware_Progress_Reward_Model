"""3-stage door-open wrapper: v2 architecture + v1 L/D weights + dist-to-goal target.

Same CLI as prm/train_ftheta_v2.py, with two differences: --weight_mode defaults to v1_ld, and the local-progress
target is 1 - ||delta - disp|| / ||disp|| (dist-to-goal) instead of the projection onto disp.
"""
from __future__ import annotations

import sys
from pathlib import Path
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import prm.train_ftheta_v2 as tfv2


def project_dist_to_goal(delta_pts: np.ndarray, disp_vec: np.ndarray) -> np.ndarray:
    D = float(np.linalg.norm(disp_vec)) + 1e-12
    dist = np.linalg.norm(delta_pts - disp_vec, axis=-1)
    return np.clip(1.0 - dist / D, 0.0, 1.0).astype(np.float32)


tfv2.project_onto_vec = project_dist_to_goal
tfv2.LABEL_MODE = "dist_to_goal"

if __name__ == "__main__":
    if not any(a.split("=")[0] == "--weight_mode" for a in sys.argv[1:]):
        sys.argv += ["--weight_mode", "v1_ld"]
    tfv2.main()
