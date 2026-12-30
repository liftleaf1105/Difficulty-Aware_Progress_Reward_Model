"""Tests for "v1 difficulty weights + v2 networks". CPU, synthetic data, no checkpoints or downloads needed.

    python prm/test_v2arch_v1w.py
"""
from __future__ import annotations

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import torch

import prm.make_v1w_ckpt as conv
import prm.rl_rewarder_v2 as rw
import prm.train_ftheta as v1
import prm.train_ftheta_v2 as v2
from prm.progress_estimator_v2 import ProgressEstimatorFTheta
from prm.relabel_door_open_3stage import relabel
from prm.stage_detector_v2 import StageDetectorGPhi

V1_LABEL, V2_LABEL = v2.WEIGHT_MODE_LABELS["v1_ld"], v2.WEIGHT_MODE_LABELS["v2_lstar"]
STAGES = ["a", "b", "c", "done"]


def fake_data(n=8, T=30, dim=16, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    steps = rng.normal(size=(n, T, dim)) * 0.1 + rng.normal(size=(1, 1, dim)) * 0.05
    stages = np.zeros((n, T), dtype=np.int64)
    for i in range(n):
        for b in np.sort(rng.choice(np.arange(3, T - 1), 3, replace=False)):
            stages[i, b:] += 1
    return {
        "z_seq": np.cumsum(steps, axis=1).astype(np.float32),
        "stages": stages,
        "ep_types": np.array(["expert_clean"] * (n - 2) + ["expert_var_speed", "neg_x"]),
        "task_ids": np.arange(n),
    }


def by_hand(data: dict, tau) -> np.ndarray:
    """w from the definition, with tau(L, D, k) supplied by the caller."""
    s = [[], [], []]
    for z, st, et in zip(data["z_seq"], data["stages"], data["ep_types"]):
        if et != "expert_clean":
            continue
        b = [0] + [int(np.argmax(st >= k + 1)) for k in range(3)]
        for k in range(3):
            seg = z[b[k] : b[k + 1] + 1]
            L = sum(float(np.linalg.norm(seg[i + 1] - seg[i])) for i in range(len(seg) - 1))
            D = float(np.linalg.norm(seg[-1] - seg[0]))
            s[k].append(D * math.log(1 + tau(L, D, k)))
    m = np.array([np.mean(x) for x in s])
    return m / m.sum()


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


class WeightFormula(unittest.TestCase):
    def test_v1_ld(self):
        d = fake_data()
        w = quiet(v2.compute_difficulty_weights_p6, d, 3, weight_mode="v1_ld")[0]["w"]
        np.testing.assert_allclose(w, by_hand(d, lambda L, D, k: L / D), rtol=1e-5)
        np.testing.assert_array_equal(w, quiet(v1.compute_difficulty_weights_p6, d, 3)[0]["w"])

    def test_default_is_v2_lstar(self):
        d = fake_data()
        stats = quiet(v2.compute_difficulty_weights_p6, d, 3)[0]
        Ls = stats["L_star"]
        np.testing.assert_allclose(stats["w"], by_hand(d, lambda L, D, k: L / Ls[k]), rtol=1e-5)
        self.assertFalse(np.allclose(stats["w"], quiet(v2.compute_difficulty_weights_p6, d, 3, weight_mode="v1_ld")[0]["w"]))
        with mock.patch.object(sys, "argv", ["x"]):
            self.assertEqual(v2.parse_args().weight_mode, "v2_lstar")

    def test_unknown_mode(self):
        with self.assertRaises(ValueError):
            v2.compute_difficulty_weights_p6(fake_data(), 3, weight_mode="nope")


class Checkpoints(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        g_cfg = dict(embed_dim=512, hidden_dim=32, num_layers=1, dropout=0.0)
        f_cfg = dict(embed_dim=512, hidden_dim=32, num_blocks=1, num_bins=51, dropout=0.0, use_gru=False, midpoint_bins=True)
        torch.save({"config": g_cfg, "model_state_dict": StageDetectorGPhi(**g_cfg).state_dict(),
                    "pointer_supervision_version": 1}, self.dir / "g.pt")
        self.f = {"config": f_cfg, "model_state_dict": ProgressEstimatorFTheta(**f_cfg).state_dict(),
                  "instructions": STAGES, "weight_mode": V2_LABEL, "anchor_training_mode": "scheduled_hard_pointer_v1",
                  "pointer_supervision_version": 1, "stage_weights_w": [0.5, 0.3, 0.2], "stage_offsets_u": [0.0, 0.5, 0.8]}
        torch.save(self.f, self.dir / "f.pt")

    def load(self, path):
        clip = mock.Mock()
        clip.encode_texts.return_value = torch.zeros(4, 512)
        with mock.patch.object(rw, "CLIPViTB16Encoder", return_value=clip):
            return rw.DifficultyPRMRewarder(self.dir / "g.pt", path, device="cpu")

    def test_rewarder_labels(self):
        for label in (V1_LABEL, V2_LABEL, "v1_ld", "v2_lstar"):
            torch.save({**self.f, "weight_mode": label}, self.dir / "x.pt")
            r = self.load(self.dir / "x.pt")
            self.assertTrue(r.use_pointer_anchors)
            np.testing.assert_allclose(r.stage_weights, [0.5, 0.3, 0.2], rtol=1e-6)
        for bad in ("something_else", None):
            torch.save({**self.f, "weight_mode": bad}, self.dir / "x.pt")
            with self.assertRaises(RuntimeError):
                self.load(self.dir / "x.pt")

    def convert(self, *extra):
        with mock.patch.object(sys, "argv", ["x", "--v2_ckpt", str(self.dir / "f.pt"), *extra]):
            quiet(conv.main)

    def test_convert(self):
        torch.save({"weight_mode": V1_LABEL, "instructions": STAGES, "stage_weights_w": [0.2, 0.3, 0.5]}, self.dir / "v1.pt")
        self.convert("--v1_ckpt", str(self.dir / "v1.pt"))
        r = self.load(self.dir / "f_v1w.pt")
        np.testing.assert_allclose(r.stage_weights, [0.2, 0.3, 0.5], rtol=1e-6)
        ck = torch.load(self.dir / "f_v1w.pt", weights_only=True)
        self.assertEqual(ck["weight_mode"], V1_LABEL)
        np.testing.assert_allclose(ck["stage_offsets_u"], [0, 0.2, 0.5])
        for k, t in self.f["model_state_dict"].items():
            self.assertTrue(torch.equal(t, ck["model_state_dict"][k]))
        self.convert("--weights", "0.2", "0.3", "0.5", "--keep_v2_label", "--out", str(self.dir / "k.pt"))
        self.assertEqual(torch.load(self.dir / "k.pt", weights_only=True)["weight_mode"], V2_LABEL)

    def test_convert_rejects(self):
        for extra in (["--weights", "0.5", "0.5"], ["--weights", "0.5", "0.5", "0.5"], ["--v1_ckpt", str(self.dir / "f.pt")]):
            with self.assertRaises(SystemExit):
                self.convert(*extra)
        self.assertFalse((self.dir / "f_v1w.pt").exists())


class Relabel(unittest.TestCase):
    def test_rule(self):
        stages = np.array([[0, 0, 0, 0, 1, 2]])
        hand = np.array([[[0, 0, 0.2], [0.3, 0, 0.2], [0.1, 0, 0.1], [0, 0, 0], [0, 0, 0], [0, 0, 0]]], dtype=np.float32)
        self.assertEqual(relabel(stages, hand, np.zeros_like(hand)).tolist(), [[0, 0, 1, 1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
