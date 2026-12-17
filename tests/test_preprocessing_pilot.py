"""Automated unit & integration tests for Phase 2B preprocessing pilot."""

from __future__ import annotations

import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))

from preprocess_brats import (  # noqa: E402
    apply_common_crop,
    compute_foreground_bbox,
    load_config,
    load_patient_volumes_from_tar,
    normalize_nonzero_zscore,
    preprocess_single_patient,
    remap_segmentation,
    save_patient_npz,
)

CONFIG_PATH = PROJECT_ROOT / "configs" / "preprocessing.yaml"
PILOT_DIR = PROJECT_ROOT / "dataset" / "preprocessed" / "pilot"


class TestPreprocessingPilot(unittest.TestCase):
    """Verify all 15 Phase 2B preprocessing and validation requirements."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(CONFIG_PATH)
        cls.selected_df = pd.read_csv(PILOT_DIR / "selected_pilot_patients.csv")
        with open(PILOT_DIR / "pilot_validation_results.json", "r", encoding="utf-8") as f:
            cls.val_summary = json.load(f)

    def test_01_label_mapping_and_invalid_rejection(self) -> None:
        raw = np.array([[[0, 1, 2, 4]]], dtype=np.uint8)
        mapped, info = remap_segmentation(raw)
        self.assertEqual(mapped.dtype, np.uint8)
        self.assertEqual(mapped.tolist(), [[[0, 1, 2, 3]]])
        self.assertEqual(info["original_tumor_voxels"], 3)
        self.assertEqual(info["processed_tumor_voxels"], 3)
        with self.assertRaises(ValueError):
            remap_segmentation(np.array([[[0, 3]]], dtype=np.uint8))

    def test_02_modality_ordering_in_pilot_outputs(self) -> None:
        for pid in self.selected_df["patient_id"]:
            with np.load(PILOT_DIR / f"{pid}.npz", allow_pickle=False) as d:
                self.assertEqual(d["modality_order"].tolist(), ["flair", "t1", "t1ce", "t2"])

    def test_03_image_and_mask_shapes_and_dtypes(self) -> None:
        self.assertEqual(len(self.selected_df), 10)
        for pid in self.selected_df["patient_id"]:
            with np.load(PILOT_DIR / f"{pid}.npz", allow_pickle=False) as d:
                img, seg = d["image"], d["seg"]
                self.assertEqual(img.dtype, np.float32)
                self.assertEqual(seg.dtype, np.uint8)
                self.assertEqual(img.ndim, 4)
                self.assertEqual(seg.ndim, 3)
                self.assertEqual(img.shape[0], 4)
                self.assertEqual(img.shape[1:], seg.shape)

    def test_04_finite_image_values(self) -> None:
        for pid in self.selected_df["patient_id"]:
            with np.load(PILOT_DIR / f"{pid}.npz", allow_pickle=False) as d:
                self.assertTrue(np.isfinite(d["image"]).all())

    def test_05_and_06_zero_background_and_normalization_correctness(self) -> None:
        syn = np.zeros((4, 4, 4, 4), dtype=np.float32)
        syn[0, 1:3, 1:3, 1:3] = np.arange(1, 9, dtype=np.float32).reshape(2, 2, 2)
        syn[1, 1:3, 1:3, 1:3] = 10.0 + np.arange(8, dtype=np.float32).reshape(2, 2, 2) * 2.5
        syn[2, 1:3, 1:3, 1:3] = 5.0 + np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        syn[3, 1:3, 1:3, 1:3] = 100.0 + np.arange(8, dtype=np.float32).reshape(2, 2, 2)
        norm, _ = normalize_nonzero_zscore(syn)
        for c in range(4):
            bg = syn[c] == 0.0
            fg = ~bg
            self.assertTrue(np.all(norm[c, bg] == 0.0))
            self.assertAlmostEqual(float(np.mean(norm[c, fg])), 0.0, places=5)
            self.assertAlmostEqual(float(np.std(norm[c, fg])), 1.0, places=5)

    def test_07_empty_foreground_handling(self) -> None:
        zeros = np.zeros((4, 4, 4, 4), dtype=np.float32)
        norm, meta = normalize_nonzero_zscore(zeros)
        self.assertTrue(np.all(norm == 0.0))
        self.assertTrue(np.isfinite(norm).all())
        self.assertEqual(meta["edge_flags"], ["empty_foreground"] * 4)

    def test_08_constant_intensity_handling(self) -> None:
        const = np.zeros((4, 4, 4, 4), dtype=np.float32)
        const[:, 1:3, 1:3, 1:3] = 42.0
        norm, meta = normalize_nonzero_zscore(const)
        self.assertTrue(np.all(norm == 0.0))
        self.assertTrue(np.isfinite(norm).all())
        self.assertEqual(meta["edge_flags"], ["constant_intensity_fallback"] * 4)

    def test_09_nan_and_inf_protection(self) -> None:
        bad_nan = np.ones((4, 3, 3, 3), dtype=np.float32)
        bad_nan[0, 0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            normalize_nonzero_zscore(bad_nan)

        bad_inf = np.ones((4, 3, 3, 3), dtype=np.float32)
        bad_inf[2, 1, 1, 1] = np.inf
        with self.assertRaises(ValueError):
            normalize_nonzero_zscore(bad_inf)

    def test_10_affine_and_geometry_consistency(self) -> None:
        row = self.selected_df.iloc[0]
        good_aff = np.eye(4, dtype=np.float64)
        bad_aff = np.eye(4, dtype=np.float64)
        bad_aff[0, 3] = 5.0
        dummy_vol = np.zeros((240, 240, 155), dtype=np.float32)
        dummy_seg = np.zeros((240, 240, 155), dtype=np.uint8)

        def _mock_read(_tf, member_name):
            if member_name.endswith("_t1.nii.gz"):
                return dummy_vol, (240, 240, 155), bad_aff, (1.0, 1.0, 1.0), "float32"
            if member_name.endswith("_seg.nii.gz"):
                return dummy_seg, (240, 240, 155), good_aff, (1.0, 1.0, 1.0), "uint8"
            return dummy_vol, (240, 240, 155), good_aff, (1.0, 1.0, 1.0), "float32"

        with patch("preprocess_brats._read_nifti_from_tar", side_effect=_mock_read):
            with self.assertRaises(ValueError):
                load_patient_volumes_from_tar(None, row, self.cfg)  # type: ignore[arg-type]

    def test_11_common_crop_consistency(self) -> None:
        raw = np.zeros((4, 16, 16, 16), dtype=np.float32)
        raw[0, 4:10, 5:12, 3:11] = 1.0
        raw[2, 5:11, 4:11, 4:12] = 2.0
        seg = np.zeros((16, 16, 16), dtype=np.uint8)
        seg[6:9, 6:9, 6:9] = 1
        bbox = compute_foreground_bbox(raw, margin_dhw=(2, 2, 2))
        self.assertEqual(bbox, ((2, 13), (2, 14), (1, 14)))
        c_img, c_seg = apply_common_crop(raw, seg, bbox, verify_tumor_preservation=True)
        self.assertEqual(c_img.shape[1:], c_seg.shape)
        self.assertEqual(c_seg.shape, (11, 12, 13))

    def test_12_tumor_voxel_preservation_pilot_and_guard(self) -> None:
        self.assertTrue(self.val_summary["zero_tumor_voxels_lost"])
        for _, row in self.selected_df.iterrows():
            pid = str(row["patient_id"])
            with np.load(PILOT_DIR / f"{pid}.npz", allow_pickle=False) as d:
                seg = d["seg"]
                self.assertEqual(int(np.count_nonzero(seg > 0)), int(row["tumor_voxels"]))

        img = np.ones((4, 10, 10, 10), dtype=np.float32)
        seg = np.zeros((10, 10, 10), dtype=np.uint8)
        seg[1, 1, 1] = 2
        with self.assertRaises(AssertionError):
            apply_common_crop(img, seg, ((2, 9), (2, 9), (2, 9)), verify_tumor_preservation=True)

    def test_13_npz_save_load_consistency(self) -> None:
        img = np.random.default_rng(42).normal(size=(4, 8, 8, 8)).astype(np.float32)
        seg = np.zeros((8, 8, 8), dtype=np.uint8)
        seg[2:4, 2:4, 2:4] = 3
        meta = {
            "patient_id": "TEST_00001",
            "modality_order": ["flair", "t1", "t1ce", "t2"],
            "original_shape_dhw": [8, 8, 8],
            "processed_shape_dhw": [8, 8, 8],
            "crop_bbox_dhw": [[0, 8], [0, 8], [0, 8]],
            "normalization": {"means": [1.0, 2.0, 3.0, 4.0], "stds": [0.5, 0.5, 0.5, 0.5], "fg_voxel_counts": [10, 10, 10, 10]},
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "test.npz"
            save_patient_npz(p, img, seg, meta, self.cfg)
            with np.load(p, allow_pickle=False) as loaded:
                self.assertTrue(np.array_equal(img, loaded["image"]))
                self.assertTrue(np.array_equal(seg, loaded["seg"]))

    def test_14_deterministic_preprocessing_from_tar(self) -> None:
        row = self.selected_df.iloc[0]
        pid = str(row["patient_id"])
        with tarfile.open(self.cfg["paths"]["tar_archive"], "r") as tf:
            img1, seg1, _ = preprocess_single_patient(tf, row, self.cfg)
            img2, seg2, _ = preprocess_single_patient(tf, row, self.cfg)
        self.assertTrue(np.array_equal(img1, img2))
        self.assertTrue(np.array_equal(seg1, seg2))
        with np.load(PILOT_DIR / f"{pid}.npz", allow_pickle=False) as d:
            self.assertTrue(np.array_equal(img1, d["image"]))
            self.assertTrue(np.array_equal(seg1, d["seg"]))

    def test_15_float16_vs_float32_numerical_comparison(self) -> None:
        f16 = self.val_summary["float16_overall_summary"]
        self.assertTrue(f16["all_patients_finite"])
        self.assertLess(f16["mean_mae"], 1e-4)
        self.assertLess(f16["max_abs_err_across_pilot"], 0.01)
        self.assertLess(f16["mean_rel_l2_err"], 5e-4)


if __name__ == "__main__":
    unittest.main()
