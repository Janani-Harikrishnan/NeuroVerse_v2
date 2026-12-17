"""Automated validation tests for Phase 1B deterministic dataset splits."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
AUDIT_DIR = PROJECT_ROOT / "dataset" / "audit"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
SPLIT_SCRIPT = PROJECT_ROOT / "scripts" / "design_splits.py"
MODALITY_COLS = ("flair_member", "t1_member", "t1ce_member", "t2_member", "seg_member")


class TestDatasetSplits(unittest.TestCase):
    """Verify exact counts, disjointness, modality completeness, and seed reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.inv = pd.read_csv(AUDIT_DIR / "patient_inventory.csv")
        cls.train = pd.read_csv(SPLITS_DIR / "train_patients.csv")
        cls.val = pd.read_csv(SPLITS_DIR / "val_patients.csv")
        cls.test = pd.read_csv(SPLITS_DIR / "test_patients.csv")

    def test_exact_partition_counts(self) -> None:
        self.assertEqual(len(self.train), 876)
        self.assertEqual(len(self.val), 187)
        self.assertEqual(len(self.test), 188)
        self.assertEqual(len(self.train) + len(self.val) + len(self.test), 1251)

    def test_zero_overlap_and_complete_coverage(self) -> None:
        train_ids = set(self.train["patient_id"])
        val_ids = set(self.val["patient_id"])
        test_ids = set(self.test["patient_id"])

        self.assertEqual(len(train_ids), 876)
        self.assertEqual(len(val_ids), 187)
        self.assertEqual(len(test_ids), 188)
        self.assertEqual(len(train_ids & val_ids), 0)
        self.assertEqual(len(train_ids & test_ids), 0)
        self.assertEqual(len(val_ids & test_ids), 0)

        inv_ids = set(self.inv["patient_id"])
        self.assertEqual(train_ids | val_ids | test_ids, inv_ids)

    def test_all_modalities_present_and_tar_referenced(self) -> None:
        combined = pd.concat([self.train, self.val, self.test], ignore_index=True)
        for col in MODALITY_COLS:
            self.assertFalse(combined[col].isna().any())
            self.assertTrue((combined[col].astype(str).str.endswith(".nii.gz")).all())
            self.assertTrue((combined[col].astype(str).str.startswith("./BraTS2021_")).all())

    def test_label_and_burden_balance(self) -> None:
        for df in (self.train, self.val, self.test):
            l1_pct = float(df["has_label_1"].mean())
            l2_pct = float(df["has_label_2"].mean())
            l4_pct = float(df["has_label_4"].mean())
            mean_burden = float(df["tumor_burden"].mean())
            self.assertAlmostEqual(l1_pct, 0.9656, delta=0.01)
            self.assertAlmostEqual(l2_pct, 0.9992, delta=0.01)
            self.assertAlmostEqual(l4_pct, 0.9736, delta=0.01)
            self.assertAlmostEqual(mean_burden, 0.01075, delta=0.001)

    def test_reproducible_rerun_with_seed_42(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            subprocess.run(
                [
                    sys.executable,
                    str(SPLIT_SCRIPT),
                    "--audit-dir",
                    str(AUDIT_DIR),
                    "--output-dir",
                    str(tmp_path),
                    "--seed",
                    "42",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for fname in ("train_patients.csv", "val_patients.csv", "test_patients.csv"):
                h_orig = hashlib.sha256((SPLITS_DIR / fname).read_bytes()).hexdigest()
                h_rerun = hashlib.sha256((tmp_path / fname).read_bytes()).hexdigest()
                self.assertEqual(h_orig, h_rerun, f"Mismatch on rerun for {fname}")


if __name__ == "__main__":
    unittest.main()
