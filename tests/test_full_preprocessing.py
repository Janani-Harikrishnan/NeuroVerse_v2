"""Dataset-level validation tests for Phase 2C full preprocessing."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
PREPROC_ROOT = PROJECT_ROOT / "dataset" / "preprocessed"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"


class TestFullPreprocessing(unittest.TestCase):
    """Verify Phase 2C full-dataset integrity across train/val/test splits."""

    def test_exact_file_counts_and_no_temp_files(self) -> None:
        expected = {"train": 876, "val": 187, "test": 188}
        all_ids: set[str] = set()
        for split_name, exp_n in expected.items():
            sdir = PREPROC_ROOT / split_name
            self.assertEqual(len(list(sdir.glob("*.tmp.npz"))), 0)
            npz_files = sorted(sdir.glob("BraTS2021_*.npz"))
            self.assertEqual(len(npz_files), exp_n)
            manifest_ids = set(pd.read_csv(SPLITS_DIR / f"{split_name}_patients.csv")["patient_id"])
            disk_ids = {p.stem for p in npz_files}
            self.assertEqual(disk_ids, manifest_ids)
            self.assertEqual(len(all_ids & disk_ids), 0)
            all_ids |= disk_ids
        self.assertEqual(len(all_ids), 1251)

    def test_metadata_and_zero_tumor_loss(self) -> None:
        meta = pd.read_csv(PREPROC_ROOT / "full_preprocessing_metadata.csv")
        self.assertEqual(len(meta), 1251)
        self.assertEqual(meta["patient_id"].nunique(), 1251)
        self.assertEqual(int(meta["tumor_voxels"].sum()), 120055496)
        with open(PREPROC_ROOT / "full_preprocessing_summary.json", "r", encoding="utf-8") as f:
            summary = json.load(f)
        self.assertEqual(summary["status"], "PASS")
        self.assertEqual(summary["total_patients_processed"], 1251)


if __name__ == "__main__":
    unittest.main()
