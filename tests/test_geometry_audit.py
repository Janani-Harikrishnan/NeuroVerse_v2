"""Automated validation tests for Phase 2A NIfTI geometry & alignment audit."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
AUDIT_DIR = PROJECT_ROOT / "dataset" / "audit"
GEOM_DIR = AUDIT_DIR / "geometry"
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "audit_nifti_geometry.py"
MODALITIES = {"flair", "t1", "t1ce", "t2", "seg"}


class TestGeometryAudit(unittest.TestCase):
    """Verify completeness, alignment invariants, and deterministic reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.meta = pd.read_csv(GEOM_DIR / "nifti_geometry_metadata.csv")
        cls.align = pd.read_csv(GEOM_DIR / "cross_modality_alignment.csv")
        with open(GEOM_DIR / "geometry_audit_summary.json", "r", encoding="utf-8") as f:
            cls.summary = json.load(f)

    def test_exact_patient_and_file_counts(self) -> None:
        self.assertEqual(self.summary["patients_audited"], 1251)
        self.assertEqual(self.summary["nifti_files_audited"], 6255)
        self.assertEqual(len(self.align), 1251)
        self.assertEqual(self.align["patient_id"].nunique(), 1251)
        self.assertEqual(len(self.meta), 6255)
        self.assertEqual(self.meta["patient_id"].nunique(), 1251)

    def test_five_modalities_per_patient_and_valid_headers(self) -> None:
        mods_per_patient = self.meta.groupby("patient_id")["modality"].apply(set)
        self.assertTrue((mods_per_patient == MODALITIES).all())
        self.assertTrue((self.meta["header_status"] == "VALID").all())
        self.assertTrue(self.meta["affine_all_finite"].all())
        self.assertTrue(self.meta["spacing_positive_finite"].all())

    def test_full_alignment_verified(self) -> None:
        self.assertEqual(self.summary["overall_status"], "PASS")
        self.assertTrue((self.align["alignment_status"] == "ALIGNED").all())
        self.assertEqual(float(self.align["max_affine_diff"].max()), 0.0)
        self.assertEqual(float(self.align["max_corner_diff_mm"].max()), 0.0)

    def test_reproducible_rerun(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_geom = Path(tmpdir)
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--audit-dir",
                    str(AUDIT_DIR),
                    "--output-dir",
                    str(tmp_geom),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for fname in ("nifti_geometry_metadata.csv", "cross_modality_alignment.csv"):
                h_orig = hashlib.sha256((GEOM_DIR / fname).read_bytes()).hexdigest()
                h_rerun = hashlib.sha256((tmp_geom / fname).read_bytes()).hexdigest()
                self.assertEqual(h_orig, h_rerun, f"Reproducibility mismatch for {fname}")


if __name__ == "__main__":
    unittest.main()
