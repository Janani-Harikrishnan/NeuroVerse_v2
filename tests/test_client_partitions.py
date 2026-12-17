"""Automated validation tests for Phase 1C federated client partitions."""

from __future__ import annotations

import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
SPLITS_DIR = PROJECT_ROOT / "dataset" / "splits"
CLIENTS_DIR = PROJECT_ROOT / "dataset" / "clients"
SCRIPT_PATH = PROJECT_ROOT / "scripts" / "design_client_partitions.py"
CLIENT_IDS = ("C1", "C2", "C3", "C4", "C5")
SCENARIOS = (
    "iid",
    "quantity_skew",
    "tumour_burden_skew",
    "region_skew",
    "combined_non_iid",
)
MODALITY_COLS = ("flair_member", "t1_member", "t1ce_member", "t2_member", "seg_member")


class TestClientPartitions(unittest.TestCase):
    """Verify isolation, completeness, statistical heterogeneity, and reproducibility."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.train = pd.read_csv(SPLITS_DIR / "train_patients.csv")
        cls.val = pd.read_csv(SPLITS_DIR / "val_patients.csv")
        cls.test = pd.read_csv(SPLITS_DIR / "test_patients.csv")
        cls.train_ids = set(cls.train["patient_id"])
        cls.val_ids = set(cls.val["patient_id"])
        cls.test_ids = set(cls.test["patient_id"])

    def _load_scenario(self, scenario: str) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
        sdir = CLIENTS_DIR / scenario
        per_client = {cid: pd.read_csv(sdir / f"{cid}.csv") for cid in CLIENT_IDS}
        combined = pd.concat(per_client.values(), ignore_index=True)
        return per_client, combined

    def test_structural_and_leakage_invariants_all_scenarios(self) -> None:
        for scenario in SCENARIOS:
            with self.subTest(scenario=scenario):
                per_client, combined = self._load_scenario(scenario)
                self.assertEqual(len(combined), 876)
                self.assertEqual(combined["patient_id"].nunique(), 876)

                assigned_ids = set(combined["patient_id"])
                self.assertEqual(assigned_ids, self.train_ids)
                self.assertEqual(len(assigned_ids & self.val_ids), 0)
                self.assertEqual(len(assigned_ids & self.test_ids), 0)

                seen: set[str] = set()
                for cid, cdf in per_client.items():
                    self.assertGreaterEqual(len(cdf), 50)
                    self.assertTrue((cdf["client_id"] == cid).all())
                    self.assertTrue((cdf["scenario"] == scenario).all())
                    self.assertTrue((cdf["source_split"] == "train").all())
                    c_ids = set(cdf["patient_id"])
                    self.assertEqual(len(seen & c_ids), 0)
                    seen |= c_ids
                    for col in MODALITY_COLS:
                        self.assertFalse(cdf[col].isna().any())
                        self.assertTrue(
                            (cdf[col].astype(str).str.endswith(".nii.gz")).all()
                        )

    def test_iid_balance(self) -> None:
        per_client, _ = self._load_scenario("iid")
        counts = sorted(len(df) for df in per_client.values())
        self.assertEqual(counts, [175, 175, 175, 175, 176])
        burdens = [float(df["tumor_burden"].mean()) for df in per_client.values()]
        self.assertLess(max(burdens) - min(burdens), 0.001)

    def test_non_iid_heterogeneity_evidence(self) -> None:
        # Scenario B: quantity skew
        q_clients, _ = self._load_scenario("quantity_skew")
        q_counts = [len(q_clients[c]) for c in CLIENT_IDS]
        self.assertGreater(max(q_counts) / min(q_counts), 5.0)

        # Scenario C: tumour burden skew
        b_clients, _ = self._load_scenario("tumour_burden_skew")
        b_means = [float(b_clients[c]["tumor_burden"].mean()) for c in CLIENT_IDS]
        self.assertGreater(max(b_means) / min(b_means), 4.0)

        # Scenario D: region skew
        r_clients, _ = self._load_scenario("region_skew")
        p1_means = [float(r_clients[c]["prop_label_1"].mean()) for c in CLIENT_IDS]
        p2_means = [float(r_clients[c]["prop_label_2"].mean()) for c in CLIENT_IDS]
        p4_means = [float(r_clients[c]["prop_label_4"].mean()) for c in CLIENT_IDS]
        self.assertGreater(max(p1_means) - min(p1_means), 0.20)
        self.assertGreater(max(p2_means) - min(p2_means), 0.30)
        self.assertGreater(max(p4_means) - min(p4_means), 0.20)

        # Scenario E: combined non-IID
        c_clients, _ = self._load_scenario("combined_non_iid")
        c_counts = [len(c_clients[c]) for c in CLIENT_IDS]
        c_means = [float(c_clients[c]["tumor_burden"].mean()) for c in CLIENT_IDS]
        c_p2 = [float(c_clients[c]["prop_label_2"].mean()) for c in CLIENT_IDS]
        self.assertGreater(max(c_counts) / min(c_counts), 4.0)
        self.assertGreater(max(c_means) / min(c_means), 1.8)
        self.assertGreater(max(c_p2) - min(c_p2), 0.35)

    def test_deterministic_reproducibility_seed_42(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_clients = Path(tmpdir) / "clients"
            subprocess.run(
                [
                    sys.executable,
                    str(SCRIPT_PATH),
                    "--splits-dir",
                    str(SPLITS_DIR),
                    "--clients-dir",
                    str(tmp_clients),
                    "--seed",
                    "42",
                    "--skip-figures",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            for scenario in SCENARIOS:
                for cid in CLIENT_IDS:
                    orig = hashlib.sha256(
                        (CLIENTS_DIR / scenario / f"{cid}.csv").read_bytes()
                    ).hexdigest()
                    rerun = hashlib.sha256(
                        (tmp_clients / scenario / f"{cid}.csv").read_bytes()
                    ).hexdigest()
                    self.assertEqual(orig, rerun, f"Non-deterministic {scenario}/{cid}.csv")


if __name__ == "__main__":
    unittest.main()
