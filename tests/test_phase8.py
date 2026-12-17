"""Isolated Phase 8 unit & integration tests (Dataset, Manifest, FL Aggregation, Safety).

Uses lightweight synthetic NIfTI/NPZ files in TemporaryDirectory; requires zero
BraTS-Africa downloads, zero training launches, and modifies zero Phase 1-7 files.
"""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import yaml
from flwr.app import ArrayRecord, Message, MetricRecord, RecordDict

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_PROJECT_ROOT), str(_PROJECT_ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from federated.models.unet_fl import build_fl_model  # noqa: E402
from federated.phase8.aggregation import (  # noqa: E402
    compute_ddpf_lite_weights,
    compute_ddpf_v2_r1_weights,
)
from federated.phase8.manifest_dataset import (  # noqa: E402
    Phase8ManifestDataset,
    collate_patch_batch,
)
from federated.phase8.runner import (  # noqa: E402
    SUPPORTED_PHASE8_ALGORITHMS,
    check_storage_guard,
    compute_domain_balanced_val_dice,
    validate_client_matched_eligibility,
    verify_phase8_manifests,
)
from federated.phase8.strategy import Phase8DDPFStrategy  # noqa: E402
from preprocess_external_brats import (  # noqa: E402
    inspect_observed_labels,
    run_external_preprocessing,
    scan_external_nifti_directory,
    validate_explicit_label_schema,
)


def _make_synthetic_nifti(
    path: Path,
    arr: np.ndarray,
    affine: np.ndarray | None = None,
) -> None:
    if affine is None:
        # Standard LPS diagonal (-1, -1, +1) -> nib.aff2axcodes == ('L','P','S'), 1mm isotropic
        affine = np.diag([-1.0, -1.0, 1.0, 1.0])
    img = nib.Nifti1Image(arr, affine)
    nib.save(img, str(path))


def _base_preproc_cfg() -> dict:
    with open("/home/janani/Projects/Neuroverse/configs/preprocessing.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class TestPhase8ExternalPipeline(unittest.TestCase):
    def test_01_modality_matching_and_brats2023_label_remapping(self) -> None:
        cfg = _base_preproc_cfg()
        cfg["input"]["expected_raw_shape_xyz"] = [24, 24, 24]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            pdir = tmp_path / "raw" / "BraTS-SSA-00001-000"
            pdir.mkdir(parents=True)

            rng = np.random.default_rng(42)
            for idx, mod in enumerate(["t2f", "t1n", "t1c", "t2w"]):
                vol = np.zeros((24, 24, 24), dtype=np.float32)
                vol[4:20, 4:20, 4:20] = rng.normal(100.0 + 10.0 * idx, 15.0, size=(16, 16, 16)).astype(np.float32)
                _make_synthetic_nifti(pdir / f"BraTS-SSA-00001-000-{mod}.nii.gz", vol)

            seg = np.zeros((24, 24, 24), dtype=np.uint8)
            seg[8:14, 8:14, 8:14] = 2
            seg[9:12, 9:12, 9:12] = 1
            seg[10:12, 10:12, 10:12] = 3  # BraTS 2023 standard ET=3
            _make_synthetic_nifti(pdir / "BraTS-SSA-00001-000-seg.nii.gz", seg)

            out_dir = tmp_path / "out"
            res = run_external_preprocessing(
                input_dir=tmp_path / "raw",
                output_dir=out_dir,
                cfg=cfg,
                label_schema="brats2023_standard",
                dataset_name="brats_africa",
                domain_name="africa_1.5t",
                min_free_gb=0.1,
                show_progress=False,
            )
            self.assertEqual(res["preprocessed_valid_count"], 1)
            self.assertEqual(res["quarantined_total"], 0)
            mdf = pd.read_csv(out_dir / "preprocessed_manifest.csv")
            with np.load(mdf.iloc[0]["npz_path"], allow_pickle=False) as d:
                self.assertEqual(d["image"].shape[0], 4)
                self.assertEqual(tuple(d["modality_order"].tolist()), ("flair", "t1", "t1ce", "t2"))
                self.assertEqual(set(np.unique(d["seg"]).tolist()), {0, 1, 2, 3})
                self.assertEqual(int(np.count_nonzero(d["seg"] > 0)), int(np.count_nonzero(seg > 0)))

    def test_02_invalid_and_ambiguous_schema_rejection(self) -> None:
        with self.assertRaises(ValueError):
            validate_explicit_label_schema({0, 1, 2, 3}, "brats2021_legacy")
        with self.assertRaises(ValueError):
            validate_explicit_label_schema({0, 1, 2, 4}, "brats2023_standard")
        with self.assertRaises(ValueError):
            validate_explicit_label_schema({0, 1, 2, 3, 4}, "brats2023_standard")
        with self.assertRaises(ValueError):
            validate_explicit_label_schema({0, 1, 2, 4}, "unknown_schema")

    def test_03_missing_modality_missing_mask_and_geometry_quarantine(self) -> None:
        cfg = _base_preproc_cfg()
        cfg["input"]["expected_raw_shape_xyz"] = [20, 20, 20]

        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "raw"
            # Patient 1: Missing t2w
            p1 = raw / "P_MISSING_MOD"
            p1.mkdir(parents=True)
            for mod in ("t2f", "t1n", "t1c", "seg"):
                _make_synthetic_nifti(p1 / f"{mod}.nii.gz", np.ones((20, 20, 20), dtype=np.float32))

            # Patient 2: Missing seg
            p2 = raw / "P_MISSING_SEG"
            p2.mkdir(parents=True)
            for mod in ("t2f", "t1n", "t1c", "t2w"):
                _make_synthetic_nifti(p2 / f"{mod}.nii.gz", np.ones((20, 20, 20), dtype=np.float32))

            # Patient 3: Empty segmentation mask
            p3 = raw / "P_EMPTY_MASK"
            p3.mkdir(parents=True)
            for mod in ("t2f", "t1n", "t1c", "t2w"):
                _make_synthetic_nifti(p3 / f"{mod}.nii.gz", np.ones((20, 20, 20), dtype=np.float32))
            _make_synthetic_nifti(p3 / "seg.nii.gz", np.zeros((20, 20, 20), dtype=np.uint8))

            # Patient 4: Geometry mismatch (spacing 2x2x2 instead of 1x1x1)
            p4 = raw / "P_GEOM_BAD"
            p4.mkdir(parents=True)
            for mod in ("t2f", "t1n", "t1c", "t2w"):
                _make_synthetic_nifti(p4 / f"{mod}.nii.gz", np.ones((20, 20, 20), dtype=np.float32))
            bad_aff = np.diag([-2.0, -2.0, 2.0, 1.0])
            seg4 = np.zeros((20, 20, 20), dtype=np.uint8)
            seg4[5:10, 5:10, 5:10] = 1
            _make_synthetic_nifti(p4 / "seg.nii.gz", seg4, affine=bad_aff)

            cands, scan_quar = scan_external_nifti_directory(raw)
            self.assertEqual(len(scan_quar), 2)
            self.assertEqual(len(cands), 2)
            audit = inspect_observed_labels(cands)
            self.assertIn("P_EMPTY_MASK", audit["empty_masks"])

            out_dir = Path(tmp) / "out"
            res = run_external_preprocessing(
                input_dir=raw,
                output_dir=out_dir,
                cfg=cfg,
                label_schema="brats2023_standard",
                min_free_gb=0.1,
                show_progress=False,
            )
            self.assertEqual(res["preprocessed_valid_count"], 0)
            self.assertEqual(res["quarantined_total"], 4)
            qdf = pd.read_csv(out_dir / "quarantine_manifest.csv")
            self.assertEqual(set(qdf["patient_id"]), {"P_MISSING_MOD", "P_MISSING_SEG", "P_EMPTY_MASK", "P_GEOM_BAD"})

    def test_04_manifest_dataset_multi_root_and_mask_valid_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root_a = Path(tmp) / "brats21_root"
            root_b = Path(tmp) / "africa_root"
            root_a.mkdir()
            root_b.mkdir()

            p1 = root_a / "B21_001.npz"
            p2 = root_b / "AFR_001.npz"
            for p, val in ((p1, 1.0), (p2, 2.0)):
                img = np.full((4, 32, 32, 32), val, dtype=np.float32)
                seg = np.zeros((32, 32, 32), dtype=np.uint8)
                seg[8:16, 8:16, 8:16] = 1
                np.savez_compressed(p, image=img, seg=seg)

            df = pd.DataFrame(
                [
                    {
                        "patient_id": "B21_001",
                        "npz_path": str(p1),
                        "dataset": "brats2021",
                        "domain": "brats2021_mixed",
                        "centre": "C1",
                        "split": "train",
                        "label_schema": "brats2021_legacy",
                        "mask_valid": True,
                        "source_checksum": "abc",
                    },
                    {
                        "patient_id": "AFR_001",
                        "npz_path": str(p2),
                        "dataset": "brats_africa",
                        "domain": "africa_1.5t",
                        "centre": "LASUTH",
                        "split": "train",
                        "label_schema": "brats2023_standard",
                        "mask_valid": True,
                        "source_checksum": "def",
                    },
                ]
            )
            ds = Phase8ManifestDataset(df, mode="train", patch_size=(16, 16, 16), patches_per_load=2, seed=42)
            self.assertEqual(len(ds), 2)
            batch = collate_patch_batch([ds[0], ds[1]])
            self.assertEqual(tuple(batch["image"].shape), (4, 4, 16, 16, 16))
            self.assertEqual(tuple(batch["seg"].shape), (4, 16, 16, 16))

            # Deterministic reload check
            ds2 = Phase8ManifestDataset(df, mode="train", patch_size=(16, 16, 16), patches_per_load=2, seed=42)
            self.assertTrue(torch.equal(ds[0]["image"], ds2[0]["image"]))

            # Invalid mask rejection
            df_bad = df.copy()
            df_bad.loc[1, "mask_valid"] = False
            with self.assertRaises(ValueError):
                Phase8ManifestDataset(df_bad, require_valid_masks=True)


class TestPhase8FederatedAndSafety(unittest.TestCase):
    def test_05_ddpf_lite_preserves_sample_prior_without_simplex_clamp(self) -> None:
        cids = ["C1", "C2", "C3"]
        n_ex = {"C1": 30, "C2": 70, "C3": 900}  # C3 p_k = 0.90 > old w_max=0.40, C1 p_k = 0.03 < old w_min=0.08
        rel = {
            "C1": {"is_valid": True, "reliability_score": 1.0},
            "C2": {"is_valid": True, "reliability_score": 1.0},
            "C3": {"is_valid": True, "reliability_score": 1.0},
        }
        w_info = compute_ddpf_lite_weights(cids, n_ex, rel, agg_cfg={"reliability_threshold": 0.25})
        self.assertAlmostEqual(w_info["C1"]["weight"], 0.03, places=6)
        self.assertAlmostEqual(w_info["C2"]["weight"], 0.07, places=6)
        self.assertAlmostEqual(w_info["C3"]["weight"], 0.90, places=6)
        self.assertAlmostEqual(sum(w_info[c]["weight"] for c in cids), 1.0, places=6)

        # Reliability gating downweights unreliable C3 (R=0.40 => gate=(0.40-0.25)/0.75=0.20)
        rel_bad = {
            "C1": {"is_valid": True, "reliability_score": 1.0},
            "C2": {"is_valid": True, "reliability_score": 1.0},
            "C3": {"is_valid": True, "reliability_score": 0.40},
        }
        w_gated = compute_ddpf_lite_weights(cids, n_ex, rel_bad, agg_cfg={"reliability_threshold": 0.25})
        self.assertLess(w_gated["C3"]["weight"], 0.90)
        self.assertAlmostEqual(sum(w_gated[c]["weight"] for c in cids), 1.0, places=6)

    def test_06_ddpf_v2_r1_uplift_bounds_normalization_and_missing_diag(self) -> None:
        cids = ["C1", "C2", "C3", "C4", "C5", "C6"]
        n_ex = {"C1": 60, "C2": 100, "C3": 150, "C4": 230, "C5": 336, "C6": 90}
        rel = {c: {"is_valid": True, "reliability_score": 1.0} for c in cids}

        # Higher difficulty/diversity on minority C6 raises its weight modestly around p_k without starving C5
        diff = {"C1": 0.2, "C2": 0.2, "C3": 0.2, "C4": 0.2, "C5": 0.2, "C6": 1.0}
        div = {"C1": 0.2, "C2": 0.2, "C3": 0.2, "C4": 0.2, "C5": 0.2, "C6": 1.0}
        w_v2 = compute_ddpf_v2_r1_weights(
            cids, n_ex, diff, rel, div,
            agg_cfg={"beta_difficulty": 0.15, "beta_diversity": 0.15, "min_client_weight": 0.02, "max_client_weight": 0.70},
        )
        total_n = sum(n_ex.values())
        p_c6 = n_ex["C6"] / total_n
        self.assertGreater(w_v2["C6"]["weight"], p_c6)
        for c in cids:
            self.assertGreaterEqual(w_v2[c]["weight"], 0.02 - 1e-6)
            self.assertLessEqual(w_v2[c]["weight"], 0.70 + 1e-6)
        self.assertAlmostEqual(sum(w_v2[c]["weight"] for c in cids), 1.0, places=6)

        # Missing/NaN diagnostics revert gracefully to FedAvg * g(R_k) within bounds
        w_missing = compute_ddpf_v2_r1_weights(
            cids, n_ex, {"C1": float("nan")}, rel, None,
            agg_cfg={"beta_difficulty": 0.15, "beta_diversity": 0.15, "min_client_weight": 0.02, "max_client_weight": 0.70},
        )
        self.assertAlmostEqual(sum(w_missing[c]["weight"] for c in cids), 1.0, places=6)
        self.assertAlmostEqual(w_missing["C5"]["weight"], n_ex["C5"] / total_n, places=6)

        # Unreliable client gated out (R=0.0 => weight=0.0)
        rel_unrel = dict(rel)
        rel_unrel["C4"] = {"is_valid": False, "reliability_score": 0.0}
        w_out = compute_ddpf_v2_r1_weights(cids, n_ex, diff, rel_unrel, div)
        self.assertEqual(w_out["C4"]["weight"], 0.0)
        self.assertAlmostEqual(sum(w_out[c]["weight"] for c in cids), 1.0, places=6)

    def test_07_six_client_manifest_checks_and_strategy_diagnostics(self) -> None:
        def _df(pids, split, centre="C"):
            return pd.DataFrame(
                [
                    {
                        "patient_id": p,
                        "npz_path": f"/tmp/{p}.npz",
                        "dataset": "brats2021" if centre != "LASUTH" else "brats_africa",
                        "domain": "b21" if centre != "LASUTH" else "afr",
                        "centre": centre,
                        "split": split,
                        "label_schema": "brats2021_legacy",
                        "mask_valid": True,
                        "source_checksum": "chk",
                    }
                    for p in pids
                ]
            )

        clients = {f"C{k}": _df([f"TR_{k}_1", f"TR_{k}_2"], "train", f"C{k}" if k < 6 else "LASUTH") for k in range(1, 7)}
        vals = {"brats2021": _df(["V1"], "val"), "brats_africa": _df(["VA1"], "val", "LASUTH")}
        tests = {"brats2021": _df(["TE1"], "test"), "brats_africa": _df(["TEA1"], "test", "LASUTH")}

        info = verify_phase8_manifests(clients, vals, tests, expected_clients=("C1", "C2", "C3", "C4", "C5", "C6"))
        self.assertEqual(info["num_clients"], 6)
        self.assertTrue(info["zero_leakage_verified"])
        self.assertAlmostEqual(compute_domain_balanced_val_dice(0.80, 0.60), 0.70, places=6)

        # Client-matched forbidden on quantity_skew
        with self.assertRaises(ValueError):
            validate_client_matched_eligibility("quantity_skew")
        validate_client_matched_eligibility("combined_non_iid")
        self.assertEqual(SUPPORTED_PHASE8_ALGORITHMS, ("fedavg", "fedprox", "scaffold", "ddpf_lite", "ddpf_v2_r1"))

        # Strategy logging roundtrip check on tiny linear model
        lin = torch.nn.Linear(4, 2)
        init_sd = {k: v.clone() for k, v in lin.state_dict().items()}
        strat = Phase8DDPFStrategy(initial_global_sd=init_sd, mode="ddpf_lite", ddpf_cfg={"reliability": {}, "aggregation": {}})
        replies = []
        for idx in range(1, 7):
            req = Message(content=RecordDict(), dst_node_id=idx, message_type="train")
            sd = {k: v + 0.01 * idx for k, v in init_sd.items()}
            replies.append(
                Message(
                    content=RecordDict({"arrays": ArrayRecord(sd), "metrics": MetricRecord({"num-examples": 10 * idx, "client_num": idx, "train_task_loss": 0.5})}),
                    reply_to=req,
                )
            )
        new_arr, _ = strat.aggregate_train(1, replies)
        self.assertIsNotNone(new_arr)
        diags = strat.round_client_diagnostics[1]
        self.assertEqual(len(diags), 6)
        for col in ("reliability_score", "cos_to_median", "norm_ratio", "aggregation_weight"):
            self.assertIn(col, diags[0])

    def test_08_preservation_and_storage_guard(self) -> None:
        # Storage guard passes on real disk > 5 GB and rejects impossible requirement
        free_gb = check_storage_guard(Path("/home/janani/Projects/Neuroverse"), min_free_gb=5.0)
        self.assertGreaterEqual(free_gb, 5.0)
        with self.assertRaises(RuntimeError):
            check_storage_guard(Path("/home/janani/Projects/Neuroverse"), min_free_gb=1e9)

        # Verify frozen Phase 1-6 splits & configs untouched
        expected_hashes = {
            "/home/janani/Projects/Neuroverse/configs/preprocessing.yaml": "c3d5873d133f9671d864b66f9d97c35892bf33a53c6ea526ab99ca45ce7854a9",
            "/home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml": "3d7db2690d40b4187df002121c866eb94173a1f4414b9541dc1de7b5a30ceb6b",
            "/home/janani/Projects/Neuroverse/dataset/splits/train_patients.csv": "b001c88d769e71f05ae9c9bbdc5190a4d38e4385f88c812934cbf3774b99c1b8",
            "/home/janani/Projects/Neuroverse/dataset/splits/val_patients.csv": "46db72c9c2689612f56f8da51eb24334212a3bd34368a106d5c4dcf2718c0e40",
            "/home/janani/Projects/Neuroverse/dataset/splits/test_patients.csv": "e6fafe49979051b6d11e86403b5c5230ae3fe7b0fe1e5e9df3ce4e102e2470ff",
        }
        for path_str, digest in expected_hashes.items():
            actual = hashlib.sha256(Path(path_str).read_bytes()).hexdigest()
            self.assertEqual(actual, digest, f"Preservation violation on {path_str}")

    def test_09_ras_to_lps_reorientation(self) -> None:
        cfg = _base_preproc_cfg()
        cfg["input"]["expected_raw_shape_xyz"] = [24, 24, 24]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            p_lps = tmp_path / "raw_lps" / "P_LPS"
            p_ras = tmp_path / "raw_ras" / "P_RAS"
            p_lps.mkdir(parents=True)
            p_ras.mkdir(parents=True)

            rng = np.random.default_rng(7)
            ras_aff = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 23.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
            lps_aff = np.array([[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 23.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

            for mod in ("t2f", "t1n", "t1c", "t2w"):
                vol_lps = np.zeros((24, 24, 24), dtype=np.float32)
                vol_lps[2:14, 10:20, 4:18] = rng.normal(50.0, 10.0, size=(12, 10, 14)).astype(np.float32)
                vol_ras = vol_lps[::-1, ::-1, :].copy()
                _make_synthetic_nifti(p_lps / f"{mod}.nii.gz", vol_lps, affine=lps_aff)
                _make_synthetic_nifti(p_ras / f"{mod}.nii.gz", vol_ras, affine=ras_aff)

            seg_lps = np.zeros((24, 24, 24), dtype=np.uint8)
            seg_lps[4:10, 12:18, 6:14] = 3
            seg_ras = seg_lps[::-1, ::-1, :].copy()
            _make_synthetic_nifti(p_lps / "seg.nii.gz", seg_lps, affine=lps_aff)
            _make_synthetic_nifti(p_ras / "seg.nii.gz", seg_ras, affine=ras_aff)

            out_lps = tmp_path / "out_lps"
            out_ras = tmp_path / "out_ras"
            run_external_preprocessing(tmp_path / "raw_lps", out_lps, cfg, label_schema="brats2023_standard", min_free_gb=0.1, show_progress=False)
            run_external_preprocessing(tmp_path / "raw_ras", out_ras, cfg, label_schema="brats2023_standard", min_free_gb=0.1, show_progress=False)

            with np.load(out_lps / "npz" / "P_LPS.npz") as dl, np.load(out_ras / "npz" / "P_RAS.npz") as dr:
                np.testing.assert_allclose(dl["image"], dr["image"], atol=1e-5)
                np.testing.assert_array_equal(dl["seg"], dr["seg"])


if __name__ == "__main__":
    unittest.main()
