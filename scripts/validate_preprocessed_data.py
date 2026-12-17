"""Validation script for Phase 2B preprocessed pilot NPZ outputs.

Verifies tensor shapes, dtypes, finiteness, label mapping, zero-tumour-loss,
zero-background preservation, nonzero z-score normalization accuracy,
deterministic re-execution parity, train-only provenance, and float16 vs float32
numerical fidelity.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_brats import (  # noqa: E402
    load_config,
    load_patient_volumes_from_tar,
    preprocess_single_patient,
)


def validate_pilot(config_path: Path) -> dict[str, Any]:
    """Run exhaustive validation on the 10-patient pilot outputs."""
    cfg = load_config(config_path)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    pilot_dir = Path(cfg["paths"]["pilot_output_dir"])
    tar_path = Path(cfg["paths"]["tar_archive"])

    train_df = pd.read_csv(splits_dir / "train_patients.csv")
    val_df = pd.read_csv(splits_dir / "val_patients.csv")
    test_df = pd.read_csv(splits_dir / "test_patients.csv")
    selected_df = pd.read_csv(pilot_dir / "selected_pilot_patients.csv")

    train_ids = set(train_df["patient_id"])
    val_ids = set(val_df["patient_id"])
    test_ids = set(test_df["patient_id"])

    npz_files = sorted(pilot_dir.glob("BraTS2021_*.npz"))
    if len(npz_files) != 10:
        raise AssertionError(f"Expected 10 pilot NPZ files, found {len(npz_files)}")
    if len(selected_df) != 10 or selected_df["patient_id"].nunique() != 10:
        raise AssertionError("selected_pilot_patients.csv must contain 10 unique patients.")

    sel_ids = set(selected_df["patient_id"])
    if not sel_ids.issubset(train_ids):
        raise AssertionError("Pilot contains non-training patients!")
    if (sel_ids & val_ids) or (sel_ids & test_ids):
        raise AssertionError("Pilot leaked validation or test patients!")

    per_patient_results: list[dict[str, Any]] = []
    f16_maes: list[float] = []
    f16_rmses: list[float] = []
    f16_max_errs: list[float] = []
    f16_rel_l2s: list[float] = []

    with tarfile.open(tar_path, "r") as tf:
        for _, row in selected_df.iterrows():
            pid = str(row["patient_id"])
            npz_path = pilot_dir / f"{pid}.npz"
            if not npz_path.exists():
                raise FileNotFoundError(f"Missing pilot NPZ: {npz_path}")

            with np.load(npz_path, allow_pickle=False) as data:
                img = data["image"]
                seg = data["seg"]
                saved_pid = str(data["patient_id"].item())
                saved_mods = [str(x) for x in data["modality_order"].tolist()]
                crop_bbox = data["crop_bbox_dhw"].tolist()
                saved_means = data["norm_means"]
                saved_stds = data["norm_stds"]

            # Structural & dtype checks
            assert saved_pid == pid, f"Patient ID mismatch: {saved_pid} != {pid}"
            assert saved_mods == ["flair", "t1", "t1ce", "t2"], f"Modality order mismatch: {saved_mods}"
            assert img.dtype == np.float32, f"{pid}: expected float32, got {img.dtype}"
            assert seg.dtype == np.uint8, f"{pid}: expected uint8, got {seg.dtype}"
            assert img.ndim == 4 and img.shape[0] == 4, f"{pid}: bad img shape {img.shape}"
            assert seg.ndim == 3 and img.shape[1:] == seg.shape, f"{pid}: shape mismatch {img.shape} vs {seg.shape}"
            assert np.isfinite(img).all(), f"{pid}: non-finite values in saved image"

            # Segmentation label & tumour-voxel preservation checks
            uniq_seg = set(int(x) for x in np.unique(seg).tolist())
            assert uniq_seg.issubset({0, 1, 2, 3}), f"{pid}: unexpected seg labels {uniq_seg}"

            c1 = int(np.count_nonzero(seg == 1))
            c2 = int(np.count_nonzero(seg == 2))
            c3 = int(np.count_nonzero(seg == 3))
            assert c1 == int(row["count_label_1"]), f"{pid}: label 1 count mismatch {c1} != {row['count_label_1']}"
            assert c2 == int(row["count_label_2"]), f"{pid}: label 2 count mismatch {c2} != {row['count_label_2']}"
            assert c3 == int(row["count_label_4"]), f"{pid}: label 4->3 count mismatch {c3} != {row['count_label_4']}"
            assert (c1 + c2 + c3) == int(row["tumor_voxels"]), f"{pid}: total tumour mismatch"

            # Re-run preprocessing deterministically and verify zero-background & norm stats
            rerun_img, rerun_seg, _ = preprocess_single_patient(tf, row, cfg)
            assert np.array_equal(img, rerun_img), f"{pid}: deterministic image mismatch on re-run"
            assert np.array_equal(seg, rerun_seg), f"{pid}: deterministic seg mismatch on re-run"

            raw_img, _, _ = load_patient_volumes_from_tar(tf, row, cfg)
            (d0, d1), (h0, h1), (w0, w1) = [tuple(x) for x in crop_bbox]
            raw_crop = raw_img[:, d0:d1, h0:h1, w0:w1]

            fg_means_after: list[float] = []
            fg_stds_after: list[float] = []
            bg_max_abs = 0.0
            for c in range(4):
                bg_mask = raw_crop[c] == 0.0
                fg_mask = ~bg_mask
                if np.any(bg_mask):
                    bg_max_abs = max(bg_max_abs, float(np.max(np.abs(img[c, bg_mask]))))
                fg_vals = img[c, fg_mask].astype(np.float64)
                mu_after = float(np.mean(fg_vals))
                std_after = float(np.std(fg_vals))
                fg_means_after.append(round(mu_after, 7))
                fg_stds_after.append(round(std_after, 7))
                assert abs(mu_after) < 1e-4, f"{pid} ch {c}: nonzero fg mean {mu_after}"
                assert abs(std_after - 1.0) < 1e-3, f"{pid} ch {c}: fg std {std_after} != 1"
            assert bg_max_abs == 0.0, f"{pid}: zero background not preserved (max={bg_max_abs})"

            # Float16 vs Float32 numerical fidelity check (in memory)
            img_f16 = img.astype(np.float16)
            assert np.isfinite(img_f16).all(), f"{pid}: float16 produced non-finite values!"
            diff = np.abs(img.astype(np.float32) - img_f16.astype(np.float32))
            mae = float(np.mean(diff))
            rmse = float(np.sqrt(np.mean(diff**2)))
            max_err = float(np.max(diff))
            p999_err = float(np.percentile(diff, 99.9))
            l2_orig = float(np.linalg.norm(img.astype(np.float64)))
            rel_l2 = float(np.linalg.norm(diff.astype(np.float64)) / max(l2_orig, 1e-12))

            f16_maes.append(mae)
            f16_rmses.append(rmse)
            f16_max_errs.append(max_err)
            f16_rel_l2s.append(rel_l2)

            per_patient_results.append(
                {
                    "patient_id": pid,
                    "shape": list(img.shape),
                    "tumor_voxels_verified": c1 + c2 + c3,
                    "bg_max_abs": bg_max_abs,
                    "fg_means_after": fg_means_after,
                    "fg_stds_after": fg_stds_after,
                    "saved_raw_means": [round(float(x), 4) for x in saved_means.tolist()],
                    "saved_raw_stds": [round(float(x), 4) for x in saved_stds.tolist()],
                    "deterministic_exact_match": True,
                    "float16_comparison": {
                        "all_finite": True,
                        "mae": round(mae, 7),
                        "rmse": round(rmse, 7),
                        "max_abs_err": round(max_err, 6),
                        "p999_abs_err": round(p999_err, 6),
                        "rel_l2_err": round(rel_l2, 7),
                    },
                }
            )
            del img, seg, rerun_img, rerun_seg, raw_img, raw_crop, img_f16, diff

    summary = {
        "validation_status": "PASS",
        "validated_patients": len(per_patient_results),
        "all_from_train_split": True,
        "zero_val_test_leakage": True,
        "zero_tumor_voxels_lost": True,
        "zero_background_preserved": True,
        "deterministic_rerun_verified": True,
        "float16_overall_summary": {
            "all_patients_finite": True,
            "mean_mae": round(float(np.mean(f16_maes)), 7),
            "mean_rmse": round(float(np.mean(f16_rmses)), 7),
            "max_abs_err_across_pilot": round(float(np.max(f16_max_errs)), 6),
            "mean_rel_l2_err": round(float(np.mean(f16_rel_l2s)), 7),
        },
        "patients": per_patient_results,
    }

    out_path = pilot_dir / "pilot_validation_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Phase 2B 10-patient pilot outputs.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/configs/preprocessing.yaml"),
    )
    args = parser.parse_args()
    res = validate_pilot(args.config)
    print(
        json.dumps(
            {
                "validation_status": res["validation_status"],
                "validated_patients": res["validated_patients"],
                "float16_overall_summary": res["float16_overall_summary"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
