"""Storage requirement estimator for Phase 2B full-dataset preprocessing.

Measures exact disk and in-memory sizes across the 10 pilot NPZ files for:
  1. Uncompressed float32 images + uint8 mask
  2. Compressed float32 NPZ (current pilot format)
  3. Experimental compressed float16 NPZ (float16 images + uint8 mask)

Extrapolates to train (876), val (187), test (188), and all (1,251) patients
and compares against currently available disk space.
"""

from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_brats import load_config  # noqa: E402

SPLIT_COUNTS = {
    "train": 876,
    "val": 187,
    "test": 188,
    "total": 1251,
}
GB_DIV = float(1024**3)
MB_DIV = float(1024**2)


def _scale_bytes(avg_bytes: float, max_bytes: float) -> dict[str, Any]:
    """Scale per-patient bytes to split and full-dataset GB estimates."""
    est = {}
    for k, n in SPLIT_COUNTS.items():
        est[f"{k}_mean_gb"] = round((avg_bytes * n) / GB_DIV, 3)
        est[f"{k}_upper_bound_gb"] = round((max_bytes * n) / GB_DIV, 3)
    return est


def estimate_storage(config_path: Path) -> dict[str, Any]:
    """Measure pilot file sizes and compute split/full-dataset storage estimates."""
    cfg = load_config(config_path)
    pilot_dir = Path(cfg["paths"]["pilot_output_dir"])
    meta_df = pd.read_csv(pilot_dir / "pilot_preprocessing_metadata.csv")
    if len(meta_df) != 10:
        raise AssertionError(f"Expected 10 pilot rows in metadata, got {len(meta_df)}")

    uncomp_f32_bytes: list[int] = []
    comp_f32_bytes: list[int] = []
    comp_f16_bytes: list[int] = []
    per_patient: list[dict[str, Any]] = []

    for _, row in meta_df.iterrows():
        pid = str(row["patient_id"])
        npz_path = pilot_dir / str(row["npz_file"])
        f32_disk = int(npz_path.stat().st_size)

        with np.load(npz_path, allow_pickle=False) as data:
            img = data["image"]
            seg = data["seg"]
            uncomp = int(img.nbytes + seg.nbytes)

            # Experimental float16 compressed NPZ measurement in memory (zero disk writes)
            buf = io.BytesIO()
            np.savez_compressed(
                buf,
                image=img.astype(np.float16),
                seg=seg,
                patient_id=data["patient_id"],
                modality_order=data["modality_order"],
                original_shape_dhw=data["original_shape_dhw"],
                processed_shape_dhw=data["processed_shape_dhw"],
                crop_bbox_dhw=data["crop_bbox_dhw"],
                norm_means=data["norm_means"],
                norm_stds=data["norm_stds"],
                norm_fg_counts=data["norm_fg_counts"],
                label_mapping_json=data["label_mapping_json"],
                config_version=data["config_version"],
                preprocessing_config_json=data["preprocessing_config_json"],
            )
            f16_mem_size = int(buf.tell())
            buf.close()

        uncomp_f32_bytes.append(uncomp)
        comp_f32_bytes.append(f32_disk)
        comp_f16_bytes.append(f16_mem_size)

        per_patient.append(
            {
                "patient_id": pid,
                "processed_shape_dhw": str(row["processed_shape_dhw"]),
                "uncompressed_f32_mb": round(uncomp / MB_DIV, 2),
                "compressed_f32_npz_mb": round(f32_disk / MB_DIV, 2),
                "experimental_compressed_f16_npz_mb": round(f16_mem_size / MB_DIV, 2),
            }
        )

    def _stats(arr: list[int]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "min_mb": round(float(a.min()) / MB_DIV, 2),
            "mean_mb": round(float(a.mean()) / MB_DIV, 2),
            "median_mb": round(float(np.median(a)) / MB_DIV, 2),
            "std_mb": round(float(a.std(ddof=1)) / MB_DIV, 2),
            "max_mb": round(float(a.max()) / MB_DIV, 2),
        }

    u_stats = _stats(uncomp_f32_bytes)
    f32_stats = _stats(comp_f32_bytes)
    f16_stats = _stats(comp_f16_bytes)

    est_uncomp = _scale_bytes(float(np.mean(uncomp_f32_bytes)), float(np.max(uncomp_f32_bytes)))
    est_f32 = _scale_bytes(float(np.mean(comp_f32_bytes)), float(np.max(comp_f32_bytes)))
    est_f16 = _scale_bytes(float(np.mean(comp_f16_bytes)), float(np.max(comp_f16_bytes)))

    disk = shutil.disk_usage(pilot_dir)
    avail_gb = round(disk.free / GB_DIV, 2)
    # Streaming processes one patient in RAM at a time; temp disk buffer is ~0.25 GB max.
    temp_buffer_gb = 0.25
    headroom_safety_gb = 3.0

    feasible_f32_compressed = (est_f32["total_mean_gb"] + temp_buffer_gb + headroom_safety_gb) < avail_gb
    feasible_f32_uncompressed = (est_uncomp["total_mean_gb"] + temp_buffer_gb + headroom_safety_gb) < avail_gb
    feasible_f16_compressed = (est_f16["total_mean_gb"] + temp_buffer_gb + headroom_safety_gb) < avail_gb

    report = {
        "measured_pilot_patients": len(per_patient),
        "measured_pilot_total_compressed_f32_mb": round(sum(comp_f32_bytes) / MB_DIV, 2),
        "per_patient_measurements": per_patient,
        "format_per_patient_stats": {
            "uncompressed_float32": u_stats,
            "compressed_float32_npz": f32_stats,
            "experimental_compressed_float16_npz": f16_stats,
        },
        "extrapolated_dataset_estimates_gb": {
            "uncompressed_float32": est_uncomp,
            "compressed_float32_npz": est_f32,
            "experimental_compressed_float16_npz": est_f16,
        },
        "disk_status": {
            "total_gb": round(disk.total / GB_DIV, 2),
            "used_gb": round(disk.used / GB_DIV, 2),
            "available_gb": avail_gb,
            "estimated_temp_disk_buffer_gb": temp_buffer_gb,
        },
        "feasibility": {
            "compressed_float32_npz_feasible": feasible_f32_compressed,
            "uncompressed_float32_feasible": feasible_f32_uncompressed,
            "experimental_compressed_float16_npz_feasible": feasible_f16_compressed,
        },
    }

    with open(pilot_dir / "pilot_storage_estimates.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate full-dataset storage from Phase 2B pilot.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/configs/preprocessing.yaml"),
    )
    args = parser.parse_args()
    res = estimate_storage(args.config)
    print(
        json.dumps(
            {
                "format_per_patient_stats": res["format_per_patient_stats"],
                "extrapolated_dataset_estimates_gb": res["extrapolated_dataset_estimates_gb"],
                "disk_status": res["disk_status"],
                "feasibility": res["feasibility"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
