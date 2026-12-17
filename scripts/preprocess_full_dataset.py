"""Phase 2C: Full BraTS 2021 dataset preprocessing with resume, atomic writes, and validation.

Processes all 1,251 patients from Phase 1B splits into:
  - dataset/preprocessed/train/ (876)
  - dataset/preprocessed/val/   (187)
  - dataset/preprocessed/test/  (188)

Uses read-only TAR byte-offset streaming, atomic NPZ writes, safe resume,
continuous disk-space monitoring, tqdm progress bars, and full post-write
per-patient tensor & tumour-voxel validation.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import io
import json
import os
import shutil
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preprocess_brats import (  # noqa: E402
    apply_common_crop,
    compute_foreground_bbox,
    load_config,
    normalize_nonzero_zscore,
    remap_segmentation,
)

SPLIT_ORDER = ("train", "val", "test")
EXPECTED_COUNTS = {"train": 876, "val": 187, "test": 188}
MIN_FREE_DISK_GB = 3.0


def _build_tar_offset_index(tar_path: Path) -> dict[str, tuple[int, int]]:
    """Index TAR regular member byte offsets and sizes read-only."""
    index: dict[str, tuple[int, int]] = {}
    with tarfile.open(tar_path, "r") as tf:
        for m in tf:
            if m.isfile():
                index[m.name] = (int(m.offset_data), int(m.size))
    return index


def _read_nifti_by_offset(
    tar_raw: Any, offset_data: int, size_bytes: int, member_name: str
) -> tuple[np.ndarray, tuple[int, ...], np.ndarray, tuple[float, ...], str]:
    """Read a single .nii.gz TAR member via byte offset without extracting to disk."""
    tar_raw.seek(offset_data)
    gz_bytes = tar_raw.read(size_bytes)
    if len(gz_bytes) != size_bytes:
        raise IOError(f"Short read on {member_name}: {len(gz_bytes)} != {size_bytes}")
    with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes), mode="rb") as gz:
        fh = nib.FileHolder(fileobj=gz)
        img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
        shape = tuple(int(x) for x in img.shape)
        affine = np.asarray(img.affine, dtype=np.float64)
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        dtype_str = str(img.get_data_dtype())
        data = np.asarray(img.dataobj)
        trailing = gz.read()
        if len(trailing) != 0:
            raise ValueError(f"Trailing bytes in {member_name}: {len(trailing)}")
    del gz_bytes
    return data, shape, affine, zooms, dtype_str


def _verify_saved_npz(
    npz_path: Path, expected_pid: str, expected_row: dict[str, Any]
) -> dict[str, Any]:
    """Load saved NPZ and verify shape, dtype, finiteness, labels, and tumour counts."""
    with np.load(npz_path, allow_pickle=False) as d:
        img = d["image"]
        seg = d["seg"]
        saved_pid = str(d["patient_id"].item())
        saved_mods = [str(x) for x in d["modality_order"].tolist()]
        orig_shape = [int(x) for x in d["original_shape_dhw"].tolist()]
        proc_shape = [int(x) for x in d["processed_shape_dhw"].tolist()]
        crop_bbox = d["crop_bbox_dhw"].tolist()
        norm_means = [float(x) for x in d["norm_means"].tolist()]
        norm_stds = [float(x) for x in d["norm_stds"].tolist()]

    assert saved_pid == expected_pid
    assert saved_mods == ["flair", "t1", "t1ce", "t2"]
    assert img.dtype == np.float32 and img.ndim == 4 and img.shape[0] == 4
    assert seg.dtype == np.uint8 and seg.ndim == 3 and img.shape[1:] == seg.shape
    assert np.isfinite(img).all()

    uniq = set(int(x) for x in np.unique(seg).tolist())
    assert uniq.issubset({0, 1, 2, 3}), f"{expected_pid}: invalid labels {uniq}"
    c1 = int(np.count_nonzero(seg == 1))
    c2 = int(np.count_nonzero(seg == 2))
    c3 = int(np.count_nonzero(seg == 3))
    assert c1 == int(expected_row["count_label_1"]), f"{expected_pid}: L1 mismatch"
    assert c2 == int(expected_row["count_label_2"]), f"{expected_pid}: L2 mismatch"
    assert c3 == int(expected_row["count_label_4"]), f"{expected_pid}: L4->3 mismatch"

    return {
        "patient_id": expected_pid,
        "split": str(expected_row["split"]),
        "original_shape_dhw": "x".join(map(str, orig_shape)),
        "processed_shape_dhw": "x".join(map(str, proc_shape)),
        "crop_bbox_dhw": json.dumps(crop_bbox),
        "crop_volume_fraction": round(float(np.prod(proc_shape)) / float(np.prod(orig_shape)), 6),
        "tumor_voxels": c1 + c2 + c3,
        "count_label_1": c1,
        "count_label_2": c2,
        "count_label_3": c3,
        "norm_means": json.dumps([round(x, 4) for x in norm_means]),
        "norm_stds": json.dumps([round(x, 4) for x in norm_stds]),
        "npz_size_bytes": int(npz_path.stat().st_size),
        "uncompressed_tensor_bytes": int(img.nbytes + seg.nbytes),
    }


def _process_one_patient_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker: process and atomically save + verify one patient (resume-safe)."""
    tar_path = str(task["tar_path"])
    row = task["row"]
    pid = str(row["patient_id"])
    split = str(row["split"])
    out_dir = Path(task["out_dir"])
    cfg = task["cfg"]
    offsets = task["offsets"]

    final_path = out_dir / f"{pid}.npz"
    tmp_path = out_dir / f".{pid}.tmp.npz"

    # Safe resume: if valid final NPZ already exists, verify and return without rewriting.
    if final_path.exists():
        try:
            rec = _verify_saved_npz(final_path, pid, row)
            rec["resumed"] = True
            return rec
        except Exception:
            # Corrupt/incomplete previous file will be replaced atomically below.
            pass

    # Clean stale temp file if any
    if tmp_path.exists():
        tmp_path.unlink(missing_ok=True)

    inp_cfg = cfg["input"]
    mod_order: list[str] = list(inp_cfg["modality_order"])
    seg_mod: str = str(inp_cfg["segmentation_modality"])
    ref_mod: str = str(inp_cfg["reference_modality"])
    expected_xyz = tuple(int(x) for x in inp_cfg["expected_raw_shape_xyz"])
    transpose_axes = tuple(int(x) for x in inp_cfg["transpose_axes_to_dhw"])
    affine_atol = float(inp_cfg["affine_atol"])

    loaded: dict[str, np.ndarray] = {}
    affines: dict[str, np.ndarray] = {}
    with open(tar_path, "rb") as tar_raw:
        for mod in mod_order + [seg_mod]:
            mname = str(row[f"{mod}_member"])
            off, sz = offsets[mod]
            arr, shape, aff, _, _ = _read_nifti_by_offset(tar_raw, off, sz, mname)
            if shape != expected_xyz:
                raise ValueError(f"{pid} {mod}: expected {expected_xyz}, got {shape}")
            if not np.isfinite(aff).all():
                raise ValueError(f"{pid} {mod}: non-finite affine")
            if mod != seg_mod:
                arr_f32 = arr.astype(np.float32, copy=False)
                if not np.isfinite(arr_f32).all():
                    raise ValueError(f"{pid} {mod}: non-finite MRI values")
                loaded[mod] = np.transpose(arr_f32, transpose_axes).copy()
            else:
                loaded[mod] = np.transpose(arr, transpose_axes).copy()
            affines[mod] = aff
            del arr

    ref_aff = affines[ref_mod]
    for mod, aff in affines.items():
        if not np.allclose(aff, ref_aff, atol=affine_atol, rtol=0.0):
            raise ValueError(f"{pid} {mod}: affine mismatch vs {ref_mod}")

    raw_images = np.stack([loaded[m] for m in mod_order], axis=0).astype(np.float32, copy=False)
    raw_seg = loaded[seg_mod]
    del loaded

    norm_images, norm_meta = normalize_nonzero_zscore(
        raw_images, eps_std=float(cfg["normalization"]["eps_std"])
    )
    proc_seg, _ = remap_segmentation(raw_seg, cfg["segmentation"]["label_mapping"])
    orig_shape_dhw = list(proc_seg.shape)

    bbox_dhw = compute_foreground_bbox(
        raw_images, margin_dhw=tuple(int(x) for x in cfg["cropping"]["margin_dhw"])
    )
    final_images, final_seg = apply_common_crop(
        norm_images, proc_seg, bbox_dhw, verify_tumor_preservation=True
    )

    # Verify zero nonzero brain voxels outside crop box
    (d0, d1), (h0, h1), (w0, w1) = bbox_dhw
    outside_mask = np.ones(raw_seg.shape, dtype=bool)
    outside_mask[d0:d1, h0:h1, w0:w1] = False
    if np.any(raw_images[:, outside_mask] != 0.0):
        raise AssertionError(f"{pid}: nonzero MRI voxel found outside crop_bbox")

    del raw_images, raw_seg, norm_images, proc_seg, outside_mask

    np.savez_compressed(
        tmp_path,
        image=final_images.astype(np.float32, copy=False),
        seg=final_seg.astype(np.uint8, copy=False),
        patient_id=np.array(pid),
        modality_order=np.array(mod_order),
        original_shape_dhw=np.array(orig_shape_dhw, dtype=np.int32),
        processed_shape_dhw=np.array(list(final_seg.shape), dtype=np.int32),
        crop_bbox_dhw=np.array([list(p) for p in bbox_dhw], dtype=np.int32),
        norm_means=np.array(norm_meta["means"], dtype=np.float64),
        norm_stds=np.array(norm_meta["stds"], dtype=np.float64),
        norm_fg_counts=np.array(norm_meta["fg_voxel_counts"], dtype=np.int64),
        label_mapping_json=np.array(json.dumps(cfg["segmentation"]["label_mapping"], sort_keys=True)),
        config_version=np.array(str(cfg["version"])),
        preprocessing_config_json=np.array(json.dumps(cfg, sort_keys=True)),
    )
    del final_images, final_seg

    # Atomic replace after post-write validation
    rec = _verify_saved_npz(tmp_path, pid, row)
    os.replace(tmp_path, final_path)
    rec["npz_size_bytes"] = int(final_path.stat().st_size)
    rec["resumed"] = False
    gc.collect()
    return rec


def run_full_preprocessing(
    config_path: Path, workers: int = 6, min_free_gb: float = MIN_FREE_DISK_GB
) -> dict[str, Any]:
    """Preprocess all 1,251 BraTS 2021 patients across train/val/test splits."""
    cfg = load_config(config_path)
    tar_path = Path(cfg["paths"]["tar_archive"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    preproc_root = Path("/home/janani/Projects/Neuroverse/dataset/preprocessed")

    disk_start = shutil.disk_usage(preproc_root)
    free_gb_start = disk_start.free / (1024**3)
    if free_gb_start < min_free_gb:
        raise RuntimeError(f"Insufficient disk space: {free_gb_start:.2f} GB < {min_free_gb} GB")

    tar_index = _build_tar_offset_index(tar_path)

    all_tasks: list[dict[str, Any]] = []
    seen_pids: set[str] = set()
    for split_name in SPLIT_ORDER:
        df = pd.read_csv(splits_dir / f"{split_name}_patients.csv")
        if len(df) != EXPECTED_COUNTS[split_name]:
            raise ValueError(f"Split {split_name} count {len(df)} != {EXPECTED_COUNTS[split_name]}")
        out_dir = preproc_root / split_name
        out_dir.mkdir(parents=True, exist_ok=True)
        for row_dict in df.to_dict(orient="records"):
            pid = str(row_dict["patient_id"])
            if pid in seen_pids:
                raise ValueError(f"Duplicate patient across splits: {pid}")
            seen_pids.add(pid)
            mod_offsets = {}
            for mod in list(cfg["input"]["modality_order"]) + [cfg["input"]["segmentation_modality"]]:
                mname = str(row_dict[f"{mod}_member"])
                if mname not in tar_index:
                    raise FileNotFoundError(f"Missing TAR member {mname}")
                mod_offsets[mod] = tar_index[mname]
            all_tasks.append(
                {
                    "tar_path": str(tar_path),
                    "row": row_dict,
                    "out_dir": str(out_dir),
                    "cfg": cfg,
                    "offsets": mod_offsets,
                }
            )

    if len(all_tasks) != 1251:
        raise AssertionError(f"Expected 1251 tasks, got {len(all_tasks)}")

    t0 = time.time()
    records: list[dict[str, Any]] = []
    resumed_count = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_process_one_patient_worker, t): t["row"]["patient_id"]
            for t in all_tasks
        }
        pbar = tqdm(
            as_completed(futures),
            total=len(futures),
            desc="Phase 2C Preprocessing",
            unit="pt",
            dynamic_ncols=True,
        )
        for fut in pbar:
            free_gb_now = shutil.disk_usage(preproc_root).free / (1024**3)
            if free_gb_now < min_free_gb:
                executor.shutdown(wait=False, cancel_futures=True)
                raise RuntimeError(
                    f"Stopped safely: free disk space dropped to {free_gb_now:.2f} GB (< {min_free_gb} GB)"
                )
            rec = fut.result()
            records.append(rec)
            if rec.get("resumed"):
                resumed_count += 1
            pbar.set_postfix(
                pid=rec["patient_id"],
                split=rec["split"],
                free_gb=f"{free_gb_now:.1f}",
                refresh=False,
            )

    elapsed = time.time() - t0
    records_df = pd.DataFrame(records).sort_values(["split", "patient_id"]).reset_index(drop=True)
    records_df.to_csv(preproc_root / "full_preprocessing_metadata.csv", index=False)

    # Final dataset-level verification across split directories
    split_stats: dict[str, Any] = {}
    for split_name in SPLIT_ORDER:
        sub = records_df[records_df["split"] == split_name]
        sdir = preproc_root / split_name
        npz_files = sorted(sdir.glob("BraTS2021_*.npz"))
        tmp_files = list(sdir.glob("*.tmp.npz"))
        assert len(tmp_files) == 0, f"Leftover temp files in {sdir}: {tmp_files}"
        assert len(npz_files) == EXPECTED_COUNTS[split_name], f"{split_name} file count mismatch"
        assert len(sub) == EXPECTED_COUNTS[split_name]
        split_stats[split_name] = {
            "patients": int(len(sub)),
            "total_npz_gb": round(float(sub["npz_size_bytes"].sum()) / (1024**3), 3),
            "mean_npz_mb": round(float(sub["npz_size_bytes"].mean()) / (1024**2), 2),
            "min_npz_mb": round(float(sub["npz_size_bytes"].min()) / (1024**2), 2),
            "max_npz_mb": round(float(sub["npz_size_bytes"].max()) / (1024**2), 2),
            "total_tumor_voxels": int(sub["tumor_voxels"].sum()),
        }

    disk_end = shutil.disk_usage(preproc_root)
    summary = {
        "generated_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "workers": workers,
        "total_patients_processed": int(len(records_df)),
        "resumed_patients": int(resumed_count),
        "elapsed_seconds": round(elapsed, 2),
        "patients_per_second": round(len(records_df) / max(elapsed, 1e-6), 2),
        "total_npz_gb": round(float(records_df["npz_size_bytes"].sum()) / (1024**3), 3),
        "total_uncompressed_gb": round(float(records_df["uncompressed_tensor_bytes"].sum()) / (1024**3), 3),
        "mean_crop_volume_fraction": round(float(records_df["crop_volume_fraction"].mean()), 4),
        "disk_free_before_gb": round(free_gb_start, 2),
        "disk_free_after_gb": round(disk_end.free / (1024**3), 2),
        "splits": split_stats,
    }
    with open(preproc_root / "full_preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2C full BraTS 2021 preprocessing.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/configs/preprocessing.yaml"),
    )
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--min-free-gb", type=float, default=MIN_FREE_DISK_GB)
    args = parser.parse_args()

    res = run_full_preprocessing(
        args.config, workers=args.workers, min_free_gb=args.min_free_gb
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
