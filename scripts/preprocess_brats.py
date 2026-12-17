"""Reproducible, memory-efficient BraTS 2021 TAR-streaming preprocessing pipeline (Phase 2B).

Reads 5 NIfTI (.nii.gz) volumes per patient directly from the read-only TAR archive,
validates geometry against FLAIR reference, applies per-patient per-modality nonzero
z-score normalization (float32), remaps labels {0,1,2,4}->{0,1,2,3} (uint8),
applies conservative union-foreground cropping with margin, and saves compressed
per-patient NPZ files.
"""

from __future__ import annotations

import argparse
import gc
import gzip
import io
import json
import tarfile
import time
import tracemalloc
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import yaml

LABEL_MAP_DEFAULT: dict[int, int] = {0: 0, 1: 1, 2: 2, 4: 3}
EXPECTED_RAW_LABELS = {0, 1, 2, 4}


def load_config(config_path: Path) -> dict[str, Any]:
    """Load preprocessing YAML configuration."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def select_pilot_patients(train_csv_path: Path, seed: int = 42) -> pd.DataFrame:
    """Deterministically select 10 representative training patients across strata and burdens."""
    df = pd.read_csv(train_csv_path)
    if not (df["split"] == "train").all():
        raise ValueError("Non-train rows found in train_patients.csv")
    if df["patient_id"].nunique() != len(df):
        raise ValueError("Duplicate patient_ids in train_patients.csv")

    df = df.copy()
    df["prop_l1"] = df["count_label_1"] / df["tumor_voxels"].astype(float)
    df["prop_l2"] = df["count_label_2"] / df["tumor_voxels"].astype(float)
    df["prop_l4"] = df["count_label_4"] / df["tumor_voxels"].astype(float)

    rng = np.random.Generator(np.random.PCG64(seed))
    selected_rows: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()

    def _pick(mask: pd.Series, rationale: str) -> None:
        sub = df[mask & (~df["patient_id"].isin(chosen_ids))].sort_values("patient_id")
        if sub.empty:
            raise RuntimeError(f"No eligible patients for pilot bucket: {rationale}")
        idx = int(rng.integers(0, len(sub)))
        row = sub.iloc[idx].to_dict()
        row["selection_rationale"] = rationale
        chosen_ids.add(str(row["patient_id"]))
        selected_rows.append(row)

    q08 = float(df["tumor_burden"].quantile(0.08))
    q10 = float(df["tumor_burden"].quantile(0.10))
    q92 = float(df["tumor_burden"].quantile(0.92))

    _pick(df["tumor_burden"] <= q08, "Very small tumour burden (<=8th percentile, all labels)")
    _pick(
        (df["stratum"] == "L1=1_L2=1_L4=1_Q1") & (df["tumor_burden"] > q10),
        "Small tumour burden (Q1, >10th percentile)",
    )
    _pick(
        (df["stratum"] == "L1=1_L2=1_L4=1_Q2") & (df["prop_l2"] > 0.75),
        "Medium tumour burden, edema-dominant (Q2, prop_l2 > 0.75)",
    )
    _pick(
        (df["stratum"] == "L1=1_L2=1_L4=1_Q3") & (df["prop_l4"] > 0.35),
        "Medium-large tumour burden, ET-rich (Q3, prop_l4 > 0.35)",
    )
    _pick(
        (df["stratum"] == "L1=1_L2=1_L4=1_Q3") & (df["prop_l1"] > 0.25),
        "Medium-large tumour burden, NCR/NET-rich (Q3, prop_l1 > 0.25)",
    )
    _pick(df["tumor_burden"] >= q92, "Large tumour burden (>=92nd percentile, all labels)")
    _pick(
        df["label_combination"] == "L1=0_L2=1_L4=1",
        "Missing NCR/NET (label 1 absent)",
    )
    _pick(
        df["label_combination"] == "L1=1_L2=1_L4=0",
        "Missing Enhancing Tumour (label 4 absent)",
    )
    _pick(
        df["label_combination"] == "L1=0_L2=1_L4=0",
        "Edema-only lesion (labels 1 and 4 absent)",
    )
    _pick(
        df["label_combination"] == "L1=1_L2=0_L4=1",
        "Missing Edema singleton (label 2 absent)",
    )

    out_df = pd.DataFrame(selected_rows)
    if len(out_df) != 10 or out_df["patient_id"].nunique() != 10:
        raise AssertionError("Pilot selection did not yield 10 unique patients.")
    return out_df


def _read_nifti_from_tar(
    tf: tarfile.TarFile, member_name: str
) -> tuple[np.ndarray, tuple[int, ...], np.ndarray, tuple[float, ...], str]:
    """Read a single .nii.gz TAR member in memory and return array + geometry."""
    member = tf.getmember(member_name)
    raw_file = tf.extractfile(member)
    if raw_file is None:
        raise FileNotFoundError(f"Could not extract TAR member stream: {member_name}")
    with raw_file:
        gz_bytes = raw_file.read()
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
            raise ValueError(f"Unexpected trailing bytes ({len(trailing)}) in {member_name}")
    del gz_bytes
    return data, shape, affine, zooms, dtype_str


def load_patient_volumes_from_tar(
    tf: tarfile.TarFile,
    patient_row: pd.Series | dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load 4 MRI modalities + seg for one patient, validate geometry, and transpose to [D,H,W]."""
    inp_cfg = cfg["input"]
    mod_order: list[str] = list(inp_cfg["modality_order"])
    seg_mod: str = str(inp_cfg["segmentation_modality"])
    ref_mod: str = str(inp_cfg["reference_modality"])
    expected_xyz = tuple(int(x) for x in inp_cfg["expected_raw_shape_xyz"])
    transpose_axes = tuple(int(x) for x in inp_cfg["transpose_axes_to_dhw"])
    affine_atol = float(inp_cfg["affine_atol"])

    loaded_arrays: dict[str, np.ndarray] = {}
    affines: dict[str, np.ndarray] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    raw_dtypes: dict[str, str] = {}
    zooms_map: dict[str, tuple[float, ...]] = {}

    for mod in mod_order + [seg_mod]:
        member_name = str(patient_row[f"{mod}_member"])
        arr, shape, aff, zooms, dtype_str = _read_nifti_from_tar(tf, member_name)
        if shape != expected_xyz:
            raise ValueError(
                f"{patient_row['patient_id']} {mod}: expected shape {expected_xyz}, got {shape}"
            )
        if not np.isfinite(aff).all():
            raise ValueError(f"{patient_row['patient_id']} {mod}: non-finite affine")
        if mod != seg_mod:
            arr_f32 = arr.astype(np.float32, copy=False)
            if not np.isfinite(arr_f32).all():
                raise ValueError(
                    f"{patient_row['patient_id']} {mod}: NaN/Inf detected in raw MRI volume"
                )
            loaded_arrays[mod] = np.transpose(arr_f32, transpose_axes).copy()
        else:
            if not np.isfinite(arr).all():
                raise ValueError(f"{patient_row['patient_id']} seg: non-finite values")
            loaded_arrays[mod] = np.transpose(arr, transpose_axes).copy()

        affines[mod] = aff
        shapes[mod] = shape
        raw_dtypes[mod] = dtype_str
        zooms_map[mod] = zooms
        del arr

    ref_aff = affines[ref_mod]
    max_aff_diff = 0.0
    for mod, aff in affines.items():
        diff = float(np.max(np.abs(aff - ref_aff)))
        max_aff_diff = max(max_aff_diff, diff)
        if not np.allclose(aff, ref_aff, atol=affine_atol, rtol=0.0):
            raise ValueError(
                f"{patient_row['patient_id']} {mod}: affine mismatch vs {ref_mod} "
                f"(max_abs_diff={diff})"
            )

    raw_images = np.stack([loaded_arrays[m] for m in mod_order], axis=0).astype(
        np.float32, copy=False
    )
    raw_seg = loaded_arrays[seg_mod]
    del loaded_arrays

    meta = {
        "raw_shape_xyz": list(expected_xyz),
        "raw_shape_dhw": list(raw_seg.shape),
        "raw_dtypes": raw_dtypes,
        "reference_modality": ref_mod,
        "max_affine_diff_vs_ref": max_aff_diff,
        "voxel_spacing_mm": list(zooms_map[ref_mod]),
    }
    return raw_images, raw_seg, meta


def normalize_nonzero_zscore(
    images: np.ndarray, eps_std: float = 1e-8
) -> tuple[np.ndarray, dict[str, Any]]:
    """Per-modality z-score normalization over nonzero foreground voxels (in float32).

    Formula per modality channel c:
      fg_mask = (X[c] != 0)
      mu_c = mean(X[c][fg_mask])
      sigma_c = std(X[c][fg_mask])
      Y[c][fg_mask] = (X[c][fg_mask] - mu_c) / sigma_c   if sigma_c >= eps_std else 0
      Y[c][~fg_mask] = 0
    """
    if images.ndim != 4:
        raise ValueError(f"Expected 4D [C, D, H, W] image array, got shape {images.shape}")
    if not np.isfinite(images).all():
        raise ValueError("Non-finite (NaN or Inf) values encountered in input images.")

    out = np.zeros(images.shape, dtype=np.float32)
    means: list[float] = []
    stds: list[float] = []
    fg_counts: list[int] = []
    edge_flags: list[str] = []

    for c in range(images.shape[0]):
        chan = images[c]
        fg_mask = chan != 0.0
        fg_count = int(np.count_nonzero(fg_mask))
        fg_counts.append(fg_count)

        if fg_count == 0:
            means.append(0.0)
            stds.append(0.0)
            edge_flags.append("empty_foreground")
            continue

        vals = chan[fg_mask].astype(np.float64)
        mu = float(np.mean(vals))
        sigma = float(np.std(vals))
        means.append(mu)
        stds.append(sigma)

        if not np.isfinite(sigma) or sigma < eps_std:
            # Constant or near-zero variance foreground: center foreground to 0.0 safely.
            out[c, fg_mask] = 0.0
            edge_flags.append("constant_intensity_fallback")
        else:
            out[c, fg_mask] = ((vals - mu) / sigma).astype(np.float32)
            edge_flags.append("ok")

    if not np.isfinite(out).all():
        raise FloatingPointError("Non-finite values produced after normalization.")

    norm_meta = {
        "means": means,
        "stds": stds,
        "fg_voxel_counts": fg_counts,
        "edge_flags": edge_flags,
    }
    return out, norm_meta


def remap_segmentation(
    seg_raw: np.ndarray, label_map: dict[int, int] | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Remap BraTS labels {0,1,2,4} -> {0,1,2,3} as uint8 and verify tumour counts."""
    mapping = LABEL_MAP_DEFAULT if label_map is None else {int(k): int(v) for k, v in label_map.items()}
    if not np.isfinite(seg_raw).all():
        raise ValueError("Non-finite values in segmentation mask.")

    # Verify integer-valued mask labels
    unique_raw = np.unique(seg_raw)
    observed_ints: set[int] = set()
    for v in unique_raw.tolist():
        if float(v) != float(int(round(float(v)))):
            raise ValueError(f"Non-integer segmentation label detected: {v}")
        observed_ints.add(int(round(float(v))))

    unexpected = observed_ints - set(mapping.keys())
    if unexpected:
        raise ValueError(f"Unexpected segmentation labels {sorted(unexpected)}; allowed={sorted(mapping.keys())}")

    seg_int = np.rint(seg_raw).astype(np.int32) if np.issubdtype(seg_raw.dtype, np.floating) else seg_raw.astype(np.int32, copy=False)
    out = np.zeros(seg_int.shape, dtype=np.uint8)
    orig_counts: dict[int, int] = {}
    proc_counts: dict[int, int] = {}

    for src_lbl, dst_lbl in sorted(mapping.items()):
        mask = seg_int == src_lbl
        cnt = int(np.count_nonzero(mask))
        orig_counts[src_lbl] = cnt
        proc_counts[dst_lbl] = proc_counts.get(dst_lbl, 0) + cnt
        if dst_lbl != 0 and cnt > 0:
            out[mask] = np.uint8(dst_lbl)

    orig_tumor = sum(v for k, v in orig_counts.items() if k != 0)
    proc_tumor = int(np.count_nonzero(out > 0))
    if orig_tumor != proc_tumor:
        raise AssertionError(f"Tumour voxel mismatch during remapping: {orig_tumor} != {proc_tumor}")

    return out, {
        "original_label_counts": {str(k): v for k, v in orig_counts.items()},
        "processed_label_counts": {str(k): v for k, v in proc_counts.items()},
        "original_tumor_voxels": orig_tumor,
        "processed_tumor_voxels": proc_tumor,
    }


def compute_foreground_bbox(
    raw_images: np.ndarray, margin_dhw: tuple[int, int, int] = (4, 4, 4)
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Compute common [D, H, W] bounding box from union of nonzero raw MRI voxels."""
    if raw_images.ndim != 4:
        raise ValueError(f"Expected 4D [C, D, H, W] raw_images, got {raw_images.shape}")
    _, d_max, h_max, w_max = raw_images.shape
    fg = np.any(raw_images != 0.0, axis=0)
    if not np.any(fg):
        return (0, d_max), (0, h_max), (0, w_max)

    coords = np.argwhere(fg)
    mins = coords.min(axis=0)
    maxs = coords.max(axis=0) + 1
    md, mh, mw = (int(x) for x in margin_dhw)

    d0 = max(0, int(mins[0]) - md)
    d1 = min(d_max, int(maxs[0]) + md)
    h0 = max(0, int(mins[1]) - mh)
    h1 = min(h_max, int(maxs[1]) + mh)
    w0 = max(0, int(mins[2]) - mw)
    w1 = min(w_max, int(maxs[2]) + mw)
    return (d0, d1), (h0, h1), (w0, w1)


def apply_common_crop(
    images: np.ndarray,
    seg: np.ndarray,
    bbox_dhw: tuple[tuple[int, int], tuple[int, int], tuple[int, int]],
    verify_tumor_preservation: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Crop 4D images and 3D seg with identical bounding box and verify 0 tumour loss."""
    (d0, d1), (h0, h1), (w0, w1) = bbox_dhw
    if images.shape[1:] != seg.shape:
        raise ValueError(f"Image spatial shape {images.shape[1:]} != seg shape {seg.shape}")

    cropped_img = images[:, d0:d1, h0:h1, w0:w1].copy()
    cropped_seg = seg[d0:d1, h0:h1, w0:w1].copy()

    if verify_tumor_preservation:
        full_tumor = int(np.count_nonzero(seg > 0))
        crop_tumor = int(np.count_nonzero(cropped_seg > 0))
        if full_tumor != crop_tumor:
            raise AssertionError(
                f"Cropping dropped tumour voxels! full={full_tumor}, cropped={crop_tumor}, bbox={bbox_dhw}"
            )
        for lbl in (1, 2, 3):
            if int(np.count_nonzero(seg == lbl)) != int(np.count_nonzero(cropped_seg == lbl)):
                raise AssertionError(f"Cropping dropped voxels for processed label {lbl}")

    return cropped_img, cropped_seg


def preprocess_single_patient(
    tf: tarfile.TarFile,
    patient_row: pd.Series | dict[str, Any],
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run complete preprocessing pipeline for a single patient."""
    raw_images, raw_seg, load_meta = load_patient_volumes_from_tar(tf, patient_row, cfg)
    norm_cfg = cfg["normalization"]
    seg_cfg = cfg["segmentation"]
    crop_cfg = cfg["cropping"]

    norm_images, norm_meta = normalize_nonzero_zscore(
        raw_images, eps_std=float(norm_cfg["eps_std"])
    )
    proc_seg, seg_meta = remap_segmentation(raw_seg, seg_cfg["label_mapping"])

    orig_shape_dhw = list(proc_seg.shape)
    if bool(crop_cfg["enabled"]):
        bbox_dhw = compute_foreground_bbox(
            raw_images, margin_dhw=tuple(int(x) for x in crop_cfg["margin_dhw"])
        )
        final_images, final_seg = apply_common_crop(
            norm_images,
            proc_seg,
            bbox_dhw,
            verify_tumor_preservation=bool(crop_cfg["verify_all_tumor_voxels_preserved"]),
        )
    else:
        d, h, w = proc_seg.shape
        bbox_dhw = ((0, d), (0, h), (0, w))
        final_images, final_seg = norm_images, proc_seg

    # Ensure zero background remains strictly 0 outside raw nonzero mask even after crop.
    raw_fg_cropped = np.any(
        raw_images[:, bbox_dhw[0][0]:bbox_dhw[0][1], bbox_dhw[1][0]:bbox_dhw[1][1], bbox_dhw[2][0]:bbox_dhw[2][1]] != 0.0,
        axis=0,
    )
    del raw_images, raw_seg, norm_images, proc_seg

    meta = {
        "patient_id": str(patient_row["patient_id"]),
        "modality_order": list(cfg["input"]["modality_order"]),
        "original_shape_dhw": orig_shape_dhw,
        "processed_shape_dhw": list(final_seg.shape),
        "crop_bbox_dhw": [list(pair) for pair in bbox_dhw],
        "crop_volume_fraction": round(
            float(np.prod(final_seg.shape)) / float(np.prod(orig_shape_dhw)), 6
        ),
        "normalization": norm_meta,
        "segmentation": seg_meta,
        "loading_geometry": load_meta,
        "config_version": str(cfg["version"]),
        "raw_fg_voxels_in_crop": int(np.count_nonzero(raw_fg_cropped)),
    }
    return final_images, final_seg, meta


def save_patient_npz(
    output_path: Path,
    images: np.ndarray,
    seg: np.ndarray,
    meta: dict[str, Any],
    cfg: dict[str, Any],
) -> int:
    """Save compressed NPZ containing tensors and reproducible provenance metadata."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        image=images.astype(np.float32, copy=False),
        seg=seg.astype(np.uint8, copy=False),
        patient_id=np.array(meta["patient_id"]),
        modality_order=np.array(meta["modality_order"]),
        original_shape_dhw=np.array(meta["original_shape_dhw"], dtype=np.int32),
        processed_shape_dhw=np.array(meta["processed_shape_dhw"], dtype=np.int32),
        crop_bbox_dhw=np.array(meta["crop_bbox_dhw"], dtype=np.int32),
        norm_means=np.array(meta["normalization"]["means"], dtype=np.float64),
        norm_stds=np.array(meta["normalization"]["stds"], dtype=np.float64),
        norm_fg_counts=np.array(meta["normalization"]["fg_voxel_counts"], dtype=np.int64),
        label_mapping_json=np.array(json.dumps(cfg["segmentation"]["label_mapping"], sort_keys=True)),
        config_version=np.array(str(cfg["version"])),
        preprocessing_config_json=np.array(json.dumps(cfg, sort_keys=True)),
    )
    return int(output_path.stat().st_size)


def run_pilot(config_path: Path, force: bool = False) -> dict[str, Any]:
    """Execute the 10-patient preprocessing pilot on training patients only."""
    cfg = load_config(config_path)
    splits_dir = Path(cfg["paths"]["splits_dir"])
    tar_path = Path(cfg["paths"]["tar_archive"])
    pilot_dir = Path(cfg["paths"]["pilot_output_dir"])

    if pilot_dir.exists() and any(pilot_dir.iterdir()) and not force:
        raise FileExistsError(
            f"Pilot output directory already non-empty without --force: {pilot_dir}"
        )
    pilot_dir.mkdir(parents=True, exist_ok=True)

    selected_df = select_pilot_patients(splits_dir / "train_patients.csv", seed=int(cfg["seed"]))
    selected_df.to_csv(pilot_dir / "selected_pilot_patients.csv", index=False)

    tracemalloc.start()
    t_total = time.time()
    patient_records: list[dict[str, Any]] = []

    with tarfile.open(tar_path, "r") as tf:
        for _, row in selected_df.iterrows():
            t0 = time.time()
            pid = str(row["patient_id"])
            images, seg, meta = preprocess_single_patient(tf, row, cfg)
            npz_path = pilot_dir / f"{pid}.npz"
            npz_bytes = save_patient_npz(npz_path, images, seg, meta, cfg)
            dt = time.time() - t0
            current_mem, peak_mem = tracemalloc.get_traced_memory()

            uncompressed_bytes = int(images.nbytes + seg.nbytes)
            meta["npz_file"] = npz_path.name
            meta["npz_size_bytes"] = npz_bytes
            meta["uncompressed_tensor_bytes"] = uncompressed_bytes
            meta["compression_ratio"] = round(uncompressed_bytes / float(npz_bytes), 4)
            meta["elapsed_seconds"] = round(dt, 3)
            meta["tracemalloc_current_mb"] = round(current_mem / (1024**2), 2)
            meta["tracemalloc_peak_mb"] = round(peak_mem / (1024**2), 2)
            meta["selection_rationale"] = str(row["selection_rationale"])
            meta["audit_tumor_voxels"] = int(row["tumor_voxels"])
            patient_records.append(meta)

            del images, seg
            gc.collect()

    total_elapsed = time.time() - t_total
    _, overall_peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    flat_rows = []
    for r in patient_records:
        flat_rows.append(
            {
                "patient_id": r["patient_id"],
                "selection_rationale": r["selection_rationale"],
                "original_shape_dhw": "x".join(map(str, r["original_shape_dhw"])),
                "processed_shape_dhw": "x".join(map(str, r["processed_shape_dhw"])),
                "crop_bbox_dhw": json.dumps(r["crop_bbox_dhw"]),
                "crop_volume_fraction": r["crop_volume_fraction"],
                "audit_tumor_voxels": r["audit_tumor_voxels"],
                "original_tumor_voxels": r["segmentation"]["original_tumor_voxels"],
                "processed_tumor_voxels": r["segmentation"]["processed_tumor_voxels"],
                "orig_label_counts": json.dumps(r["segmentation"]["original_label_counts"]),
                "proc_label_counts": json.dumps(r["segmentation"]["processed_label_counts"]),
                "norm_means": json.dumps([round(x, 4) for x in r["normalization"]["means"]]),
                "norm_stds": json.dumps([round(x, 4) for x in r["normalization"]["stds"]]),
                "npz_file": r["npz_file"],
                "npz_size_bytes": r["npz_size_bytes"],
                "uncompressed_tensor_bytes": r["uncompressed_tensor_bytes"],
                "compression_ratio": r["compression_ratio"],
                "elapsed_seconds": r["elapsed_seconds"],
            }
        )
    pd.DataFrame(flat_rows).to_csv(pilot_dir / "pilot_preprocessing_metadata.csv", index=False)

    pilot_meta_json = {
        "config_version": cfg["version"],
        "seed": cfg["seed"],
        "total_elapsed_seconds": round(total_elapsed, 3),
        "overall_tracemalloc_peak_mb": round(overall_peak_mem / (1024**2), 2),
        "patients": patient_records,
    }
    with open(pilot_dir / "pilot_preprocessing_metadata.json", "w", encoding="utf-8") as f:
        json.dump(pilot_meta_json, f, indent=2)

    return pilot_meta_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2B 10-patient preprocessing pilot.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/configs/preprocessing.yaml"),
    )
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    res = run_pilot(args.config, force=args.force)
    print(
        json.dumps(
            {
                "patients_processed": len(res["patients"]),
                "total_elapsed_seconds": res["total_elapsed_seconds"],
                "overall_tracemalloc_peak_mb": res["overall_tracemalloc_peak_mb"],
                "patient_ids": [p["patient_id"] for p in res["patients"]],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
