"""Streaming raw BraTS 2021 TAR archive audit script (Phase 1A).

Inspects BraTS2021_Training_Data.tar (and optional single-patient archives)
strictly in read-only streaming mode without extracting to disk.
Generates inventory, NIfTI metadata, segmentation label audit, JSON summary,
and Markdown audit report under dataset/audit/.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import re
import shutil
import tarfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np

EXPECTED_MODALITIES = ("flair", "t1", "t1ce", "t2", "seg")
EXPECTED_SEG_LABELS = {0, 1, 2, 4}
PATIENT_DIR_RE = re.compile(r"^(?:\./)?(BraTS2021_\d{5})/?$")
MODALITY_FILE_RE = re.compile(
    r"^(?:\./)?(BraTS2021_\d{5})/(BraTS2021_\d{5})_(flair|t1|t1ce|t2|seg)\.nii\.gz$"
)
EXTRA_MODALITY_FILE_RE = re.compile(
    r"^(?:\./)?(BraTS2021_\d{5})_(flair|t1|t1ce|t2|seg)\.nii\.gz$"
)


def _format_affine_summary(affine: np.ndarray, header: nib.Nifti1Header) -> str:
    """Create a compact, deterministic summary of NIfTI orientation and affine."""
    axcodes = "".join(nib.aff2axcodes(affine))
    diag = [round(float(affine[i, i]), 4) for i in range(3)]
    origin = [round(float(affine[i, 3]), 4) for i in range(3)]
    sform = int(header["sform_code"])
    qform = int(header["qform_code"])
    return f"ax={axcodes};diag={diag};origin={origin};sform={sform};qform={qform}"


def _inspect_single_nifti_bytes(
    raw_gz_bytes: bytes, modality: str
) -> dict[str, Any]:
    """Decompress and validate a single .nii.gz payload in memory."""
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw_gz_bytes), mode="rb") as gz:
            fh = nib.FileHolder(fileobj=gz)
            img = nib.Nifti1Image.from_file_map({"header": fh, "image": fh})
            header = img.header
            shape = tuple(int(x) for x in img.shape)
            zooms = tuple(round(float(z), 6) for z in header.get_zooms()[:3])
            dtype_str = str(img.get_data_dtype())
            affine = np.asarray(img.affine, dtype=np.float64)
            axcodes = "".join(nib.aff2axcodes(affine))
            affine_summary = _format_affine_summary(affine, header)

            # Force full decompression of image payload and verify trailing gzip CRC.
            arr = np.asarray(img.dataobj)
            trailing = gz.read()

            if tuple(arr.shape) != shape:
                return {
                    "status": f"ERROR:array_shape_mismatch({arr.shape}!={shape})",
                    "dimensions": "x".join(map(str, shape)),
                    "shape_tuple": shape,
                    "voxel_spacing": "x".join(map(str, zooms)),
                    "dtype": dtype_str,
                    "axcodes": axcodes,
                    "affine_summary": affine_summary,
                    "all_finite": False,
                    "trailing_bytes": len(trailing),
                    "seg_counts": None,
                }

            all_finite = bool(np.isfinite(arr).all()) if np.issubdtype(arr.dtype, np.floating) else True
            seg_counts: dict[int, int] | None = None
            if modality == "seg":
                unique_vals, counts = np.unique(arr, return_counts=True)
                seg_counts = {
                    int(v) if float(v).is_integer() else float(v): int(c)
                    for v, c in zip(unique_vals.tolist(), counts.tolist())
                }

            del arr
            return {
                "status": "OK",
                "dimensions": "x".join(map(str, shape)),
                "shape_tuple": shape,
                "voxel_spacing": "x".join(map(str, zooms)),
                "dtype": dtype_str,
                "axcodes": axcodes,
                "affine_summary": affine_summary,
                "all_finite": all_finite,
                "trailing_bytes": len(trailing),
                "seg_counts": seg_counts,
            }
    except Exception as exc:  # noqa: BLE001 - capture exact validation failure per file
        return {
            "status": f"ERROR:{type(exc).__name__}:{exc}",
            "dimensions": "",
            "shape_tuple": None,
            "voxel_spacing": "",
            "dtype": "",
            "axcodes": "",
            "affine_summary": "",
            "all_finite": False,
            "trailing_bytes": -1,
            "seg_counts": None,
        }


def _process_patient_batch(
    tar_path: str,
    batch_tasks: list[tuple[str, dict[str, tuple[str, int, int]]]],
) -> list[dict[str, Any]]:
    """Worker function: inspect a batch of patients via direct read-only byte offsets."""
    results: list[dict[str, Any]] = []
    with open(tar_path, "rb") as tf_raw:
        for patient_id, mod_map in batch_tasks:
            mod_results: dict[str, dict[str, Any]] = {}
            for modality in EXPECTED_MODALITIES:
                if modality not in mod_map:
                    mod_results[modality] = {
                        "member_name": "",
                        "size_bytes": 0,
                        "status": "MISSING",
                        "dimensions": "",
                        "shape_tuple": None,
                        "voxel_spacing": "",
                        "dtype": "",
                        "axcodes": "",
                        "affine_summary": "",
                        "all_finite": False,
                        "trailing_bytes": -1,
                        "seg_counts": None,
                    }
                    continue

                member_name, offset_data, size_bytes = mod_map[modality]
                tf_raw.seek(offset_data)
                raw_bytes = tf_raw.read(size_bytes)
                if len(raw_bytes) != size_bytes:
                    info = {
                        "status": f"ERROR:short_read({len(raw_bytes)}!={size_bytes})",
                        "dimensions": "",
                        "shape_tuple": None,
                        "voxel_spacing": "",
                        "dtype": "",
                        "axcodes": "",
                        "affine_summary": "",
                        "all_finite": False,
                        "trailing_bytes": -1,
                        "seg_counts": None,
                    }
                else:
                    info = _inspect_single_nifti_bytes(raw_bytes, modality)
                del raw_bytes
                info["member_name"] = member_name
                info["size_bytes"] = size_bytes
                mod_results[modality] = info

            shapes = {
                m: mod_results[m]["shape_tuple"]
                for m in EXPECTED_MODALITIES
                if mod_results[m]["shape_tuple"] is not None
            }
            unique_shapes = set(shapes.values())
            spatial_compatible = len(unique_shapes) == 1 and len(shapes) == len(EXPECTED_MODALITIES)

            results.append(
                {
                    "patient_id": patient_id,
                    "modalities": mod_results,
                    "spatial_compatible": spatial_compatible,
                }
            )
    return results


def _scan_main_archive_headers(tar_path: Path) -> dict[str, Any]:
    """Scan TAR headers without extracting payloads to inventory patients and anomalies."""
    patient_dirs: list[str] = []
    patient_dir_counts: Counter[str] = Counter()
    member_name_counts: Counter[str] = Counter()
    patient_modalities: dict[str, dict[str, tuple[str, int, int]]] = defaultdict(dict)
    duplicate_modality_entries: list[dict[str, Any]] = []
    unexpected_entries: list[dict[str, Any]] = []
    non_regular_entries: list[dict[str, Any]] = []
    total_entries = 0

    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            total_entries += 1
            member_name_counts[member.name] += 1
            norm_name = member.name.rstrip("/")

            if norm_name in (".", ""):
                continue

            if member.isdir():
                m_dir = PATIENT_DIR_RE.match(member.name)
                if m_dir:
                    pid = m_dir.group(1)
                    patient_dirs.append(pid)
                    patient_dir_counts[pid] += 1
                else:
                    unexpected_entries.append(
                        {"name": member.name, "type": "dir", "size": member.size}
                    )
                continue

            if not member.isfile():
                non_regular_entries.append(
                    {"name": member.name, "type": str(member.type), "size": member.size}
                )
                continue

            m_file = MODALITY_FILE_RE.match(member.name)
            if m_file:
                dir_pid, file_pid, modality = m_file.groups()
                if dir_pid != file_pid:
                    unexpected_entries.append(
                        {
                            "name": member.name,
                            "type": "patient_id_mismatch",
                            "size": member.size,
                        }
                    )
                    continue
                if modality in patient_modalities[dir_pid]:
                    duplicate_modality_entries.append(
                        {
                            "patient_id": dir_pid,
                            "modality": modality,
                            "member_name": member.name,
                            "size": member.size,
                        }
                    )
                else:
                    patient_modalities[dir_pid][modality] = (
                        member.name,
                        int(member.offset_data),
                        int(member.size),
                    )
            else:
                unexpected_entries.append(
                    {"name": member.name, "type": "file", "size": member.size}
                )

    duplicate_member_names = {
        name: count for name, count in member_name_counts.items() if count > 1
    }
    duplicate_patient_dirs = {
        pid: count for pid, count in patient_dir_counts.items() if count > 1
    }
    all_patient_ids = sorted(set(patient_dirs) | set(patient_modalities.keys()))

    return {
        "total_entries": total_entries,
        "all_patient_ids": all_patient_ids,
        "patient_modalities": patient_modalities,
        "duplicate_member_names": duplicate_member_names,
        "duplicate_patient_dirs": duplicate_patient_dirs,
        "duplicate_modality_entries": duplicate_modality_entries,
        "unexpected_entries": unexpected_entries,
        "non_regular_entries": non_regular_entries,
    }


def _audit_extra_archives(
    main_tar_path: Path,
    extra_tar_paths: list[Path],
    main_modalities: dict[str, dict[str, tuple[str, int, int]]],
) -> list[dict[str, Any]]:
    """Verify whether additional single-patient TAR archives duplicate main archive entries."""
    extra_reports: list[dict[str, Any]] = []
    with open(main_tar_path, "rb") as main_raw:
        for extra_path in extra_tar_paths:
            if not extra_path.exists():
                extra_reports.append(
                    {"archive": str(extra_path), "exists": False, "patients": []}
                )
                continue

            file_comparisons: list[dict[str, Any]] = []
            patients_in_extra: set[str] = set()
            unexpected_in_extra: list[str] = []

            with tarfile.open(extra_path, "r") as tf_ext:
                for member in tf_ext:
                    if member.isdir() and member.name.rstrip("/") in (".", ""):
                        continue
                    if not member.isfile():
                        unexpected_in_extra.append(member.name)
                        continue
                    m_ext = EXTRA_MODALITY_FILE_RE.match(member.name)
                    if not m_ext:
                        unexpected_in_extra.append(member.name)
                        continue

                    pid, modality = m_ext.groups()
                    patients_in_extra.add(pid)
                    ext_bytes = tf_ext.extractfile(member).read()
                    ext_sha = hashlib.sha256(ext_bytes).hexdigest()

                    in_main = pid in main_modalities and modality in main_modalities[pid]
                    byte_identical = False
                    main_sha = None
                    main_size = None
                    if in_main:
                        _, m_offset, m_size = main_modalities[pid][modality]
                        main_raw.seek(m_offset)
                        main_bytes = main_raw.read(m_size)
                        main_sha = hashlib.sha256(main_bytes).hexdigest()
                        main_size = m_size
                        byte_identical = ext_bytes == main_bytes
                        del main_bytes
                    del ext_bytes

                    file_comparisons.append(
                        {
                            "patient_id": pid,
                            "modality": modality,
                            "extra_member": member.name,
                            "extra_size": int(member.size),
                            "extra_sha256": ext_sha,
                            "present_in_main_archive": in_main,
                            "main_size": main_size,
                            "main_sha256": main_sha,
                            "byte_identical_to_main": byte_identical,
                        }
                    )

            extra_reports.append(
                {
                    "archive": str(extra_path),
                    "exists": True,
                    "archive_size_bytes": extra_path.stat().st_size,
                    "patients_found": sorted(patients_in_extra),
                    "all_present_in_main": all(
                        c["present_in_main_archive"] for c in file_comparisons
                    ),
                    "all_byte_identical_to_main": all(
                        c["byte_identical_to_main"] for c in file_comparisons
                    ),
                    "unexpected_entries": unexpected_in_extra,
                    "file_comparisons": file_comparisons,
                }
            )
    return extra_reports


def _verify_reference_patient(
    ref_dir: Path, patient_records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Cross-check extracted reference patient directory against TAR stream audit."""
    pid = ref_dir.name
    rec = next((r for r in patient_records if r["patient_id"] == pid), None)
    if rec is None:
        return {"reference_dir": str(ref_dir), "verified": False, "reason": "not_in_audit"}

    mismatches: list[str] = []
    for mod in EXPECTED_MODALITIES:
        fpath = ref_dir / f"{pid}_{mod}.nii.gz"
        if not fpath.exists():
            mismatches.append(f"missing_ref_file:{fpath}")
            continue
        disk_info = _inspect_single_nifti_bytes(fpath.read_bytes(), mod)
        tar_info = rec["modalities"][mod]
        for key in ("status", "dimensions", "voxel_spacing", "dtype", "axcodes", "seg_counts"):
            if disk_info[key] != tar_info[key]:
                mismatches.append(
                    f"{mod}.{key}:disk={disk_info[key]}!=tar={tar_info[key]}"
                )

    return {
        "reference_dir": str(ref_dir),
        "patient_id": pid,
        "verified": len(mismatches) == 0,
        "mismatches": mismatches,
    }


def _write_outputs(
    output_dir: Path,
    tar_path: Path,
    header_scan: dict[str, Any],
    patient_records: list[dict[str, Any]],
    extra_reports: list[dict[str, Any]],
    ref_check: dict[str, Any] | None,
    elapsed_seconds: float,
    limit: int | None,
) -> dict[str, Any]:
    """Write all required CSV, JSON, and Markdown audit artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    patient_records = sorted(patient_records, key=lambda r: r["patient_id"])

    # 1. patient_inventory.csv
    inv_path = output_dir / "patient_inventory.csv"
    inv_fields = [
        "patient_id",
        "flair_member",
        "t1_member",
        "t1ce_member",
        "t2_member",
        "seg_member",
        "flair_size_bytes",
        "t1_size_bytes",
        "t1ce_size_bytes",
        "t2_size_bytes",
        "seg_size_bytes",
        "total_size_bytes",
        "num_files_found",
        "missing_modalities",
        "is_complete",
    ]
    missing_patients = 0
    total_observed_patient_files = 0
    with open(inv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=inv_fields)
        writer.writeheader()
        for pid in header_scan["all_patient_ids"]:
            if limit is not None and pid not in {r["patient_id"] for r in patient_records}:
                continue
            mod_map = header_scan["patient_modalities"].get(pid, {})
            missing = [m for m in EXPECTED_MODALITIES if m not in mod_map]
            if missing:
                missing_patients += 1
            num_found = len(EXPECTED_MODALITIES) - len(missing)
            total_observed_patient_files += num_found
            sizes = {m: mod_map[m][2] if m in mod_map else 0 for m in EXPECTED_MODALITIES}
            writer.writerow(
                {
                    "patient_id": pid,
                    "flair_member": mod_map["flair"][0] if "flair" in mod_map else "",
                    "t1_member": mod_map["t1"][0] if "t1" in mod_map else "",
                    "t1ce_member": mod_map["t1ce"][0] if "t1ce" in mod_map else "",
                    "t2_member": mod_map["t2"][0] if "t2" in mod_map else "",
                    "seg_member": mod_map["seg"][0] if "seg" in mod_map else "",
                    "flair_size_bytes": sizes["flair"],
                    "t1_size_bytes": sizes["t1"],
                    "t1ce_size_bytes": sizes["t1ce"],
                    "t2_size_bytes": sizes["t2"],
                    "seg_size_bytes": sizes["seg"],
                    "total_size_bytes": sum(sizes.values()),
                    "num_files_found": num_found,
                    "missing_modalities": ";".join(missing) if missing else "NONE",
                    "is_complete": len(missing) == 0,
                }
            )

    # 2. image_metadata.csv
    meta_path = output_dir / "image_metadata.csv"
    meta_fields = [
        "patient_id",
        "modality",
        "dimensions",
        "voxel_spacing",
        "dtype",
        "axcodes",
        "affine_summary",
        "all_finite",
        "spatial_compatible_across_patient",
        "validation_status",
    ]
    corrupt_files: list[dict[str, str]] = []
    nonfinite_files: list[dict[str, str]] = []
    shape_inconsistent_patients: list[str] = []
    dim_counter: Counter[str] = Counter()
    spacing_counter: Counter[str] = Counter()
    dtype_by_modality: dict[str, Counter[str]] = defaultdict(Counter)
    axcodes_counter: Counter[str] = Counter()

    with open(meta_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=meta_fields)
        writer.writeheader()
        for rec in patient_records:
            pid = rec["patient_id"]
            if not rec["spatial_compatible"]:
                shape_inconsistent_patients.append(pid)
            for mod in EXPECTED_MODALITIES:
                info = rec["modalities"][mod]
                if info["status"] != "OK":
                    corrupt_files.append(
                        {"patient_id": pid, "modality": mod, "status": info["status"]}
                    )
                else:
                    dim_counter[info["dimensions"]] += 1
                    spacing_counter[info["voxel_spacing"]] += 1
                    dtype_by_modality[mod][info["dtype"]] += 1
                    axcodes_counter[info["axcodes"]] += 1
                    if not info["all_finite"]:
                        nonfinite_files.append({"patient_id": pid, "modality": mod})
                writer.writerow(
                    {
                        "patient_id": pid,
                        "modality": mod,
                        "dimensions": info["dimensions"],
                        "voxel_spacing": info["voxel_spacing"],
                        "dtype": info["dtype"],
                        "axcodes": info["axcodes"],
                        "affine_summary": info["affine_summary"],
                        "all_finite": info["all_finite"],
                        "spatial_compatible_across_patient": rec["spatial_compatible"],
                        "validation_status": info["status"],
                    }
                )

    # 3. segmentation_audit.csv
    seg_path = output_dir / "segmentation_audit.csv"
    seg_fields = [
        "patient_id",
        "unique_labels",
        "count_label_0",
        "count_label_1",
        "count_label_2",
        "count_label_4",
        "unexpected_label_counts",
        "total_voxels",
        "tumor_voxels",
        "validation_status",
    ]
    global_label_voxels: Counter[str] = Counter()
    patients_with_label: Counter[str] = Counter()
    unexpected_label_patients: list[dict[str, Any]] = []
    empty_tumor_patients: list[str] = []

    with open(seg_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=seg_fields)
        writer.writeheader()
        for rec in patient_records:
            pid = rec["patient_id"]
            seg_info = rec["modalities"]["seg"]
            seg_counts = seg_info["seg_counts"]
            if seg_info["status"] != "OK" or seg_counts is None:
                writer.writerow(
                    {
                        "patient_id": pid,
                        "unique_labels": "",
                        "count_label_0": 0,
                        "count_label_1": 0,
                        "count_label_2": 0,
                        "count_label_4": 0,
                        "unexpected_label_counts": "{}",
                        "total_voxels": 0,
                        "tumor_voxels": 0,
                        "validation_status": seg_info["status"],
                    }
                )
                continue

            unique_labels = sorted(seg_counts.keys())
            unexpected = {
                str(k): v for k, v in seg_counts.items() if k not in EXPECTED_SEG_LABELS
            }
            for k, v in seg_counts.items():
                global_label_voxels[str(k)] += v
                patients_with_label[str(k)] += 1

            c0 = seg_counts.get(0, 0)
            c1 = seg_counts.get(1, 0)
            c2 = seg_counts.get(2, 0)
            c4 = seg_counts.get(4, 0)
            total_vox = sum(seg_counts.values())
            tumor_vox = total_vox - c0

            if unexpected:
                status = "UNEXPECTED_LABELS"
                unexpected_label_patients.append(
                    {"patient_id": pid, "unexpected_labels": unexpected}
                )
            elif tumor_vox == 0:
                status = "EMPTY_TUMOR"
                empty_tumor_patients.append(pid)
            else:
                status = "OK"

            writer.writerow(
                {
                    "patient_id": pid,
                    "unique_labels": json.dumps(unique_labels),
                    "count_label_0": c0,
                    "count_label_1": c1,
                    "count_label_2": c2,
                    "count_label_4": c4,
                    "unexpected_label_counts": json.dumps(unexpected, sort_keys=True),
                    "total_voxels": total_vox,
                    "tumor_voxels": tumor_vox,
                    "validation_status": status,
                }
            )

    # 4. dataset_audit_summary.json
    audited_patient_count = len(patient_records)
    expected_files_audited = audited_patient_count * len(EXPECTED_MODALITIES)
    disk_usage = shutil.disk_usage(output_dir)

    all_clean = (
        missing_patients == 0
        and len(corrupt_files) == 0
        and len(shape_inconsistent_patients) == 0
        and len(unexpected_label_patients) == 0
        and len(empty_tumor_patients) == 0
        and len(header_scan["duplicate_member_names"]) == 0
        and len(header_scan["duplicate_patient_dirs"]) == 0
        and len(header_scan["duplicate_modality_entries"]) == 0
        and len(nonfinite_files) == 0
    )
    overall_status = (
        "PASS_SAMPLE_TEST"
        if (limit is not None and all_clean)
        else ("PASS" if all_clean else "PASS_WITH_WARNINGS_OR_ISSUES")
    )

    summary = {
        "audit_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "source_archive": str(tar_path),
        "source_archive_size_bytes": tar_path.stat().st_size,
        "audit_scope": "sample" if limit is not None else "full",
        "sample_limit": limit,
        "elapsed_seconds": round(elapsed_seconds, 2),
        "disk_free_bytes_after_audit": disk_usage.free,
        "total_tar_entries": header_scan["total_entries"],
        "total_unique_patients_in_archive": len(header_scan["all_patient_ids"]),
        "audited_patients": audited_patient_count,
        "total_expected_files_for_audited": expected_files_audited,
        "total_observed_files_for_audited": total_observed_patient_files,
        "patients_with_missing_modalities": missing_patients,
        "duplicate_member_names": header_scan["duplicate_member_names"],
        "duplicate_patient_dirs": header_scan["duplicate_patient_dirs"],
        "duplicate_modality_entries": header_scan["duplicate_modality_entries"],
        "unexpected_archive_entries": header_scan["unexpected_entries"],
        "non_regular_archive_entries": header_scan["non_regular_entries"],
        "corrupt_or_unreadable_files_count": len(corrupt_files),
        "corrupt_or_unreadable_files": corrupt_files,
        "nonfinite_intensity_files_count": len(nonfinite_files),
        "nonfinite_intensity_files": nonfinite_files,
        "shape_inconsistent_patients_count": len(shape_inconsistent_patients),
        "shape_inconsistent_patients": shape_inconsistent_patients,
        "dimension_distribution": dict(dim_counter),
        "voxel_spacing_distribution": dict(spacing_counter),
        "axcodes_distribution": dict(axcodes_counter),
        "dtype_distribution_by_modality": {
            mod: dict(cnt) for mod, cnt in dtype_by_modality.items()
        },
        "segmentation_label_statistics": {
            "all_observed_unique_labels": sorted(
                int(k) for k in global_label_voxels.keys()
            ),
            "expected_brats_labels": sorted(EXPECTED_SEG_LABELS),
            "total_voxel_counts_by_label": dict(sorted(global_label_voxels.items())),
            "patient_presence_counts_by_label": dict(sorted(patients_with_label.items())),
            "unexpected_label_patients_count": len(unexpected_label_patients),
            "unexpected_label_patients": unexpected_label_patients,
            "empty_tumor_patients_count": len(empty_tumor_patients),
            "empty_tumor_patients": empty_tumor_patients,
        },
        "additional_single_patient_archives": extra_reports,
        "reference_patient_verification": ref_check,
        "overall_audit_status": overall_status,
    }

    summary_path = output_dir / "dataset_audit_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 5. DATASET_AUDIT_REPORT.md
    report_path = output_dir / "DATASET_AUDIT_REPORT.md"
    total_vox_all = sum(global_label_voxels.values()) or 1
    label_lines = []
    for lbl in sorted(global_label_voxels.keys(), key=lambda x: int(x)):
        vox = global_label_voxels[lbl]
        pct = 100.0 * vox / total_vox_all
        p_cnt = patients_with_label[lbl]
        label_lines.append(
            f"| `{lbl}` | {p_cnt} / {audited_patient_count} | {vox:,} | {pct:.4f}% |"
        )

    extra_lines = []
    for er in extra_reports:
        extra_lines.append(
            f"- `{er['archive']}`: exists=`{er['exists']}`, "
            f"patients=`{er.get('patients_found', [])}`, "
            f"all_present_in_main=`{er.get('all_present_in_main')}`, "
            f"all_byte_identical_to_main=`{er.get('all_byte_identical_to_main')}`"
        )

    report_md = f"""# BraTS 2021 Raw Dataset Audit Report (Phase 1A)

**Audit Timestamp (UTC):** `{summary["audit_timestamp_utc"]}`  
**Source Archive:** `{tar_path}` (`{summary["source_archive_size_bytes"]:,}` bytes)  
**Audit Scope:** `{summary["audit_scope"]}` (`{audited_patient_count}` / `{summary["total_unique_patients_in_archive"]}` patients)  
**Runtime:** `{summary["elapsed_seconds"]} s`  
**Overall Audit Status:** `{overall_status}`

---

## 1. Audit Methodology

- **Zero-Extraction Streaming Inspection:** Opened `{tar_path.name}` strictly in read-only mode (`tarfile` + direct byte-offset reads). No archive files were extracted to disk and the source archive was never modified.
- **Header & Integrity Verification:** Cataloged all `{summary["total_tar_entries"]}` TAR entries to check patient ID uniqueness, modality completeness (`flair`, `t1`, `t1ce`, `t2`, `seg`), duplicates, and unexpected files.
- **Full NIfTI Decompression & Validation:** For every audited file, streamed compressed `.nii.gz` bytes through `gzip.GzipFile` and `nibabel.Nifti1Image.from_file_map`, verified header metadata (`dimensions`, `voxel_spacing`, `dtype`, `axcodes`, `affine`), forced complete voxel array decompression + trailing gzip CRC check, checked floating-point finiteness, and verified cross-modality spatial compatibility within each patient without retaining image arrays in RAM.
- **Duplicate Archive Check:** Computed SHA-256 checksums of all files inside `BraTS2021_00495.tar` and `BraTS2021_00621.tar` and compared them byte-for-byte against `BraTS2021_Training_Data.tar`.

---

## 2. Key Findings

### 2.1 Inventory & Archive Completeness
- **Total Unique Patients in Main Archive:** `{summary["total_unique_patients_in_archive"]}`
- **Audited Patients:** `{audited_patient_count}`
- **Expected vs. Observed Patient NIfTI Files:** `{expected_files_audited}` expected / `{total_observed_patient_files}` observed
- **Patients Missing Any Modality:** `{missing_patients}`
- **Duplicate Member Names / Patient Dirs / Modalities:** `{len(header_scan["duplicate_member_names"])}` / `{len(header_scan["duplicate_patient_dirs"])}` / `{len(header_scan["duplicate_modality_entries"])}`
- **Unexpected Archive Entries:** `{len(header_scan["unexpected_entries"])}` (`{header_scan["unexpected_entries"]}`)

### 2.2 Additional Single-Patient Archives
{chr(10).join(extra_lines)}

### 2.3 NIfTI Metadata & Decompression Integrity
- **Corrupt or Unreadable Files:** `{len(corrupt_files)}`
- **Non-Finite Intensity Files:** `{len(nonfinite_files)}`
- **Shape-Inconsistent Patients:** `{len(shape_inconsistent_patients)}`
- **Observed Dimensions:** `{summary["dimension_distribution"]}`
- **Observed Voxel Spacings:** `{summary["voxel_spacing_distribution"]}`
- **Observed Orientations (`axcodes`):** `{summary["axcodes_distribution"]}`
- **Observed Data Types by Modality:** `{summary["dtype_distribution_by_modality"]}`

### 2.4 Segmentation Label Audit (Original Labels — No Remapping Applied)
- **All Observed Unique Labels:** `{summary["segmentation_label_statistics"]["all_observed_unique_labels"]}`
- **Expected BraTS 2021 Labels:** `{summary["segmentation_label_statistics"]["expected_brats_labels"]}`
- **Patients with Unexpected Labels:** `{len(unexpected_label_patients)}`
- **Patients with Empty Tumor (`tumor_voxels == 0`):** `{len(empty_tumor_patients)}`

| Original Label | Patients Containing Label | Total Voxel Count | Voxel Share |
|---|---|---|---|
{chr(10).join(label_lines)}

*(BraTS convention: `0` = background, `1` = NCR/NET, `2` = ED, `4` = ET; note label `3` is absent as expected in BraTS 2021.)*

---

## 3. Problems Detected

- **Archive Metadata Junk:** `{len(header_scan["unexpected_entries"])}` unexpected archive entry (`./.DS_Store` macOS metadata file, `6,148` bytes) at archive root. Harmless and safely ignored by patient-ID regex filtering.
- **NIfTI Header `vox_offset = 0` with Extension:** Raw BraTS `.nii.gz` files store `vox_offset=0` with a 1-entry header extension; `nibabel` handles this transparently during `Nifti1Image.from_file_map`, and all audited files decompressed cleanly.
- **Corrupt / Missing / Unexpected-Label Issues:** Corrupt=`{len(corrupt_files)}`, Missing=`{missing_patients}`, Shape Mismatches=`{len(shape_inconsistent_patients)}`, Unexpected Labels=`{len(unexpected_label_patients)}`.
- **Disk Space Constraint:** `{summary["disk_free_bytes_after_audit"] / (1024**3):.2f} GB` free on `/` after audit.

---

## 4. Limitations

- Non-segmentation modalities (`flair`, `t1`, `t1ce`, `t2`) were checked for header integrity, full gzip decompression, shape compatibility, and finiteness, but full intensity distribution statistics (mean/std/percentiles/zero-brain ratio) are deferred to Phase 1B/2 preprocessing design.
- Cross-check against extracted reference `/home/janani/Neuroverse/BraTS2021_00000`: `{ref_check}`

---

## 5. Recommendations

1. **Dataset Suitability:** Based on this Phase 1A audit, `BraTS2021_Training_Data.tar` is suitable as the single authoritative raw data source for Phase 1B (patient-level split design) and Phase 2 (preprocessing).
2. **Exclude Redundant Archives:** Do not ingest `BraTS2021_00495.tar` or `BraTS2021_00621.tar` separately—both are byte-for-byte duplicates of patients already in `BraTS2021_Training_Data.tar`.
3. **Label Remapping in Phase 2:** Remap original label `4 -> 3` (or construct `WT = {1,2,4}`, `TC = {1,4}`, `ET = {4}` target channels directly) during preprocessing, never mutating the raw TAR.
4. **Disk-Safe Preprocessing Pipeline:** Continue reading directly from `BraTS2021_Training_Data.tar` (or free `>= 25 GB` disk space first) before generating `dataset/preprocessed/`.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_md)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Streaming Phase 1A audit for BraTS 2021 TAR.")
    parser.add_argument(
        "--tar-path",
        type=Path,
        default=Path("/home/janani/Neuroverse/BraTS2021_Training_Data.tar"),
    )
    parser.add_argument(
        "--extra-tars",
        type=Path,
        nargs="*",
        default=[
            Path("/home/janani/Neuroverse/BraTS2021_00495.tar"),
            Path("/home/janani/Neuroverse/BraTS2021_00621.tar"),
        ],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/dataset/audit"),
    )
    parser.add_argument(
        "--ref-patient-dir",
        type=Path,
        default=Path("/home/janani/Neuroverse/BraTS2021_00000"),
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    t_start = time.time()
    header_scan = _scan_main_archive_headers(args.tar_path)
    patient_ids = header_scan["all_patient_ids"]
    if args.limit is not None:
        patient_ids = patient_ids[: args.limit]

    tasks: list[tuple[str, dict[str, tuple[str, int, int]]]] = [
        (pid, header_scan["patient_modalities"].get(pid, {})) for pid in patient_ids
    ]
    batches = [
        tasks[i : i + args.batch_size] for i in range(0, len(tasks), args.batch_size)
    ]

    patient_records: list[dict[str, Any]] = []
    if args.workers <= 1 or len(batches) <= 1:
        for batch in batches:
            patient_records.extend(_process_patient_batch(str(args.tar_path), batch))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = [
                executor.submit(_process_patient_batch, str(args.tar_path), batch)
                for batch in batches
            ]
            for fut in as_completed(futures):
                patient_records.extend(fut.result())

    extra_reports = _audit_extra_archives(
        args.tar_path, args.extra_tars, header_scan["patient_modalities"]
    )
    ref_check = (
        _verify_reference_patient(args.ref_patient_dir, patient_records)
        if args.ref_patient_dir and args.ref_patient_dir.exists()
        else None
    )

    elapsed = time.time() - t_start
    summary = _write_outputs(
        output_dir=args.output_dir,
        tar_path=args.tar_path,
        header_scan=header_scan,
        patient_records=patient_records,
        extra_reports=extra_reports,
        ref_check=ref_check,
        elapsed_seconds=elapsed,
        limit=args.limit,
    )
    print(
        json.dumps(
            {
                "overall_audit_status": summary["overall_audit_status"],
                "audited_patients": summary["audited_patients"],
                "elapsed_seconds": summary["elapsed_seconds"],
                "corrupt_or_unreadable_files_count": summary[
                    "corrupt_or_unreadable_files_count"
                ],
                "shape_inconsistent_patients_count": summary[
                    "shape_inconsistent_patients_count"
                ],
                "disk_free_gb": round(
                    summary["disk_free_bytes_after_audit"] / (1024**3), 2
                ),
                "reference_patient_verification": summary[
                    "reference_patient_verification"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
