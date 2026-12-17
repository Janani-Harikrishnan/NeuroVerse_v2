"""Isolated Phase 8 external NIfTI preprocessing pipeline (BraTS 2021 / 2023 / BraTS-Africa).

Does NOT modify Phase 1-7 preprocessing scripts or outputs.
Supports:
  - Extracted directory-based NIfTI (.nii / .nii.gz) loading
  - BraTS 2023/Africa modality naming (t1n->t1, t1c->t1ce, t2w->t2, t2f->flair, seg->seg)
    and BraTS 2021 legacy naming (t1, t1ce, t2, flair, seg)
  - Missing-modality, missing-mask, empty-mask, and geometry-mismatch quarantine
  - Explicit (non-guessed) label-schema verification:
      * brats2021_legacy:   {0: 0, 1: 1, 2: 2, 4: 3}
      * brats2023_standard: {0: 0, 1: 1, 2: 2, 3: 3}
  - Nonzero z-score normalization, union-foreground cropping, atomic NPZ writes,
    and SHA-256 manifest generation for Phase8ManifestDataset.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from preprocess_brats import (  # noqa: E402
    apply_common_crop,
    compute_foreground_bbox,
    normalize_nonzero_zscore,
    remap_segmentation,
    save_patient_npz,
)

LABEL_SCHEMAS: dict[str, dict[int, int]] = {
    "brats2021_legacy": {0: 0, 1: 1, 2: 2, 4: 3},
    "brats2023_standard": {0: 0, 1: 1, 2: 2, 3: 3},
}

# Maps raw filename tokens to canonical Neuroverse modality keys
MODALITY_TOKEN_MAP: dict[str, str] = {
    "t1n": "t1",
    "t1": "t1",
    "t1c": "t1ce",
    "t1ce": "t1ce",
    "t2w": "t2",
    "t2": "t2",
    "t2f": "flair",
    "flair": "flair",
    "seg": "seg",
}

CANONICAL_MODALITY_ORDER: tuple[str, ...] = ("flair", "t1", "t1ce", "t2")
ALL_EXPECTED_MODALITIES: tuple[str, ...] = ("flair", "t1", "t1ce", "t2", "seg")


def _extract_modality_from_filename(filename: str) -> str | None:
    """Identify canonical Neuroverse modality from BraTS 2021/2023/Africa NIfTI filename."""
    lower = filename.lower()
    if lower.endswith(".nii.gz"):
        stem = lower[:-7]
    elif lower.endswith(".nii"):
        stem = lower[:-4]
    else:
        return None
    parts = [p for p in re.split(r"[-_.]", stem) if p]
    if not parts:
        return None
    last_tok = parts[-1]
    return MODALITY_TOKEN_MAP.get(last_tok)


def compute_files_sha256(paths: list[Path]) -> str:
    """Compute reproducible composite SHA-256 across sorted source NIfTI files."""
    h = hashlib.sha256()
    for p in sorted(paths, key=lambda x: str(x)):
        h.update(p.name.encode("utf-8"))
        with open(p, "rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
    return h.hexdigest()


def scan_external_nifti_directory(
    root_dir: Path,
    metadata_df: pd.DataFrame | None = None,
    dataset_name: str = "brats_africa",
    domain_name: str = "africa_1.5t",
    default_split: str = "unassigned",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Discover patient subdirectories and isolate missing-modality / missing-mask cases."""
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"External dataset directory does not exist: {root}")

    meta_lookup: dict[str, dict[str, Any]] = {}
    if metadata_df is not None and "patient_id" in metadata_df.columns:
        for _, row in metadata_df.iterrows():
            meta_lookup[str(row["patient_id"])] = row.to_dict()

    patient_dirs: list[Path] = []
    for child in sorted([p for p in root.iterdir() if p.is_dir()], key=lambda p: p.name):
        has_nifti = any(
            f.is_file() and (f.name.lower().endswith(".nii.gz") or f.name.lower().endswith(".nii"))
            for f in child.iterdir()
        )
        if has_nifti:
            patient_dirs.append(child)
        else:
            grand_dirs = sorted([g for g in child.iterdir() if g.is_dir()], key=lambda p: p.name)
            patient_dirs.extend(grand_dirs if grand_dirs else [child])
    patient_dirs.sort(key=lambda p: p.name)
    valid_candidates: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []

    for pdir in patient_dirs:
        pid = pdir.name
        nifti_files = sorted(
            [f for f in pdir.iterdir() if f.is_file() and (f.name.lower().endswith(".nii.gz") or f.name.lower().endswith(".nii"))],
            key=lambda p: p.name,
        )
        matched: dict[str, Path] = {}
        duplicates: list[str] = []
        for f in nifti_files:
            canon = _extract_modality_from_filename(f.name)
            if canon is None:
                continue
            if canon in matched:
                duplicates.append(f"{canon}:{f.name}")
            else:
                matched[canon] = f

        missing_imgs = [m for m in CANONICAL_MODALITY_ORDER if m not in matched]
        missing_seg = "seg" not in matched
        meta_row = meta_lookup.get(pid, {})
        centre = str(meta_row.get("centre", "unknown"))
        diagnosis = str(meta_row.get("diagnosis", "unknown"))
        split = str(meta_row.get("split", default_split))

        reasons: list[str] = []
        if duplicates:
            reasons.append(f"duplicate_modalities:{','.join(duplicates)}")
        if missing_imgs:
            reasons.append(f"missing_modalities:{','.join(missing_imgs)}")
        if missing_seg:
            reasons.append("missing_segmentation_mask")

        if reasons:
            quarantined.append(
                {
                    "patient_id": pid,
                    "dataset": dataset_name,
                    "domain": domain_name,
                    "centre": centre,
                    "diagnosis": diagnosis,
                    "split": split,
                    "mask_valid": False,
                    "quarantine_reason": ";".join(reasons),
                }
            )
            continue

        valid_candidates.append(
            {
                "patient_id": pid,
                "dataset": dataset_name,
                "domain": domain_name,
                "centre": centre,
                "diagnosis": diagnosis,
                "split": split,
                "paths": matched,
            }
        )

    return valid_candidates, quarantined


def inspect_observed_labels(candidates: list[dict[str, Any]]) -> dict[str, Any]:
    """Inspect unique raw segmentation values across all staged masks without guessing schema."""
    observed_all: set[int] = set()
    per_patient: dict[str, list[int]] = {}
    ambiguous_cases: list[str] = []
    empty_masks: list[str] = []

    for rec in candidates:
        pid = str(rec["patient_id"])
        seg_path = rec["paths"]["seg"]
        img = nib.load(str(seg_path))
        arr = np.asarray(img.dataobj)
        if not np.isfinite(arr).all():
            ambiguous_cases.append(f"{pid}:non_finite_seg")
            continue
        uniq_f = np.unique(arr)
        uniq_i: list[int] = []
        non_int = False
        for v in uniq_f.tolist():
            r = int(round(float(v)))
            if abs(float(v) - float(r)) > 1e-5:
                non_int = True
                break
            uniq_i.append(r)
        if non_int:
            ambiguous_cases.append(f"{pid}:non_integer_labels")
            continue
        uniq_sorted = sorted(set(uniq_i))
        per_patient[pid] = uniq_sorted
        observed_all.update(uniq_sorted)
        if not any(v != 0 for v in uniq_sorted):
            empty_masks.append(pid)

    matches_legacy = observed_all.issubset({0, 1, 2, 4})
    matches_standard = observed_all.issubset({0, 1, 2, 3})
    if 3 in observed_all and 4 in observed_all:
        ambiguous_cases.append("both_label_3_and_label_4_present_across_dataset")

    return {
        "observed_labels": sorted(observed_all),
        "matches_brats2021_legacy": matches_legacy,
        "matches_brats2023_standard": matches_standard,
        "empty_masks": empty_masks,
        "ambiguous_cases": ambiguous_cases,
        "per_patient_labels": per_patient,
    }


def validate_explicit_label_schema(
    observed_labels: set[int] | list[int],
    label_schema: str,
) -> dict[int, int]:
    """Enforce explicit user-selected label schema; never auto-guess ambiguous masks."""
    if label_schema not in LABEL_SCHEMAS:
        raise ValueError(
            f"Unsupported label_schema '{label_schema}'. Expected one of {sorted(LABEL_SCHEMAS.keys())}."
        )
    obs = {int(x) for x in observed_labels}
    if 3 in obs and 4 in obs:
        raise ValueError(
            f"Ambiguous label set {sorted(obs)}: both 3 and 4 present. Cannot safely remap without inspection."
        )
    mapping = LABEL_SCHEMAS[label_schema]
    unexpected = obs - set(mapping.keys())
    if unexpected:
        raise ValueError(
            f"Observed labels {sorted(obs)} conflict with explicit schema '{label_schema}' "
            f"(unexpected={sorted(unexpected)})."
        )
    return mapping


def load_external_patient_from_dir(
    paths_map: dict[str, Path],
    patient_id: str,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load 4 modalities + seg from extracted directory, verify geometry/spacing/axcodes, transpose to [D,H,W]."""
    inp_cfg = cfg["input"]
    mod_order: list[str] = list(inp_cfg.get("modality_order", CANONICAL_MODALITY_ORDER))
    seg_mod: str = str(inp_cfg.get("segmentation_modality", "seg"))
    ref_mod: str = str(inp_cfg.get("reference_modality", "flair"))
    expected_xyz = tuple(int(x) for x in inp_cfg.get("expected_raw_shape_xyz", (240, 240, 155)))
    expected_spacing = tuple(float(x) for x in inp_cfg.get("expected_voxel_spacing_mm", (1.0, 1.0, 1.0)))
    expected_axcodes = str(inp_cfg.get("expected_axcodes", "LPS"))
    spacing_atol = float(inp_cfg.get("spacing_atol", 1e-3))
    affine_atol = float(inp_cfg.get("affine_atol", 1e-5))
    transpose_axes = tuple(int(x) for x in inp_cfg.get("transpose_axes_to_dhw", (2, 1, 0)))

    loaded: dict[str, np.ndarray] = {}
    affines: dict[str, np.ndarray] = {}
    zooms_map: dict[str, tuple[float, ...]] = {}
    axcodes_map: dict[str, str] = {}

    for mod in mod_order + [seg_mod]:
        p = paths_map[mod]
        img = nib.load(str(p))
        shape = tuple(int(x) for x in img.shape)
        if shape != expected_xyz:
            raise ValueError(f"{patient_id} {mod}: shape mismatch {shape} != expected {expected_xyz}")
        aff = np.asarray(img.affine, dtype=np.float64)
        if aff.shape != (4, 4) or not np.isfinite(aff).all():
            raise ValueError(f"{patient_id} {mod}: invalid non-finite affine")
        zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
        if not np.allclose(zooms, expected_spacing, atol=spacing_atol, rtol=0.0):
            raise ValueError(f"{patient_id} {mod}: voxel spacing mismatch {zooms} != {expected_spacing}")
        ax = "".join(nib.aff2axcodes(aff))
        if len(ax) != 3 or "?" in ax:
            raise ValueError(f"{patient_id} {mod}: invalid oblique/unknown orientation '{ax}'")

        arr = np.asarray(img.dataobj)
        if not np.isfinite(arr).all():
            raise ValueError(f"{patient_id} {mod}: non-finite voxels detected")
        if expected_axcodes and ax != expected_axcodes:
            target_ornt = nib.orientations.axcodes2ornt(tuple(expected_axcodes))
            src_ornt = nib.io_orientation(aff)
            xform = nib.orientations.ornt_transform(src_ornt, target_ornt)
            arr = nib.orientations.apply_orientation(arr, xform)
            if tuple(arr.shape) != expected_xyz:
                raise ValueError(
                    f"{patient_id} {mod}: reoriented shape {tuple(arr.shape)} != expected {expected_xyz}"
                )

        if mod != seg_mod:
            loaded[mod] = np.transpose(arr.astype(np.float32, copy=False), transpose_axes).copy()
        else:
            loaded[mod] = np.transpose(arr, transpose_axes).copy()
        affines[mod] = aff
        zooms_map[mod] = zooms
        axcodes_map[mod] = ax

    ref_aff = affines[ref_mod]
    max_aff_diff = 0.0
    for mod, aff in affines.items():
        diff = float(np.max(np.abs(aff - ref_aff)))
        max_aff_diff = max(max_aff_diff, diff)
        if not np.allclose(aff, ref_aff, atol=affine_atol, rtol=0.0):
            raise ValueError(f"{patient_id} {mod}: affine mismatch vs {ref_mod} (max_diff={diff})")
        if axcodes_map[mod] != axcodes_map[ref_mod]:
            raise ValueError(f"{patient_id} {mod}: orientation {axcodes_map[mod]} != {ref_mod} {axcodes_map[ref_mod]}")

    raw_images = np.stack([loaded[m] for m in mod_order], axis=0).astype(np.float32, copy=False)
    raw_seg = loaded[seg_mod]
    meta = {
        "raw_shape_xyz": list(expected_xyz),
        "raw_shape_dhw": list(raw_seg.shape),
        "reference_modality": ref_mod,
        "source_axcodes": axcodes_map[ref_mod],
        "axcodes": expected_axcodes or axcodes_map[ref_mod],
        "reoriented_to_lps": bool(expected_axcodes and axcodes_map[ref_mod] != expected_axcodes),
        "voxel_spacing_mm": list(zooms_map[ref_mod]),
        "max_affine_diff_vs_ref": max_aff_diff,
    }
    return raw_images, raw_seg, meta


def validate_mask_has_foreground(seg_arr: np.ndarray, allow_empty: bool = False) -> bool:
    """Validate integer finiteness and non-empty tumour mask presence unless explicitly allowed."""
    if not np.isfinite(seg_arr).all():
        return False
    if not allow_empty and int(np.count_nonzero(seg_arr > 0)) == 0:
        return False
    return True


def run_external_preprocessing(
    input_dir: Path,
    output_dir: Path,
    cfg: dict[str, Any],
    label_schema: str,
    dataset_name: str = "brats_africa",
    domain_name: str = "africa_1.5t",
    metadata_csv: Path | None = None,
    allow_empty_masks: bool = False,
    min_free_gb: float = 5.0,
    dry_run_audit_only: bool = False,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Validate, preprocess, and emit reproducible manifests for an external NIfTI dataset."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    disk = shutil.disk_usage(out_root)
    free_gb = disk.free / (1024**3)
    if free_gb < min_free_gb:
        raise RuntimeError(f"Insufficient disk space at {out_root}: {free_gb:.2f} GB < {min_free_gb:.2f} GB")

    meta_df = pd.read_csv(metadata_csv) if metadata_csv is not None and Path(metadata_csv).exists() else None
    candidates, quarantined = scan_external_nifti_directory(
        root_dir=Path(input_dir),
        metadata_df=meta_df,
        dataset_name=dataset_name,
        domain_name=domain_name,
    )

    label_audit = inspect_observed_labels(candidates)
    if label_audit["ambiguous_cases"]:
        raise ValueError(f"Ambiguous external labels found: {label_audit['ambiguous_cases']}")
    label_map = validate_explicit_label_schema(label_audit["observed_labels"], label_schema=label_schema)

    if dry_run_audit_only:
        audit_summary = {
            "dry_run_audit_only": True,
            "candidates_found": len(candidates),
            "quarantined_scan_count": len(quarantined),
            "label_schema": label_schema,
            "label_audit": label_audit,
            "disk_free_gb": round(free_gb, 2),
        }
        with open(out_root / "external_audit_only.json", "w", encoding="utf-8") as f:
            json.dump(audit_summary, f, indent=2)
        return audit_summary

    npz_dir = out_root / "npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    norm_cfg = cfg["normalization"]
    crop_cfg = cfg["cropping"]

    manifest_rows: list[dict[str, Any]] = []
    t0 = time.time()
    pbar = tqdm(candidates, desc=f"[External Preproc | {dataset_name}]", unit="patient", disable=not show_progress)
    for rec in pbar:
        pid = str(rec["patient_id"])
        paths_map: dict[str, Path] = rec["paths"]
        try:
            raw_images, raw_seg, load_meta = load_external_patient_from_dir(paths_map, pid, cfg)
            if not validate_mask_has_foreground(raw_seg, allow_empty=allow_empty_masks):
                raise ValueError("empty_segmentation_mask")

            norm_images, norm_meta = normalize_nonzero_zscore(
                raw_images, eps_std=float(norm_cfg.get("eps_std", 1e-8))
            )
            proc_seg, seg_meta = remap_segmentation(raw_seg, label_map)

            orig_shape_dhw = list(proc_seg.shape)
            if bool(crop_cfg.get("enabled", True)):
                bbox_dhw = compute_foreground_bbox(
                    raw_images, margin_dhw=tuple(int(x) for x in crop_cfg.get("margin_dhw", (4, 4, 4)))
                )
                final_images, final_seg = apply_common_crop(
                    norm_images,
                    proc_seg,
                    bbox_dhw,
                    verify_tumor_preservation=bool(crop_cfg.get("verify_all_tumor_voxels_preserved", True)),
                )
            else:
                d, h, w = proc_seg.shape
                bbox_dhw = ((0, d), (0, h), (0, w))
                final_images, final_seg = norm_images, proc_seg

            src_checksum = compute_files_sha256(list(paths_map.values()))
            npz_path = (npz_dir / f"{pid}.npz").resolve()
            tmp_path = npz_dir / f".{pid}.tmp.npz"

            cfg_for_save = dict(cfg)
            cfg_for_save["segmentation"] = {
                "raw_labels": sorted(label_map.keys()),
                "label_mapping": label_map,
                "output_dtype": "uint8",
                "schema_name": label_schema,
            }
            patient_meta = {
                "patient_id": pid,
                "modality_order": list(cfg["input"]["modality_order"]),
                "original_shape_dhw": orig_shape_dhw,
                "processed_shape_dhw": list(final_seg.shape),
                "crop_bbox_dhw": [list(pair) for pair in bbox_dhw],
                "crop_volume_fraction": round(float(np.prod(final_seg.shape)) / float(np.prod(orig_shape_dhw)), 6),
                "normalization": norm_meta,
                "segmentation": seg_meta,
                "loading_geometry": load_meta,
                "config_version": str(cfg.get("version", "phase8-1.0.0")),
            }
            save_patient_npz(tmp_path, final_images, final_seg, patient_meta, cfg_for_save)
            os.replace(tmp_path, npz_path)

            manifest_rows.append(
                {
                    "patient_id": pid,
                    "npz_path": str(npz_path),
                    "dataset": rec["dataset"],
                    "domain": rec["domain"],
                    "centre": rec["centre"],
                    "diagnosis": rec["diagnosis"],
                    "split": rec["split"],
                    "label_schema": label_schema,
                    "mask_valid": True,
                    "source_checksum": src_checksum,
                    "tumor_voxels": int(seg_meta["processed_tumor_voxels"]),
                    "processed_shape_dhw": "x".join(map(str, final_seg.shape)),
                    "npz_size_bytes": int(npz_path.stat().st_size),
                }
            )
            del raw_images, raw_seg, norm_images, proc_seg, final_images, final_seg
            gc.collect()
        except Exception as exc:
            tmp_path = npz_dir / f".{pid}.tmp.npz"
            if tmp_path.exists():
                tmp_path.unlink()
            quarantined.append(
                {
                    "patient_id": pid,
                    "dataset": rec["dataset"],
                    "domain": rec["domain"],
                    "centre": rec["centre"],
                    "diagnosis": rec["diagnosis"],
                    "split": rec["split"],
                    "mask_valid": False,
                    "quarantine_reason": str(exc),
                }
            )
        pbar.set_postfix(ok=len(manifest_rows), quarantined=len(quarantined), refresh=False)

    manifest_df = pd.DataFrame(manifest_rows)
    quarantine_df = pd.DataFrame(quarantined)
    manifest_path = out_root / "preprocessed_manifest.csv"
    quarantine_path = out_root / "quarantine_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)
    quarantine_df.to_csv(quarantine_path, index=False)

    summary = {
        "dataset": dataset_name,
        "domain": domain_name,
        "label_schema": label_schema,
        "candidates_total": len(candidates) + len([q for q in quarantined if "missing_" in q["quarantine_reason"] or "duplicate_" in q["quarantine_reason"]]),
        "preprocessed_valid_count": len(manifest_df),
        "quarantined_total": len(quarantine_df),
        "elapsed_seconds": round(time.time() - t0, 2),
        "manifest_path": str(manifest_path),
        "quarantine_path": str(quarantine_path),
    }
    with open(out_root / "external_preprocessing_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess external BraTS-style NIfTI directory (Phase 8).")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("/home/janani/Projects/Neuroverse/configs/preprocessing.yaml"))
    parser.add_argument("--label-schema", type=str, required=True, choices=sorted(LABEL_SCHEMAS.keys()))
    parser.add_argument("--dataset-name", type=str, default="brats_africa")
    parser.add_argument("--domain-name", type=str, default="africa_1.5t")
    parser.add_argument("--metadata-csv", type=Path, default=None)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--allow-empty-masks", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    res = run_external_preprocessing(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        cfg=cfg,
        label_schema=args.label_schema,
        dataset_name=args.dataset_name,
        domain_name=args.domain_name,
        metadata_csv=args.metadata_csv,
        allow_empty_masks=args.allow_empty_masks,
        dry_run_audit_only=args.audit_only,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
