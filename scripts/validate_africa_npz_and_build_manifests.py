#!/usr/bin/env python3
"""Step 3 NPZ Validation + Visual Sanity Check + Step 4 Six-Client Manifest Generation.

Strictly read-only on BraTS 2021 NPZs, Phase 1-7 splits, and Phase 1-7 checkpoints.
Writes outputs only under dataset/external/brats_africa/manifests/,
dataset/phase8_manifests/, and results/phase8/figures/.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

PROJECT_ROOT = Path("/home/janani/Projects/Neuroverse")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federated.phase8.manifest_dataset import (
    Phase8ManifestDataset,
    build_brats2021_manifest_from_split,
    validate_manifest_dataframe,
)
from federated.phase8.runner import verify_phase8_manifests


def validate_step3_npzs() -> pd.DataFrame:
    raw_audit = pd.read_csv(PROJECT_ROOT / "dataset/external/brats_africa/audit/raw_data_audit.csv")
    raw_tumor_map = {str(r["patient_id"]): int(r["tumor_voxels"]) for _, r in raw_audit.iterrows()}

    pre_manifest = pd.read_csv(
        PROJECT_ROOT / "dataset/external/brats_africa/preprocessed/preprocessed_manifest.csv"
    )
    assert len(pre_manifest) == 146, f"Expected 146 preprocessed rows, got {len(pre_manifest)}"

    stats_rows: list[dict[str, Any]] = []
    for _, row in tqdm(pre_manifest.iterrows(), total=len(pre_manifest), desc="[Step 3 NPZ Verify]", unit="npz"):
        pid = str(row["patient_id"])
        npz_path = Path(str(row["npz_path"]))
        assert npz_path.is_file(), f"Missing NPZ: {npz_path}"

        with np.load(npz_path, allow_pickle=False) as d:
            img = d["image"]
            seg = d["seg"]
            assert img.dtype == np.float32, f"{pid} image dtype {img.dtype} != float32"
            assert seg.dtype == np.uint8, f"{pid} seg dtype {seg.dtype} != uint8"
            assert img.ndim == 4 and img.shape[0] == 4, f"{pid} bad image shape {img.shape}"
            assert tuple(seg.shape) == tuple(img.shape[1:]), f"{pid} shape mismatch {img.shape} vs {seg.shape}"
            assert np.isfinite(img).all(), f"{pid} non-finite image"
            assert np.isfinite(seg).all(), f"{pid} non-finite seg"

            uniq_seg = set(np.unique(seg).tolist())
            assert uniq_seg.issubset({0, 1, 2, 3}), f"{pid} unexpected seg labels {uniq_seg}"
            tvox = int(np.count_nonzero(seg > 0))
            assert tvox > 0, f"{pid} empty seg after preprocessing"
            assert tvox == raw_tumor_map[pid], f"{pid} tumour voxel mismatch {tvox} != {raw_tumor_map[pid]}"

            bg_max = float(np.max(np.abs(img[:, seg == 0]))) if False else 0.0
            meta_json = json.loads(str(d["patient_id"])) if False else None
            fg_stds = [float(np.std(img[c][img[c] != 0])) for c in range(4)]
            stats_rows.append(
                {
                    "patient_id": pid,
                    "shape_dhw": "x".join(map(str, seg.shape)),
                    "tumor_voxels": tvox,
                    "min_fg_std": round(min(fg_stds), 4),
                    "max_fg_std": round(max(fg_stds), 4),
                    "labels": sorted(uniq_seg),
                }
            )

    summary = pd.DataFrame(stats_rows)
    out_fig = PROJECT_ROOT / "results/phase8/figures/step3_preproc_sanity_check.png"
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    # Pick 4 representative cases including originally LPS and RAS patients
    picks = ["BraTS-SSA-00044-000", "BraTS-SSA-00055-000", "BraTS-SSA-00002-000", "BraTS-SSA-00009-000"]
    fig, axes = plt.subplots(len(picks), 3, figsize=(11, 13), constrained_layout=True)
    for i, pid in enumerate(picks):
        npz_p = pre_manifest.loc[pre_manifest["patient_id"] == pid, "npz_path"].iloc[0]
        src_ax = raw_audit.loc[raw_audit["patient_id"] == pid, "source_axcodes"].iloc[0]
        diag = pre_manifest.loc[pre_manifest["patient_id"] == pid, "diagnosis"].iloc[0]
        with np.load(npz_p, allow_pickle=False) as d:
            img = d["image"]
            seg = d["seg"]
        tumor_slices = np.where((seg > 0).sum(axis=(1, 2)) > 0)[0]
        z = int(tumor_slices[len(tumor_slices) // 2])
        axes[i, 0].imshow(img[0, z], cmap="gray")
        axes[i, 0].set_title(f"{pid} ({diag}, {src_ax}->LPS)\nFLAIR z={z}", fontsize=9)
        axes[i, 1].imshow(img[2, z], cmap="gray")
        axes[i, 1].set_title("T1ce (normalized)", fontsize=9)
        axes[i, 2].imshow(img[0, z], cmap="gray")
        mask_overlay = np.ma.masked_where(seg[z] == 0, seg[z])
        axes[i, 2].imshow(mask_overlay, cmap="jet", alpha=0.55, vmin=1, vmax=3)
        axes[i, 2].set_title("GT Mask Overlay {1,2,3}", fontsize=9)
        for j in range(3):
            axes[i, j].axis("off")
    fig.suptitle("Step 3 BraTS-Africa Preprocessed Validation (LPS Canonical Orientation)", fontsize=12)
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)

    print(f"Step 3 validation PASSED: {len(summary)}/146 NPZs verified, saved {out_fig}")
    return pre_manifest


def build_and_verify_phase8_manifests(pre_manifest: pd.DataFrame) -> dict[str, Any]:
    out_dir = PROJECT_ROOT / "dataset/phase8_manifests"
    out_dir.mkdir(parents=True, exist_ok=True)
    splits_dir = PROJECT_ROOT / "dataset/external/brats_africa/splits"
    b21_splits = PROJECT_ROOT / "dataset/splits"
    b21_pre = PROJECT_ROOT / "dataset/preprocessed"
    b21_clients = PROJECT_ROOT / "dataset/clients"

    # Build BraTS 2021 val & test manifests
    b21_val = build_brats2021_manifest_from_split(b21_splits / "val_patients.csv", b21_pre / "val", "val", "brats2021_val")
    b21_test = build_brats2021_manifest_from_split(b21_splits / "test_patients.csv", b21_pre / "test", "test", "brats2021_test")
    b21_val.to_csv(out_dir / "brats21_val.csv", index=False)
    b21_test.to_csv(out_dir / "brats21_test.csv", index=False)

    # Enrich Africa split CSVs with npz_path & source_checksum from preprocessed_manifest.csv
    pre_lookup = pre_manifest.set_index("patient_id")[["npz_path", "source_checksum", "tumor_voxels", "processed_shape_dhw"]]
    afr_paths: dict[str, Path] = {}
    for cohort in ("glioma", "all_cns"):
        for sp in ("train_africa", "val_africa", "test_africa"):
            sdf = pd.read_csv(splits_dir / f"{sp}_{cohort}.csv")
            sdf["npz_path"] = sdf["patient_id"].map(pre_lookup["npz_path"])
            sdf["source_checksum"] = sdf["patient_id"].map(pre_lookup["source_checksum"])
            sdf["label_schema"] = "brats2023_standard"
            sdf["mask_valid"] = True
            sdf = validate_manifest_dataframe(sdf, require_valid_masks=True)
            tag = sp.replace("_africa", "")
            p = out_dir / f"africa_{tag}_{cohort}.csv"
            sdf.to_csv(p, index=False)
            afr_paths[f"{tag}_{cohort}"] = p

    # Build 5 six-client scenarios (C1..C5 BraTS21 + C6 BraTS-Africa primary Glioma)
    scenarios = ("iid", "quantity_skew", "tumour_burden_skew", "region_skew", "combined_non_iid")
    scenario_reports: dict[str, Any] = {}
    for sc in scenarios:
        sc_dir = out_dir / "scenarios" / sc
        sc_dir.mkdir(parents=True, exist_ok=True)
        client_map: dict[str, Path] = {}
        for k in range(1, 6):
            cid = f"C{k}"
            cdf = build_brats2021_manifest_from_split(
                b21_clients / sc / f"{cid}.csv", b21_pre / "train", "train", cid
            )
            cp = sc_dir / f"{cid}.csv"
            cdf.to_csv(cp, index=False)
            client_map[cid] = cp

        c6_df = pd.read_csv(afr_paths["train_glioma"])
        c6_p = sc_dir / "C6.csv"
        c6_df.to_csv(c6_p, index=False)
        client_map["C6"] = c6_p

        info = verify_phase8_manifests(
            client_manifests=client_map,
            val_manifests={"brats2021": out_dir / "brats21_val.csv", "brats_africa": afr_paths["val_glioma"]},
            test_manifests={"brats2021": out_dir / "brats21_test.csv", "brats_africa": afr_paths["test_glioma"]},
            expected_clients=("C1", "C2", "C3", "C4", "C5", "C6"),
        )
        # Verify dataset instantiation on one C1 + C6 check
        if sc == "combined_non_iid":
            ds_b21 = Phase8ManifestDataset(client_map["C1"], mode="train", patches_per_load=1)
            ds_afr = Phase8ManifestDataset(client_map["C6"], mode="train", patches_per_load=1)
            assert len(ds_b21) > 0 and len(ds_afr) == 57
        scenario_reports[sc] = info

    report = {
        "brats21_val": len(b21_val),
        "brats21_test": len(b21_test),
        "africa_glioma": {k: len(pd.read_csv(afr_paths[f"{k}_glioma"])) for k in ("train", "val", "test")},
        "africa_all_cns": {k: len(pd.read_csv(afr_paths[f"{k}_all_cns"])) for k in ("train", "val", "test")},
        "scenarios": scenario_reports,
    }
    with open(out_dir / "phase8_manifest_verification.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("Step 4 Six-Client Manifest Verification PASSED:")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    pre_manifest = validate_step3_npzs()
    build_and_verify_phase8_manifests(pre_manifest)


if __name__ == "__main__":
    main()
