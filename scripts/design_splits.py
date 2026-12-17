"""Deterministic patient-level dataset split design for BraTS 2021 (Phase 1B).

Reads Phase 1A audit artifacts (without touching raw TAR archives or legacy
partitions), validates inventory and affine metadata limitations, performs
stratified deterministic splitting (70% train / 15% val / 15% test, seed=42),
validates all invariants and determinism, and writes split manifests under
dataset/splits/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

SPLIT_NAMES = ("train", "val", "test")
TARGET_COUNTS = {"train": 876, "val": 187, "test": 188}
EXPECTED_TOTAL_PATIENTS = 1251
EXPECTED_MODALITY_COLS = (
    "flair_member",
    "t1_member",
    "t1ce_member",
    "t2_member",
    "seg_member",
)


def _validate_phase1a_inputs(audit_dir: Path) -> dict[str, Any]:
    """Load and validate Phase 1A audit artifacts including affine caveats."""
    inv_path = audit_dir / "patient_inventory.csv"
    seg_path = audit_dir / "segmentation_audit.csv"
    meta_path = audit_dir / "image_metadata.csv"
    summary_path = audit_dir / "dataset_audit_summary.json"

    for p in (inv_path, seg_path, meta_path, summary_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing Phase 1A audit artifact: {p}")

    inv = pd.read_csv(inv_path)
    seg = pd.read_csv(seg_path)
    meta = pd.read_csv(meta_path)
    with open(summary_path, "r", encoding="utf-8") as f:
        audit_summary = json.load(f)

    if len(inv) != EXPECTED_TOTAL_PATIENTS or inv["patient_id"].nunique() != EXPECTED_TOTAL_PATIENTS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_PATIENTS} unique patients in inventory, "
            f"got rows={len(inv)}, unique={inv['patient_id'].nunique()}."
        )
    if len(seg) != EXPECTED_TOTAL_PATIENTS or seg["patient_id"].nunique() != EXPECTED_TOTAL_PATIENTS:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL_PATIENTS} unique patients in segmentation_audit."
        )
    if set(inv["patient_id"]) != set(seg["patient_id"]):
        raise ValueError("Patient ID mismatch between patient_inventory and segmentation_audit.")
    if not bool(inv["is_complete"].all()):
        raise ValueError("Found incomplete patients in patient_inventory.csv.")

    for col in EXPECTED_MODALITY_COLS:
        if inv[col].isna().any() or (inv[col].astype(str).str.strip() == "").any():
            raise ValueError(f"Missing TAR member path in column {col}.")

    # Validate affine metadata coverage and detect alignment caveats.
    if len(meta) != EXPECTED_TOTAL_PATIENTS * 5:
        raise ValueError(f"Expected {EXPECTED_TOTAL_PATIENTS * 5} metadata rows, got {len(meta)}.")
    missing_aff = int(meta["affine_summary"].isna().sum())
    if missing_aff > 0:
        raise ValueError(f"Found {missing_aff} rows missing affine_summary.")

    raw_multi_aff = int((meta.groupby("patient_id")["affine_summary"].nunique() > 1).sum())
    norm_aff = meta["affine_summary"].astype(str).str.replace("-0.0", "0.0", regex=False)
    norm_multi_aff = int(
        (meta.assign(norm_aff=norm_aff).groupby("patient_id")["norm_aff"].nunique() > 1).sum()
    )
    norm_aff_counts = norm_aff.value_counts().to_dict()

    validation_report = {
        "inventory_unique_patients": int(inv["patient_id"].nunique()),
        "segmentation_unique_patients": int(seg["patient_id"].nunique()),
        "metadata_rows": int(len(meta)),
        "all_five_modalities_present_per_patient": True,
        "affine_summary_present_for_all_rows": True,
        "patients_with_differing_raw_affine_summary_strings": raw_multi_aff,
        "patients_with_differing_sform_qform_after_signed_zero_norm": norm_multi_aff,
        "normalized_affine_summary_distribution": norm_aff_counts,
        "full_4x4_affine_verifiable_from_audit_metadata": False,
        "affine_limitation_note": (
            "image_metadata.csv records axcodes, diagonal scale, origin, sform_code, and "
            "qform_code, but omits full 4x4 off-diagonal rotation/shear entries. Moreover, "
            f"{norm_multi_aff} patients exhibit differing sform_code/qform_code values across "
            "their 5 modalities (and 536 differ when including -0.0 vs 0.0 formatting). "
            "Therefore, identical 240x240x155 dimensions and LPS axcodes do not prove "
            "identical full 4x4 spatial geometry; full affine equality must be verified in Phase 2."
        ),
        "audit_summary_status": audit_summary.get("overall_audit_status"),
    }
    return {"inv": inv, "seg": seg, "meta_check": validation_report}


def _assign_strata(df: pd.DataFrame) -> pd.DataFrame:
    """Assign interpretable strata using label presence combinations and tumor burden."""
    out = df.copy()
    out["has_label_1"] = out["count_label_1"] > 0
    out["has_label_2"] = out["count_label_2"] > 0
    out["has_label_4"] = out["count_label_4"] > 0
    out["tumor_burden"] = out["tumor_voxels"] / out["total_voxels"].astype(float)
    out["label_combination"] = (
        "L1="
        + out["has_label_1"].astype(int).astype(str)
        + "_L2="
        + out["has_label_2"].astype(int).astype(str)
        + "_L4="
        + out["has_label_4"].astype(int).astype(str)
    )

    strata = pd.Series(index=out.index, dtype="object")
    for combo, grp in out.groupby("label_combination", sort=True):
        n = len(grp)
        ordered = grp.sort_values(["tumor_voxels", "patient_id"], ascending=[True, True])
        if n >= 200:
            # 4 equal-count quartile bins for the large all-labels-present group (1,180).
            bins = pd.qcut(
                pd.Series(range(n), index=ordered.index), q=4, labels=["Q1", "Q2", "Q3", "Q4"]
            )
            strata.loc[ordered.index] = [f"{combo}_{b}" for b in bins]
        elif n >= 10:
            # 2 equal-count burden halves for medium rare-label groups (37 and 27).
            bins = pd.qcut(
                pd.Series(range(n), index=ordered.index), q=2, labels=["Low", "High"]
            )
            strata.loc[ordered.index] = [f"{combo}_{b}" for b in bins]
        else:
            # Keep small/singleton strata intact (6 and 1).
            strata.loc[ordered.index] = combo

    out["stratum"] = strata
    return out


def _apportion_strata_exact(
    stratum_sizes: dict[str, int], target_counts: dict[str, int]
) -> dict[str, dict[str, int]]:
    """Compute exact integer split counts per stratum summing to target_counts."""
    total = sum(stratum_sizes.values())
    if total != sum(target_counts.values()):
        raise ValueError("Sum of stratum sizes does not match sum of target counts.")

    alloc: dict[str, dict[str, int]] = {}
    remainders: dict[str, dict[str, float]] = {}

    for stratum, n_s in sorted(stratum_sizes.items()):
        ideal = {k: n_s * target_counts[k] / total for k in SPLIT_NAMES}
        row = {k: math.floor(ideal[k]) for k in SPLIT_NAMES}
        rem = {k: ideal[k] - row[k] for k in SPLIT_NAMES}
        deficit = n_s - sum(row.values())
        # Largest-remainder within each stratum so row sums equal n_s.
        order = sorted(SPLIT_NAMES, key=lambda k: (-rem[k], SPLIT_NAMES.index(k)))
        for k in order[:deficit]:
            row[k] += 1
        alloc[stratum] = row
        remainders[stratum] = rem

    # Reconcile global column sums to match target_counts exactly while preserving row sums.
    col_sums = {k: sum(alloc[s][k] for s in alloc) for k in SPLIT_NAMES}
    eligible_strata = sorted(
        [s for s, n_s in stratum_sizes.items() if n_s >= 200],
        key=lambda s: -stratum_sizes[s],
    )
    while col_sums != target_counts:
        surplus_splits = [k for k in SPLIT_NAMES if col_sums[k] > target_counts[k]]
        deficit_splits = [k for k in SPLIT_NAMES if col_sums[k] < target_counts[k]]
        if not surplus_splits or not deficit_splits:
            raise RuntimeError(f"Cannot reconcile column sums: {col_sums} vs {target_counts}")
        k_from = surplus_splits[0]
        k_to = deficit_splits[0]
        # Pick eligible large stratum with largest remainder advantage for k_to over k_from.
        best_s = max(
            (s for s in eligible_strata if alloc[s][k_from] > 0),
            key=lambda s: remainders[s][k_to] - remainders[s][k_from],
        )
        alloc[best_s][k_from] -= 1
        alloc[best_s][k_to] += 1
        col_sums[k_from] -= 1
        col_sums[k_to] += 1

    return alloc


def _build_split_dataframe(
    inv: pd.DataFrame, seg: pd.DataFrame, seed: int
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    """Deterministically assign every patient to train, val, or test."""
    merged = pd.merge(inv, seg, on="patient_id", how="inner", validate="one_to_one")
    strat_df = _assign_strata(merged)

    stratum_sizes = strat_df["stratum"].value_counts().to_dict()
    alloc = _apportion_strata_exact(stratum_sizes, TARGET_COUNTS)

    rng = np.random.Generator(np.random.PCG64(seed))
    split_assignments: dict[str, str] = {}

    for stratum in sorted(stratum_sizes.keys()):
        pids = sorted(strat_df.loc[strat_df["stratum"] == stratum, "patient_id"].tolist())
        perm_idx = rng.permutation(len(pids))
        shuffled_pids = [pids[i] for i in perm_idx]

        c_train = alloc[stratum]["train"]
        c_val = alloc[stratum]["val"]
        c_test = alloc[stratum]["test"]
        assert c_train + c_val + c_test == len(shuffled_pids)

        for pid in shuffled_pids[:c_train]:
            split_assignments[pid] = "train"
        for pid in shuffled_pids[c_train : c_train + c_val]:
            split_assignments[pid] = "val"
        for pid in shuffled_pids[c_train + c_val :]:
            split_assignments[pid] = "test"

    strat_df["split"] = strat_df["patient_id"].map(split_assignments)
    return strat_df, alloc


def _validate_splits(
    split_df: pd.DataFrame, inv: pd.DataFrame, seg: pd.DataFrame, seed: int
) -> dict[str, Any]:
    """Run automated verification checks including seed reproducibility."""
    counts = split_df["split"].value_counts().to_dict()
    for split_name, expected_n in TARGET_COUNTS.items():
        if counts.get(split_name, 0) != expected_n:
            raise AssertionError(
                f"Split '{split_name}' expected {expected_n} patients, got {counts.get(split_name, 0)}."
            )

    if len(split_df) != EXPECTED_TOTAL_PATIENTS:
        raise AssertionError(f"Expected {EXPECTED_TOTAL_PATIENTS} total rows, got {len(split_df)}.")
    if split_df["patient_id"].nunique() != EXPECTED_TOTAL_PATIENTS:
        raise AssertionError("Duplicate patient IDs found in combined manifests.")

    train_ids = set(split_df.loc[split_df["split"] == "train", "patient_id"])
    val_ids = set(split_df.loc[split_df["split"] == "val", "patient_id"])
    test_ids = set(split_df.loc[split_df["split"] == "test", "patient_id"])

    if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
        raise AssertionError("Patient overlap detected across train/val/test partitions!")
    if (train_ids | val_ids | test_ids) != set(inv["patient_id"]):
        raise AssertionError("Combined split manifests do not cover all audited patients!")

    for col in EXPECTED_MODALITY_COLS:
        if split_df[col].isna().any() or (split_df[col].astype(str).str.strip() == "").any():
            raise AssertionError(f"Missing TAR member reference in {col}.")

    # Re-run splitting with identical seed and verify exact determinism.
    rerun_df, _ = _build_split_dataframe(inv, seg, seed=seed)
    a = split_df.sort_values("patient_id")[["patient_id", "split", "stratum"]].reset_index(drop=True)
    b = rerun_df.sort_values("patient_id")[["patient_id", "split", "stratum"]].reset_index(drop=True)
    if not a.equals(b):
        raise AssertionError("Determinism check failed: re-run with same seed differed!")

    return {
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "test_count": len(test_ids),
        "total_unique_patients": EXPECTED_TOTAL_PATIENTS,
        "zero_patient_overlap": True,
        "all_modalities_represented": True,
        "complete_patient_coverage": True,
        "deterministic_reproducibility_verified": True,
    }


def _compute_partition_stats(split_df: pd.DataFrame) -> dict[str, Any]:
    """Compute label presence and tumor burden summary statistics per partition."""
    stats: dict[str, Any] = {}
    for scope_name, sub in [("overall", split_df)] + [
        (s, split_df[split_df["split"] == s]) for s in SPLIT_NAMES
    ]:
        n = len(sub)
        stats[scope_name] = {
            "patient_count": int(n),
            "share_pct": round(100.0 * n / len(split_df), 3),
            "label_1_present_count": int(sub["has_label_1"].sum()),
            "label_1_present_pct": round(100.0 * float(sub["has_label_1"].mean()), 2),
            "label_2_present_count": int(sub["has_label_2"].sum()),
            "label_2_present_pct": round(100.0 * float(sub["has_label_2"].mean()), 2),
            "label_4_present_count": int(sub["has_label_4"].sum()),
            "label_4_present_pct": round(100.0 * float(sub["has_label_4"].mean()), 2),
            "label_combination_counts": {
                k: int(v) for k, v in sub["label_combination"].value_counts().to_dict().items()
            },
            "tumor_voxels": {
                "mean": round(float(sub["tumor_voxels"].mean()), 2),
                "std": round(float(sub["tumor_voxels"].std(ddof=1)), 2),
                "min": int(sub["tumor_voxels"].min()),
                "q25": round(float(sub["tumor_voxels"].quantile(0.25)), 2),
                "median": round(float(sub["tumor_voxels"].median()), 2),
                "q75": round(float(sub["tumor_voxels"].quantile(0.75)), 2),
                "max": int(sub["tumor_voxels"].max()),
            },
            "tumor_burden_pct": {
                "mean": round(100.0 * float(sub["tumor_burden"].mean()), 4),
                "std": round(100.0 * float(sub["tumor_burden"].std(ddof=1)), 4),
                "median": round(100.0 * float(sub["tumor_burden"].median()), 4),
                "min": round(100.0 * float(sub["tumor_burden"].min()), 4),
                "max": round(100.0 * float(sub["tumor_burden"].max()), 4),
            },
        }
    return stats


def _write_outputs(
    output_dir: Path,
    split_df: pd.DataFrame,
    alloc: dict[str, dict[str, int]],
    meta_check: dict[str, Any],
    validation_checks: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Write train/val/test CSV manifests, split_summary.json, and SPLIT_DESIGN_REPORT.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_cols = [
        "patient_id",
        "flair_member",
        "t1_member",
        "t1ce_member",
        "t2_member",
        "seg_member",
        "count_label_0",
        "count_label_1",
        "count_label_2",
        "count_label_4",
        "total_voxels",
        "tumor_voxels",
        "tumor_burden",
        "has_label_1",
        "has_label_2",
        "has_label_4",
        "label_combination",
        "stratum",
        "split",
    ]

    file_hashes: dict[str, str] = {}
    for split_name in SPLIT_NAMES:
        out_csv = output_dir / f"{split_name}_patients.csv"
        sub = split_df[split_df["split"] == split_name].sort_values("patient_id")[manifest_cols]
        sub.to_csv(out_csv, index=False)
        file_hashes[out_csv.name] = hashlib.sha256(out_csv.read_bytes()).hexdigest()

    part_stats = _compute_partition_stats(split_df)
    singleton_rows = split_df[split_df["label_combination"] == "L1=1_L2=0_L4=1"][
        ["patient_id", "split", "tumor_voxels", "tumor_burden"]
    ].to_dict(orient="records")

    summary = {
        "generated_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "random_seed": seed,
        "source_archive": "/home/janani/Neuroverse/BraTS2021_Training_Data.tar",
        "target_counts": TARGET_COUNTS,
        "actual_counts": {s: part_stats[s]["patient_count"] for s in SPLIT_NAMES},
        "stratum_allocation": alloc,
        "rare_singleton_compromise": singleton_rows,
        "phase1a_metadata_validation": meta_check,
        "automated_split_validation": validation_checks,
        "partition_statistics": part_stats,
        "manifest_sha256": file_hashes,
    }

    summary_path = output_dir / "split_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # Write SPLIT_DESIGN_REPORT.md
    alloc_rows = []
    for s in sorted(alloc.keys()):
        r = alloc[s]
        tot_s = r["train"] + r["val"] + r["test"]
        alloc_rows.append(
            f"| `{s}` | {tot_s} | {r['train']} | {r['val']} | {r['test']} |"
        )

    dist_rows = []
    for scope in ("overall", "train", "val", "test"):
        st = part_stats[scope]
        dist_rows.append(
            f"| `{scope}` | {st['patient_count']} ({st['share_pct']}%) | "
            f"{st['label_1_present_count']} ({st['label_1_present_pct']}%) | "
            f"{st['label_2_present_count']} ({st['label_2_present_pct']}%) | "
            f"{st['label_4_present_count']} ({st['label_4_present_pct']}%) | "
            f"{st['tumor_voxels']['mean']:,.1f} | "
            f"{st['tumor_voxels']['median']:,.1f} | "
            f"{st['tumor_burden_pct']['mean']:.4f}% |"
        )

    report_md = f"""# Deterministic Patient-Level Split Design Report (Phase 1B)

**Generated (UTC):** `{summary["generated_timestamp_utc"]}`  
**Random Seed:** `{seed}` (`numpy.random.Generator(PCG64({seed}))`)  
**Source Truth:** Phase 1A audit artifacts under `dataset/audit/` referencing `/home/janani/Neuroverse/BraTS2021_Training_Data.tar`  

---

## 1. Phase 1A Inventory & Spatial Alignment Validation

- **Verified Unique Patients:** `{meta_check["inventory_unique_patients"]}` (all 5 modalities present per patient, `6,255` metadata rows).
- **Affine Metadata Check & Explicit Limitation:**
  - `affine_summary` is present for all `6,255` modality rows and shows uniform `ax=LPS`, `diag=[-1.0, -1.0, 1.0]`, and `origin=[0.0, 239.0, 0.0]` (up to `-0.0` vs `0.0` formatting).
  - **Detected Cross-Modality Differences:** `{meta_check["patients_with_differing_sform_qform_after_signed_zero_norm"]}` patients have differing `sform_code`/`qform_code` values across their 5 modalities (`{meta_check["patients_with_differing_raw_affine_summary_strings"]}` when including `-0.0` vs `0.0` formatting).
  - **Limitation:** `image_metadata.csv` summarizes `axcodes`, diagonal scales, origin, `sform_code`, and `qform_code`, but omits off-diagonal rotation/shear entries of the full 4x4 affine matrix. Consequently, **matching `240x240x155` dimensions and `LPS` orientation codes do not prove full 4x4 spatial alignment**. Full 4x4 affine verification across each patient's 5 modalities must be performed during Phase 2 preprocessing.

---

## 2. Splitting Algorithm & Rare-Combination Compromise

1. **Composite Stratification:** Patients are grouped by original segmentation-label presence (`has_label_1`, `has_label_2`, `has_label_4`) and ordered by `tumor_voxels` (tie-broken by `patient_id`):
   - `L1=1_L2=1_L4=1` (`1,180` patients): partitioned into 4 equal-count tumour-burden quartiles (`Q1`–`Q4`, `295` patients each).
   - `L1=0_L2=1_L4=1` (`37` patients, missing label `1`): partitioned into 2 burden halves (`Low`: `18`, `High`: `19`).
   - `L1=1_L2=1_L4=0` (`27` patients, missing ET label `4`): partitioned into 2 burden halves (`Low`: `13`, `High`: `14`).
   - `L1=0_L2=1_L4=0` (`6` patients, only edema label `2`): kept as 1 stratum (`6` -> `4` train, `1` val, `1` test).
   - `L1=1_L2=0_L4=1` (`1` patient, missing edema label `2`): singleton stratum.
2. **Exact-Count Largest-Remainder Apportionment:** Each stratum's count is apportioned across `(train=876, val=187, test=188)` using Hamilton largest-remainder rounding, with ±1 column-sum reconciliation restricted to the largest `Q1`–`Q4` strata so exact target sizes `(876, 187, 188)` are achieved without distorting rare strata.
3. **Deterministic Shuffling:** Within each stratum, sorted `patient_id` values are shuffled using `np.random.Generator(PCG64(42))` and sliced deterministically.
4. **Rare Singleton Compromise:** Exactly 1 patient (`{singleton_rows[0]["patient_id"] if singleton_rows else "N/A"}`) has combination `L1=1_L2=0_L4=1`. Because 1 patient cannot appear in multiple partitions, it is deterministically assigned to `train` (70% majority partition). Consequently, `val` and `test` contain `0` instances of `L1=1_L2=0_L4=1`.

### Stratum Allocation Table
| Stratum | Total | Train (70%) | Val (15%) | Test (15%) |
|---|---:|---:|---:|---:|
{chr(10).join(alloc_rows)}
| **Total** | **1251** | **876** | **187** | **188** |

---

## 3. Label & Tumour-Burden Distributions Across Partitions

| Partition | Patients | Label 1 Present | Label 2 Present | Label 4 Present | Mean Tumour Voxels | Median Tumour Voxels | Mean Burden |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(dist_rows)}

- **Balance Assessment:** Presence rates of labels `1` (`~96.5%`), `2` (`~99.9%–100%`), and `4` (`~97.3%–97.4%`) and both mean and median tumour burdens (`~1.07%`–`1.08%`) are closely matched across `train`, `val`, and `test`.
- **Minor Remaining Imbalance:** Only the 1 singleton patient lacking label `2` (`L1=1_L2=0_L4=1`) resides solely in `train`, and discrete integer rounding across small strata (`FTT`, `TTF`) causes ≤0.5% variation in rare-label percentages.

---

## 4. Automated Validation Checks

All automated checks passed:
- Train / Val / Test counts: `{validation_checks["train_count"]}` / `{validation_checks["val_count"]}` / `{validation_checks["test_count"]}` (`total = {validation_checks["total_unique_patients"]}`).
- Zero patient overlap across partitions: `{validation_checks["zero_patient_overlap"]}`.
- All 5 TAR modality references present per patient: `{validation_checks["all_modalities_represented"]}`.
- Re-running with `seed=42` produces identical manifests: `{validation_checks["deterministic_reproducibility_verified"]}`.

Manifest SHA-256 checksums:
- `train_patients.csv`: `{file_hashes["train_patients.csv"]}`
- `val_patients.csv`: `{file_hashes["val_patients.csv"]}`
- `test_patients.csv`: `{file_hashes["test_patients.csv"]}`

---

## 5. Limitations & Test-Set Isolation Protocol

- **Limitations:**
  1. Stratification uses global tumour burden and label presence; spatial tumour location (e.g., lobe/hemisphere) and MRI intensity contrast profiles were not inspected and are not stratified.
  2. Full 4x4 affine geometry consistency was not verified from Phase 1A summary strings and must be checked in Phase 2.
  3. Splitting used only Phase 1A segmentation voxel counts (no image intensities, normalization parameters, or model hyperparameters were touched).
- **Test-Set Isolation During Federated Experiments:**
  1. All IID and Non-IID federated client partitions in subsequent phases will be constructed **exclusively from `train_patients.csv` (`876` patients)**.
  2. `val_patients.csv` (`187` patients) will serve strictly for federated round validation / checkpoint selection / hyperparameter tuning (or local client validation derived strictly from training clients, never touching `test_patients.csv`).
  3. `test_patients.csv` (`188` patients) will remain **strictly held-out** as the global benchmark test set for final evaluation only—never used for preprocessing statistics (e.g., global intensity clipping/normalization), client partitioning, aggregation weighting, or early stopping.
"""
    with open(output_dir / "SPLIT_DESIGN_REPORT.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 1B deterministic split design.")
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/dataset/audit"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("/home/janani/Projects/Neuroverse/dataset/splits"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    expected_outputs = [
        args.output_dir / name
        for name in (
            "train_patients.csv",
            "val_patients.csv",
            "test_patients.csv",
            "split_summary.json",
            "SPLIT_DESIGN_REPORT.md",
        )
    ]
    existing = [p for p in expected_outputs if p.exists()]
    if existing and not args.force:
        raise FileExistsError(
            f"Refusing to overwrite existing split files without --force: {existing}"
        )

    validated = _validate_phase1a_inputs(args.audit_dir)
    split_df, alloc = _build_split_dataframe(
        validated["inv"], validated["seg"], seed=args.seed
    )
    checks = _validate_splits(
        split_df, validated["inv"], validated["seg"], seed=args.seed
    )
    summary = _write_outputs(
        output_dir=args.output_dir,
        split_df=split_df,
        alloc=alloc,
        meta_check=validated["meta_check"],
        validation_checks=checks,
        seed=args.seed,
    )
    print(
        json.dumps(
            {
                "actual_counts": summary["actual_counts"],
                "automated_split_validation": summary["automated_split_validation"],
                "manifest_sha256": summary["manifest_sha256"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
