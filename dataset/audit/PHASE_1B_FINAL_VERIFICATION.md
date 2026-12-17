# Phase 1B Final Read-Only Verification Report

**Verification Timestamp (UTC):** `2026-12-08T12:41:53Z`  
**Project Root:** `/home/janani/Projects/Neuroverse`  
**Mode:** Strictly Read-Only (no existing files were modified, regenerated, overwritten, or deleted; `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` was not extracted).

---

## 1. Inspected File Locations & Path Note

The prompt requested inspection of `train_patients.csv`, `val_patients.csv`, `test_patients.csv`, `split_summary.json`, and the split-generation Python script, noting `dataset/audit/`. Actual filesystem inspection found:

- **Under `/home/janani/Projects/Neuroverse/dataset/audit/` (Phase 1A artifacts):**
  - `DATASET_AUDIT_REPORT.md`
  - `dataset_audit_summary.json`
  - `image_metadata.csv`
  - `patient_inventory.csv`
  - `segmentation_audit.csv`
  *(Note: `train_patients.csv`, `val_patients.csv`, `test_patients.csv`, and `split_summary.json` are **not** inside `dataset/audit/`; they reside inside `dataset/splits/` per the Phase 1B output specification.)*
- **Under `/home/janani/Projects/Neuroverse/dataset/splits/` (Phase 1B artifacts):**
  - `train_patients.csv` (`312,341` bytes)
  - `val_patients.csv` (`66,452` bytes)
  - `test_patients.csv` (`67,009` bytes)
  - `split_summary.json` (`6,624` bytes)
  - `SPLIT_DESIGN_REPORT.md` (`6,610` bytes)
- **Under `/home/janani/Projects/Neuroverse/scripts/`:**
  - `design_splits.py` (`25,721` bytes)

---

## 2. Verification Summary Table

| # | Verification Requirement | Status | Observed Evidence |
|---|---|---|---|
| 1 | Manifest row counts (`train=876`, `val=187`, `test=188`) | **PASS** | `train_patients.csv`: `876` rows; `val_patients.csv`: `187` rows; `test_patients.csv`: `188` rows (`sum = 1,251`). |
| 2 | Patient ID uniqueness, zero overlap, `1,251` total unique | **PASS** | Unique IDs per split: `876`, `187`, `188`; pairwise intersections `(train∩val, train∩test, val∩test)` = `(0, 0, 0)`; union = `1,251` unique patients. |
| 3 | All 5 modality TAR references per patient (`flair`, `t1`, `t1ce`, `t2`, `seg`) | **PASS** | `0` NaN/empty values across `flair_member`, `t1_member`, `t1ce_member`, `t2_member`, `seg_member` in all `1,251` rows (`6,255` non-empty references). |
| 4 | SHA-256 checksums match Phase 1B report | **PASS** | Exact match for all three CSV files (see Section 3). |
| 5 | Script inspection (`seed=42`, `PCG64`, determinism, rare strata, no MRI intensity / test leakage) | **PASS** | Verified directly in `scripts/design_splits.py` (see Section 4). |
| 6 | `BraTS2021_01531` assigned to `train` & rare label-combination counts match report | **PASS** | `BraTS2021_01531` (`L1=1_L2=0_L4=1`) appears only in `train`; all split `label_combination` counts match `split_summary.json` identically (see Section 5). |
| 7 | All manifest member paths exist in original BraTS TAR archive | **PASS** | All `6,255` member paths match regular file entries in `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (`0` missing, `0` patient-to-path mismatches). |
| 8 | Full 4×4 affine alignment across 5 modalities per patient | **NOT VERIFIED** | Explicitly unverified in Phase 1A/1B: `image_metadata.csv` omits off-diagonal 4×4 rotation/shear entries and shows `301` patients with differing `sform_code`/`qform_code` across modalities. Deferred to Phase 2. |

---

## 3. SHA-256 Checksum Verification (Requirement 4)

| File (`dataset/splits/`) | Expected SHA-256 | Recalculated SHA-256 | Status |
|---|---|---|---|
| `train_patients.csv` | `b001c88d769e71f05ae9c9bbdc5190a4d38e4385f88c812934cbf3774b99c1b8` | `b001c88d769e71f05ae9c9bbdc5190a4d38e4385f88c812934cbf3774b99c1b8` | **PASS** |
| `val_patients.csv` | `46db72c9c2689612f56f8da51eb24334212a3bd34368a106d5c4dcf2718c0e40` | `46db72c9c2689612f56f8da51eb24334212a3bd34368a106d5c4dcf2718c0e40` | **PASS** |
| `test_patients.csv` | `e6fafe49979051b6d11e86403b5c5230ae3fe7b0fe1e5e9df3ce4e102e2470ff` | `e6fafe49979051b6d11e86403b5c5230ae3fe7b0fe1e5e9df3ce4e102e2470ff` | **PASS** |

---

## 4. Script Inspection Findings (`scripts/design_splits.py`, Requirement 5)

- **Seed 42 and `PCG64`:** Line `494` sets `--seed` default to `42`; line `206` initializes `rng = np.random.Generator(np.random.PCG64(seed))`. (**PASS**)
- **Deterministic Patient-Level Splitting:** `_assign_strata` (lines `124–143`) sorts each `label_combination` group deterministically by `["tumor_voxels", "patient_id"]`; `_build_split_dataframe` (lines `209–226`) iterates `sorted(stratum_sizes.keys())`, sorts `patient_id` lists, shuffles via `rng.permutation(len(pids))`, and slices exact quotas; `_validate_splits` (lines `260–264`) re-runs `_build_split_dataframe(..., seed=seed)` and asserts identical `(patient_id, split, stratum)` output. (**PASS**)
- **Rare-Stratum Handling:** `_assign_strata` separates `L1=1_L2=1_L4=1` (`1,180`) into 4 quartiles (`Q1`–`Q4`), medium rare groups (`37`, `27`) into `Low`/`High` halves, and small/singleton groups (`6`, `1`) intact; `_apportion_strata_exact` (lines `147–193`) uses Hamilton largest-remainder apportionment per stratum and restricts ±1 global column-sum reconciliation exclusively to `n_s >= 200` strata (`Q1`–`Q4`). (**PASS**)
- **No MRI Intensity or Test-Data Leakage:** `_validate_phase1a_inputs` (lines `35–104`) reads only the four Phase 1A audit metadata/inventory CSV/JSON files (`patient_inventory.csv`, `segmentation_audit.csv`, `image_metadata.csv`, `dataset_audit_summary.json`). It never opens `BraTS2021_Training_Data.tar` or any `.nii.gz`/`.npz` image intensities, and no model parameters, normalization statistics, or hyperparameters are computed from `val` or `test`. (**PASS**)

---

## 5. Rare Combinations, `BraTS2021_01531`, and TAR Path Checks (Requirements 6 & 7)

- **`BraTS2021_01531` Check:** Found once in `train_patients.csv` (`split=train`, `label_combination=L1=1_L2=0_L4=1`, `stratum=L1=1_L2=0_L4=1`, `count_label_1=124159`, `count_label_2=0`, `count_label_4=1194`, `tumor_voxels=125353`) and absent from `val_patients.csv` and `test_patients.csv`. (**PASS**)
- **Rare Label-Combination Counts vs. `split_summary.json`:**
  - `train`: `{'L1=1_L2=1_L4=1': 827, 'L1=0_L2=1_L4=1': 25, 'L1=1_L2=1_L4=0': 19, 'L1=0_L2=1_L4=0': 4, 'L1=1_L2=0_L4=1': 1}` (exact match)
  - `val`: `{'L1=1_L2=1_L4=1': 176, 'L1=0_L2=1_L4=1': 6, 'L1=1_L2=1_L4=0': 4, 'L1=0_L2=1_L4=0': 1}` (exact match)
  - `test`: `{'L1=1_L2=1_L4=1': 177, 'L1=0_L2=1_L4=1': 6, 'L1=1_L2=1_L4=0': 4, 'L1=0_L2=1_L4=0': 1}` (exact match)
  (**PASS**)
- **TAR Archive Member Verification:** Read-only scan of `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` regular file entries confirmed all `6,255` manifest paths exist in the TAR (`0` missing) and `0` rows have a patient-ID/member-path mismatch (`./{pid}/{pid}_{mod}.nii.gz`). (**PASS**)

---

## 6. Spatial Geometry Limitation (Requirement 8)

- **Status:** **NOT VERIFIED** (by design, deferred to Phase 2).
- `image_metadata.csv` confirms `240x240x155` dimensions, `1.0x1.0x1.0` voxel spacing, and `LPS` `axcodes` across all `6,255` files, but does not store full 4×4 affine matrices (off-diagonal rotation/shear terms) and documents `301` patients with differing `sform_code`/`qform_code` values across their 5 modalities. Full 4×4 affine alignment across modalities must be explicitly checked during Phase 2 preprocessing before tensor generation.

---

## 7. Overall Phase 1B Verdict & Readiness for Phase 1C

- **Overall Phase 1B Status:** **PASS** (all manifest, integrity, checksum, determinism, rare-stratum, and TAR-reference checks passed; full 4×4 affine alignment remains explicitly **NOT VERIFIED** until Phase 2).
- **Failed Checks:** None (`0` failures).
- **Unverified Checks:** Full 4×4 affine spatial alignment across modalities (Requirement 8 — intentionally deferred to Phase 2). Note also that Phase 1B manifests are stored in `dataset/splits/` rather than `dataset/audit/`.
- **Can Phase 1C Safely Begin?** **YES.** `train_patients.csv` (`876` patients), `val_patients.csv` (`187` patients), and `test_patients.csv` (`188` patients) are verified, disjoint, deterministic, and strictly isolated. Phase 1C (federated client partition design from `train_patients.csv` only) can safely begin once approved, while keeping `test_patients.csv` strictly held out and deferring full 4×4 affine verification to Phase 2 preprocessing.
