# Phase 8 Pre-Flight Audit — Task 3: BraTS-Africa Pipeline Readiness

**Audit Timestamp:** `2026-12-16T19:28:52+05:30`  
**Inspected Modules:** [scripts/preprocess_brats.py](file:///home/janani/Projects/Neuroverse/scripts/preprocess_brats.py), [configs/preprocessing.yaml](file:///home/janani/Projects/Neuroverse/configs/preprocessing.yaml), [centralized/training/dataset.py](file:///home/janani/Projects/Neuroverse/centralized/training/dataset.py)

---

## 1. Capability Audit Against BraTS-Africa Requirements

| Requirement | Current Implementation Evidence | Status | Gap / Action Needed |
|---|---|---|---|
| **External NIfTI Loading (Extracted Directory / ZIP)** | `load_patient_volumes_from_tar` (`preprocess_brats.py:135–207`) only accepts `tarfile.TarFile` and manifest columns `f"{mod}_member"`. Zero filesystem `.nii.gz` directory loader exists. | **FAIL (Missing)** | Implement standalone `load_patient_volumes_from_dir` supporting BraTS-2023/SSA file naming (`t1n, t1c, t2w, t2f, seg` vs `t1, t1ce, t2, flair, seg`). |
| **Four MRI Modalities & Correct Ordering (`[FLAIR, T1, T1ce, T2]`)** | `configs/preprocessing.yaml:11–16` enforces `["flair", "t1", "t1ce", "t2"]`, stacking `[4, D, H, W]` cleanly (`preprocess_brats.py:193`). | **PASS (for BraTS21)** / **WARNING (naming)** | Map BraTS 2023 modality suffixes (`t2f -> flair`, `t1n -> t1`, `t1c -> t1ce`, `t2w -> t2`) explicitly in an external adapter so channel order remains identical. |
| **Legacy Label Schema `{0, 1, 2, 4}`** | `LABEL_MAP_DEFAULT = {0: 0, 1: 1, 2: 2, 4: 3}` (`preprocess_brats.py:28`) and `remap_segmentation` (`lines 271–314`) verify integer labels and preserve tumor voxel counts identically. | **PASS** | Works cleanly for `{0, 1, 2, 4}` inputs. |
| **Modern Label Schema `{0, 1, 2, 3}` (BraTS 2023 / BraTS-Africa)** | `remap_segmentation` (`lines 287–289`) raises `ValueError: Unexpected segmentation labels [3]` if label `3` appears in raw NIfTI masks! | **FAIL (Incompatible)** | Add configurable `schema` (`brats2021_legacy: {0:0,1:1,2:2,4:3}` vs `brats2023_standard: {0:0,1:1,2:2,3:3}`) with explicit verification on staged masks. |
| **Safe Label Remapping (No Double-Remap)** | Current validator rejects unknown keys rather than silently mapping, preventing corruption—good defensive pattern to extend per dataset schema. | **WARNING (Needs Schema Guard)** | Verify raw mask unique integers across staged `BraTS-Africa` files before choosing the mapping dictionary; never apply `{4->3}` blindly to `{0,1,2,3}` or vice-versa. |
| **Per-Patient Nonzero Z-Score Normalization** | `normalize_nonzero_zscore` (`lines 210–268`) computes `float64` foreground mean/std over `chan != 0.0`, outputs `float32`, keeps background `0.0`, guards empty foreground and `sigma < 1e-8`. | **PASS** | Directly reusable for `BraTS-Africa`. |
| **Foreground Cropping & Spatial Geometry Compatibility** | `compute_foreground_bbox` (`lines 317–340`) + `apply_common_crop` (`lines 342–367`) crop union nonzero MRI with `margin=[4,4,4]` and assert `0` lost tumour voxels for classes `1, 2, 3`; expects `240×240×155` `(X,Y,Z)` transposed by `[2,1,0]` to `(D,H,W)`. | **PASS (Pending Header Check)** | Upon staging `BraTS-Africa`, run read-only NIfTI geometry verification (`shape`, `affine`, `axcodes`, `zooms`) first before cropping. |
| **Unannotated Subject Handling** | `preprocess_single_patient` (`line 376`) assumes every row has a `seg` file. | **FAIL (Missing Check)** | Must inspect `BraTS-Africa` `730` series (`146` subjects) to verify if all `146` or only `60`–`95` carry masks; skip/quarantine unmasked cases cleanly instead of crashing. |
| **Multi-Source NPZ Dataset Loading (`BraTSNPZDataset`)** | `dataset.py:125` resolves `self.data_dir / f"{pid}.npz"` from a single directory; cannot combine `dataset/preprocessed/train/` (`C1..C5`) with `dataset/external/brats_africa/preprocessed/` (`C6`). | **FAIL (Missing)** | Extend `BraTSNPZDataset` (or Phase 8 subclass) to resolve optional `npz_path` column from client manifests while keeping backwards compatibility for existing manifests. |

---

## 2. Summary of External Pipeline Readiness

**Verdict:** **`FAIL` (Implementation Required Before Phase 8 Step 0)** — The numerical core (`normalize_nonzero_zscore`, `compute_foreground_bbox`, `apply_common_crop`, `save_patient_npz`) is solid and directly reusable, but `4` targeted adaptations are missing:
1. Directory-based `.nii.gz` loader supporting BraTS 2023+ filename tokens (`t2f, t1n, t1c, t2w, seg`).
2. Multi-schema label mapper supporting `{0, 1, 2, 3}` natively alongside `{0, 1, 2, 4}`.
3. Defensive mask-presence & geometry header verification for `146` staged subjects (`datainfo.xlsx` integration).
4. Manifest-driven `npz_path` resolution in `BraTSNPZDataset` so multi-domain FL (`BraTS 2021 + BraTS-Africa`) can load seamlessly from two preprocessed folders.
