# Phase 2A MRI Geometry & Spatial Alignment Audit Report

**Audit Timestamp (UTC):** `2026-12-08T16:51:19.631482+00:00`  
**Source Archive:** `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (sequential read-only TAR header scan, zero extraction)  
**Runtime:** `6.145 s`  
**Overall Phase 2A Status:** `PASS`

---

## 1. Audit Scope & Header Integrity

- **Patients Audited:** `1251`
- **NIfTI Files Audited:** `6255` (`5` modalities per patient: `flair`, `t1`, `t1ce`, `t2`, `seg`)
- **Readable / Valid Headers:** `6255`
- **Invalid / Missing Headers:** `0` / `0`
- **Intensity Scaling (`scl_slope`, `scl_inter`):** `{'slope=None,inter=None': 6255}` (all `None`, i.e., raw `NaN` NIfTI default meaning unscaled stored intensities).

---

## 2. Geometry, Spacing, Form Codes & Effective Affine Distributions

- **Dimensions:** `{'240x240x155': 6255}`
- **Voxel Spacings (mm):** `{'1.0x1.0x1.0': 6255}`
- **Orientation (`axcodes`):** `{'LPS': 6255}`
- **Affine Determinant (`det`):** `{'1.000000': 6255}`
- **`qform_code` Distribution:** `{'1': 5576, '2': 679}`
- **`sform_code` Distribution:** `{'0': 3324, '1': 2931}`
- **Effective Affine Source (`sform` if `sform_code > 0` else `qform`):** `{'sform': 2931, 'qform': 3324}`
- **Patients with Differing `qform_code`/`sform_code` Across Modalities:** `301` / `1251`
- **Unique Effective 4×4 Affines (after `-0.0` normalization):** `1` (`['[[-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 239.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]']`)

---

## 3. Cross-Modality Spatial Alignment Results

Tolerances used: `ALIGNED` if identical dimensions, identical `axcodes`, `max_affine_diff <= 1e-06`, and `max_corner_diff_mm <= 1e-06`; `ALIGNED_WITH_TOLERANCE` if within `0.001`; otherwise `MISALIGNED`.

| Classification | Patient Count |
|---|---:|
| `ALIGNED` | 1251 |
| `ALIGNED_WITH_TOLERANCE` | 0 |
| `MISALIGNED` | 0 |
| `INCOMPLETE_METADATA` | 0 |
| `INVALID_HEADER` | 0 |

- **Max Observed Pairwise Affine Difference Across All 1,251 Patients:** `0.0`
- **Max Observed Pairwise Physical Corner Difference Across All 1,251 Patients:** `0.0` mm
- **Spatial Mismatches / Non-Aligned Examples:**
  None (`0` misaligned, invalid, or incomplete patients).
- **Tolerance-Only Examples:**
  None (`0` patients fell in `(1e-6, 1e-3]`; all aligned patients matched within `1e-6`).

---

## 4. Preprocessing Implications & Recommendations

1. **Form-Code Differences Are Benign:** Although `301` patients exhibit differing `qform_code`/`sform_code` metadata across modalities (e.g., MRI volumes using `sform=0, qform=1` while `seg` uses `sform=1, qform=1` or `2`), resolving each file via the standard NIfTI-1 effective affine rule (`get_best_affine()`) yields **identical 4×4 physical geometry** across all 5 modalities (`max_affine_diff = 0.0`, `max_corner_diff_mm = 0.0`).
2. **Resampling Required?** **`NO`** — all `6,255` volumes share exact `240×240×155` voxel grids, `1.0×1.0×1.0` mm isotropic spacing, `LPS` orientation, and aligned physical coordinates. No spatial resampling or rigid registration is needed in Phase 2B.
3. **Recommended Reference Modality:** Any modality may serve as the canonical grid since all 5 are aligned; **`flair`** (or **`t1ce`**) is recommended as the reference header/spatial anchor when writing sanity assertions during Phase 2B preprocessing.
4. **Recommended Phase 2B Runtime Guard:** Keep a lightweight assertion checking `(shape == (240, 240, 155))` and `np.allclose(aff_mod, aff_flair, atol=1e-5)` per patient during preprocessing, and cast intensities to `float32` (since Phase 1A observed mixed `int16`/`float32` dtypes).

---

## 5. Limitations

- **Header-Only Inspection:** Per Phase 2A scope, voxel payloads were not decompressed here (full gzip CRC + voxel decompression and segmentation label distributions were already verified in Phase 1A for all `6,255` files with `0` errors).
- **Registration Quality Beyond Headers:** Header affines prove grid and coordinate-system alignment in the BraTS 2021 skull-stripped, co-registered release; anatomical cross-modality registration quality is inherited from the official BraTS 2021 preprocessing pipeline.
