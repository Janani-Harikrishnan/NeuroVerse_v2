# STEP 0 & STEP 1 — BRATS-AFRICA STAGING & RAW AUDIT VERIFICATION

**Generated (UTC):** `2026-12-16T16:00:33.515537+00:00`  
**Source Collection:** Official TCIA BraTS-Africa (`https://www.cancerimagingarchive.net/collection/brats-africa/`, DOI: `10.7937/v8h6-8x67`, License: `CC BY 4.0`, Faspex Package `948`)  
**Staging Directory:** `/home/janani/Projects/Neuroverse/dataset/external/brats_africa/raw`  

## 1. Download & Checksum Verification (Step 0)

- Transfer method: Official IBM Aspera Connect (`4.2.19`, user-space only) FASP stream from TCIA Faspex Package `948` (`completed`).
- Expected files (TCIA Faspex): `730` `.nii.gz` files.
- Observed files on disk: `730` `.nii.gz` files (`1.609 GiB`, `1,727,632,847` bytes), `0` failed, `0` skipped, `0` `.partial` / `.aspera-ckpt` leftovers.
- Download duration: `1266.01` seconds.
- Disk space free after Step 0: `50.45 GB` (satisfies `>= 10 GB` target and `5 GB` hard guard).
- Clinical metadata spreadsheet: `BraTS-Africa_TCIA_datainfo_v2.xlsx` (SHA-256: `74ac283bb03c8c867e3671ef6429cbb5577082e14817354270eff2d5d74645eb`).
- Per-file SHA-256 manifest: `dataset/external/brats_africa/raw/step0_download_manifest.json` and `dataset/external/brats_africa/audit/source_sha256_checksums.csv`.

## 2. Raw Data & Geometry Audit (Step 1)

- Staged subjects: **`146`** (`95` in `95_Glioma`, `51` in `51_OtherNeoplasms`).
- Valid annotated masks: **`146 / 146`** (`0` quarantined, `0` empty masks, `0` missing modalities/segmentations).
- Raw spatial dimensions: `{'240x240x155': 146}` (`240x240x155` for all `146` subjects).
- Raw voxel spacing (mm): `{'1.0x1.0x1.0': 146}` (`1.0x1.0x1.0` for all `146` subjects).
- Max intra-patient affine deviation across 5 modalities: `0.0` (exact 5-modality alignment per patient).
- **Critical NIfTI Orientation Audit (`axcodes`):** `{'RAS': 144, 'LPS': 2}` — `144` volumes are **`RAS`** (`+1, +1, +1` diagonal) and `2` volumes (`BraTS-SSA-00044-000`, `BraTS-SSA-00055-000` in `95_Glioma`) are **`LPS`** (`-1, -1, +1` diagonal). Verified empirically against `BraTS 2021` `LPS` brain-mask template: reorienting all `144` `RAS` volumes to canonical **`LPS`** via `nib.orientations.ornt_transform` + `apply_orientation` improved brain-mask Dice overlap in **`144 / 144` (`100%`)** cases (typically `~0.72 -> ~0.90–0.93`). Canonical `LPS` reorientation is therefore enabled in `scripts/preprocess_external_brats.py`.
- **Observed Segmentation Labels:** `[0, 1, 2, 3]` (neither `{4}` nor non-integer/non-finite labels appear in any of the `146` masks).
- **Explicit Label Schema Verified:** **`brats2023_standard`** (`{0: 0, 1: 1, 2: 2, 3: 3}`) — `brats2021_legacy` rejected (`False`).

### Centre × Diagnosis Distribution

| Diagnosis | CRV | LASUTH | LILY | MEDHUB | NKDC | Total |
|---|---:|---:|---:|---:|---:|---:|
| Glioma | 28 | 5 | 0 | 14 | 48 | 95 |
| OtherNeoplasms | 6 | 5 | 1 | 3 | 36 | 51 |

## 3. Finalized BraTS-Africa Patient Splits (Step 2, Seed = 42)

- Primary C6 cohort rule: `glioma_valid_count (95) >= 80: Use verified Glioma cases as primary C6 cohort; report both Glioma-only and All-CNS.`
- **Glioma-only (`n=95`):** `train_africa=57`, `val_africa=14`, `test_africa=24`.
- **All-CNS (`n=146`):** `train_africa=87`, `val_africa=22`, `test_africa=37` (`Glioma` splits are strict subsets of `All-CNS` splits).
- Zero overlap verified between `train_africa`, `val_africa`, `test_africa`, and all `1,251` `BraTS 2021` patient IDs.

## 4. Audit Status

- **Step 0 Staging:** `PASS`
- **Step 1 Raw Data & Geometry Audit:** `PASS` (with canonical `RAS -> LPS` orientation harmonization verified)
- **Step 2 Stratified Split Manifests:** `PASS`
