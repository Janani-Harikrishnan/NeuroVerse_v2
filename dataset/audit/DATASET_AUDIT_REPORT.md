# BraTS 2021 Raw Dataset Audit Report (Phase 1A)

**Audit Timestamp (UTC):** `2026-12-07T18:15:38.314604+00:00`  
**Source Archive:** `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (`13,396,408,320` bytes)  
**Audit Scope:** `full` (`1251` / `1251` patients)  
**Runtime:** `105.7 s`  
**Overall Audit Status:** `PASS`

---

## 1. Audit Methodology

- **Zero-Extraction Streaming Inspection:** Opened `BraTS2021_Training_Data.tar` strictly in read-only mode (`tarfile` + direct byte-offset reads). No archive files were extracted to disk and the source archive was never modified.
- **Header & Integrity Verification:** Cataloged all `7508` TAR entries to check patient ID uniqueness, modality completeness (`flair`, `t1`, `t1ce`, `t2`, `seg`), duplicates, and unexpected files.
- **Full NIfTI Decompression & Validation:** For every audited file, streamed compressed `.nii.gz` bytes through `gzip.GzipFile` and `nibabel.Nifti1Image.from_file_map`, verified header metadata (`dimensions`, `voxel_spacing`, `dtype`, `axcodes`, `affine`), forced complete voxel array decompression + trailing gzip CRC check, checked floating-point finiteness, and verified cross-modality spatial compatibility within each patient without retaining image arrays in RAM.
- **Duplicate Archive Check:** Computed SHA-256 checksums of all files inside `BraTS2021_00495.tar` and `BraTS2021_00621.tar` and compared them byte-for-byte against `BraTS2021_Training_Data.tar`.

---

## 2. Key Findings

### 2.1 Inventory & Archive Completeness
- **Total Unique Patients in Main Archive:** `1251`
- **Audited Patients:** `1251`
- **Expected vs. Observed Patient NIfTI Files:** `6255` expected / `6255` observed
- **Patients Missing Any Modality:** `0`
- **Duplicate Member Names / Patient Dirs / Modalities:** `0` / `0` / `0`
- **Unexpected Archive Entries:** `1` (`[{'name': './.DS_Store', 'type': 'file', 'size': 6148}]`)

### 2.2 Additional Single-Patient Archives
- `/home/janani/Neuroverse/BraTS2021_00495.tar`: exists=`True`, patients=`['BraTS2021_00495']`, all_present_in_main=`True`, all_byte_identical_to_main=`True`
- `/home/janani/Neuroverse/BraTS2021_00621.tar`: exists=`True`, patients=`['BraTS2021_00621']`, all_present_in_main=`True`, all_byte_identical_to_main=`True`

### 2.3 NIfTI Metadata & Decompression Integrity
- **Corrupt or Unreadable Files:** `0`
- **Non-Finite Intensity Files:** `0`
- **Shape-Inconsistent Patients:** `0`
- **Observed Dimensions:** `{'240x240x155': 6255}`
- **Observed Voxel Spacings:** `{'1.0x1.0x1.0': 6255}`
- **Observed Orientations (`axcodes`):** `{'LPS': 6255}`
- **Observed Data Types by Modality:** `{'flair': {'int16': 1059, 'float32': 192}, 't1': {'int16': 1060, 'float32': 191}, 't1ce': {'int16': 1059, 'float32': 192}, 't2': {'int16': 1062, 'float32': 189}, 'seg': {'uint8': 427, 'uint16': 753, 'int16': 71}}`

### 2.4 Segmentation Label Audit (Original Labels — No Remapping Applied)
- **All Observed Unique Labels:** `[0, 1, 2, 4]`
- **Expected BraTS 2021 Labels:** `[0, 1, 2, 4]`
- **Patients with Unexpected Labels:** `0`
- **Patients with Empty Tumor (`tumor_voxels == 0`):** `0`

| Original Label | Patients Containing Label | Total Voxel Count | Voxel Share |
|---|---|---|---|
| `0` | 1251 / 1251 | 11,048,872,504 | 98.9251% |
| `1` | 1208 / 1251 | 17,896,396 | 0.1602% |
| `2` | 1250 / 1251 | 75,328,509 | 0.6744% |
| `4` | 1218 / 1251 | 26,830,591 | 0.2402% |

*(BraTS convention: `0` = background, `1` = NCR/NET, `2` = ED, `4` = ET; note label `3` is absent as expected in BraTS 2021.)*

---

## 3. Problems Detected

- **Archive Metadata Junk:** `1` unexpected archive entry (`./.DS_Store` macOS metadata file, `6,148` bytes) at archive root. Harmless and safely ignored by patient-ID regex filtering.
- **NIfTI Header `vox_offset = 0` with Extension:** Raw BraTS `.nii.gz` files store `vox_offset=0` with a 1-entry header extension; `nibabel` handles this transparently during `Nifti1Image.from_file_map`, and all audited files decompressed cleanly.
- **Corrupt / Missing / Unexpected-Label Issues:** Corrupt=`0`, Missing=`0`, Shape Mismatches=`0`, Unexpected Labels=`0`.
- **Disk Space Constraint:** `5.58 GB` free on `/` after audit.

---

## 4. Limitations

- Non-segmentation modalities (`flair`, `t1`, `t1ce`, `t2`) were checked for header integrity, full gzip decompression, shape compatibility, and finiteness, but full intensity distribution statistics (mean/std/percentiles/zero-brain ratio) are deferred to Phase 1B/2 preprocessing design.
- Cross-check against extracted reference `/home/janani/Neuroverse/BraTS2021_00000`: `{'reference_dir': '/home/janani/Neuroverse/BraTS2021_00000', 'patient_id': 'BraTS2021_00000', 'verified': True, 'mismatches': []}`

---

## 5. Recommendations

1. **Dataset Suitability:** Based on this Phase 1A audit, `BraTS2021_Training_Data.tar` is suitable as the single authoritative raw data source for Phase 1B (patient-level split design) and Phase 2 (preprocessing).
2. **Exclude Redundant Archives:** Do not ingest `BraTS2021_00495.tar` or `BraTS2021_00621.tar` separately—both are byte-for-byte duplicates of patients already in `BraTS2021_Training_Data.tar`.
3. **Label Remapping in Phase 2:** Remap original label `4 -> 3` (or construct `WT = (1, 2, 4)`, `TC = (1, 4)`, `ET = 4` target channels directly) during preprocessing, never mutating the raw TAR.
4. **Disk-Safe Preprocessing Pipeline:** Continue reading directly from `BraTS2021_Training_Data.tar` (or free `>= 25 GB` disk space first) before generating `dataset/preprocessed/`.
