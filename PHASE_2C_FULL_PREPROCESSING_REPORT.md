# Phase 2C Full-Dataset Preprocessing Report

**Generated (UTC):** `2026-12-08T17:32:42Z`  
**Status:** **`PASS`**  
**Source Archive:** `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (read-only, untouched)  
**Configuration:** `configs/preprocessing.yaml` (`version 1.0.0`, `seed = 42`)

---

## 1. Phase 2B Audit Summary

Prior to launching Phase 2C, an independent Phase 2B audit (`dataset/preprocessed/PHASE_2B_FINAL_AUDIT.md`) verified:
- **Zero Anatomical Context Loss From Cropping:** Re-inspection of all 10 pilot volumes against raw TAR data confirmed `0` nonzero MRI voxels and `0` segmentation voxels fall outside `crop_bbox_dhw` (BraTS 2021 is skull-stripped in a zero-padded `240×240×155` grid; union-nonzero cropping with `margin=[4,4,4]` removes only empty zero-padding).
- **Precision & Storage Decision:** Compressed `float32` NPZ (`image: float32`, `seg: uint8`) was selected over `float16` because `15.32 GB` estimated (`27.58 GB` upper bound) fits comfortably inside the `45.6 GB` available disk space with zero quantization error.

---

## 2. Execution & Reliability Features (`scripts/preprocess_full_dataset.py`)

- **Workers & Hardware:** `8` CPU worker processes streaming directly via read-only TAR byte-offset lookups (`offset_data`, `size`), reserving the `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.53 GB` VRAM) for Phase 3 training.
- **Atomic Writes & Safe Resume:** Every patient was written to `.<patient_id>.tmp.npz`, validated on disk via `np.load` (shape, dtype, finiteness, label set `{0,1,2,3}`, and exact Phase 1A/1B per-label tumour voxel counts), and atomically moved via `os.replace`. Existing valid outputs can be safely skipped on resume.
- **Disk Monitoring & Progress Tracking:** Real-time `tqdm` progress bar monitored patient throughput, active split, and remaining free disk space (abort guard at `< 3.0 GB` free).

---

## 3. Dataset-Level Measurements & Validation Results

| Split | Patients | Total NPZ Size | Mean / Min / Max NPZ Size | Total Tumour Voxels Preserved | Lost Tumour Voxels |
|---|---:|---:|---|---:|---:|
| `train` | 876 | 10.690 GB | 12.50 / 5.38 / 26.99 MB | 83,880,799 | **0** |
| `val` | 187 | 2.220 GB | 12.16 / 7.19 / 25.79 MB | 18,047,383 | **0** |
| `test` | 188 | 2.293 GB | 12.49 / 6.10 / 24.53 MB | 18,127,314 | **0** |
| **Total** | **1,251** | **15.203 GB** | **12.45 MB overall mean** | **120,055,496** | **0** |

- **Runtime:** `404.3 s` (`6.74 min`), average throughput **`3.09 patients/s`**.
- **Uncompressed Tensor Equivalent:** `74.180 GB` (overall compression factor `4.88×`; mean cropped volume fraction `0.4195`).
- **Disk Space:** `45.60 GB` free before $\rightarrow$ **`30.39 GB` free after** (`0` leftover `.tmp.npz` files).
- **Automated Verification (`tests/test_full_preprocessing.py`):** Confirms exact counts (`876 / 187 / 188`), zero overlap across splits, exact manifest alignment, and exact tumour voxel sum `120,055,496` matching Phase 1A (`17,896,396 + 75,328,509 + 26,830,591`).

---

## 4. Saved Artifacts

- `dataset/preprocessed/train/` (`876` `.npz` files)
- `dataset/preprocessed/val/` (`187` `.npz` files)
- `dataset/preprocessed/test/` (`188` `.npz` files)
- `dataset/preprocessed/full_preprocessing_metadata.csv` (`1,251` rows)
- `dataset/preprocessed/full_preprocessing_summary.json`
- `dataset/preprocessed/PHASE_2B_FINAL_AUDIT.md`
- `PHASE_2C_FULL_PREPROCESSING_REPORT.md`
