# Dataset Status Report

**Inspection Date:** 2026-12-07  
**Target Dataset:** BraTS 2021 (Multimodal 3D MRI: `T1`, `T1ce`, `T2`, `FLAIR`, `seg`)

---

## 1. Executive Summary

- **Original BraTS 2021 NIfTI Dataset Available?** **YES** — stored locally in compressed/archived `.tar` format at `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (`13G` / `13,396,408,320` bytes), containing **1,251 patients** (**6,255 `.nii.gz` files**).
- **Extracted NIfTI Files Currently on Disk:** Only **1** patient directory (`/home/janani/Neuroverse/BraTS2021_00000/`, 5 `.nii.gz` files, `9.6 MB`).
- **Archive `/home/janani/Downloads/archive.zip`:** **NOT BraTS 2021.** Contains a single CSV file (`PS_20174392719_1491204439457_log.csv`), which is a financial transaction log dataset.
- **Legacy Preprocessed Partitions (`/home/janani/Neuroverse/IID_Clients/`):** Present (`16 GB`, `.npz` files), left completely **untouched**, and strictly **excluded** from the new project.
- **Critical Blocker Before Extraction:** Available disk space on `/` (`/dev/nvme0n1p6`) is **`6.4 GB`**, which is insufficient to extract the `13 GB` `BraTS2021_Training_Data.tar` directly in full.

---

## 2. Detailed Discovery Findings

### 2.1 Original BraTS 2021 Archives Found
| File Path | Size | Contents Verified (Read-Only) |
|---|---|---|
| `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` | `13G` (`13,396,408,320` B) | `7,508` tar entries: `1,251` patient directories (`BraTS2021_00000` ...), `6,255` `.nii.gz` files (`_flair`, `_t1`, `_t1ce`, `_t2`, `_seg` per patient), `./`, `./.DS_Store` |
| `/home/janani/Neuroverse/BraTS2021_00495.tar` | `9.9M` | `5` `.nii.gz` files for `BraTS2021_00495` (`_flair`, `_seg`, `_t1`, `_t1ce`, `_t2`). Note: `BraTS2021_00495` also exists inside `BraTS2021_Training_Data.tar`; checksum/timestamp comparison should be done before final staging. |
| `/home/janani/Neuroverse/BraTS2021_00621.tar` | `11M` | `5` `.nii.gz` files for `BraTS2021_00621` (`_flair`, `_seg`, `_t1`, `_t1ce`, `_t2`). Note: `BraTS2021_00621` also exists inside `BraTS2021_Training_Data.tar`; checksum/timestamp comparison should be done before final staging. |

### 2.2 Extracted NIfTI Files Found on Disk
- `/home/janani/Neuroverse/BraTS2021_00000/` (`9.6M`):
  - `BraTS2021_00000_flair.nii.gz`
  - `BraTS2021_00000_t1.nii.gz`
  - `BraTS2021_00000_t1ce.nii.gz`
  - `BraTS2021_00000_t2.nii.gz`
  - `BraTS2021_00000_seg.nii.gz`
- Total extracted `.nii` / `.nii.gz` files across `/home/janani`: **5** (all belonging to `BraTS2021_00000`).

### 2.3 Inspection of `/home/janani/Downloads/archive.zip`
- **Path:** `/home/janani/Downloads/archive.zip`
- **Compressed Size:** `178M` (`186,385,561` bytes)
- **Inspection Method:** `unzip -l` (non-destructive, not extracted)
- **Contents:**
  - `PS_20174392719_1491204439457_log.csv` (`493,534,783` bytes uncompressed, timestamp `2019-09-20 12:26`)
- **Conclusion:** Unrelated dataset (PaySim mobile money simulation CSV). Do not use for NEUROVERSE.

### 2.4 Other BraTS-Related Files in `/home/janani/Downloads/`
- `/home/janani/Downloads/BraTS2021_01425.zip`: contains 1 preprocessed file `BraTS2021_01425.npz` (`13,098,373` bytes).
- `/home/janani/Downloads/BraTS2021 MRI Original vs Processed Panels.png`
- `/home/janani/Downloads/BraTS MRI Segmentation Comparison.png`

### 2.5 Legacy Project Directory (`/home/janani/Neuroverse/`) — Read-Only Audit
Nothing inside `/home/janani/Neuroverse/` was modified, moved, renamed, or deleted. Observed layout (`44G` total):
- `IID_Clients/` (`16G`):
  - `C1/train` (`284` `.npz`), `C1/val` (`71` `.npz`)
  - `C2/train` (`283` `.npz`), `C2/val` (`71` `.npz`)
  - `C3/train` (`283` `.npz`), `C3/val` (`71` `.npz`)
  - `GlobalTest/test` (`188` `.npz`)
  - `Training_Scripts/`, `Training_Results_Final/`, `Global_Test_Results/`, `Visualization/`
- `Federated/` (`16G`)
- `Global_Data/` (`training_pool.csv`, `global_test.csv`)
- `Preprocessing/` (`30M`)
- `BraTS2021_Training_Data.tar` (`13G`), `BraTS2021_00495.tar`, `BraTS2021_00621.tar`, `BraTS2021_00000/`

**Policy:** All legacy `.npz` partitions and CSV splits are **excluded** from `/home/janani/Projects/Neuroverse/`.

---

## 3. Storage & Next-Step Considerations

- **Current Disk Usage (`/dev/nvme0n1p6`):** `137G` used / `151G` total (**`6.4G` available**, `96%` full).
- **No external mounts detected** under `/mnt` or `/media/janani`.
- **Action Required Before Data Staging:**
  1. Confirm with user how to handle storage: either free disk space (`>= 25–30 GB` recommended) or design a streaming tar-to-preprocessed pipeline (reading `.nii.gz` directly from `BraTS2021_Training_Data.tar` in memory / temporary patient buffer) with compact float16/compressed storage.
  2. Confirm whether `BraTS2021_00495.tar` and `BraTS2021_00621.tar` are corrected patches that should supersede the corresponding patient folders in `BraTS2021_Training_Data.tar`.
