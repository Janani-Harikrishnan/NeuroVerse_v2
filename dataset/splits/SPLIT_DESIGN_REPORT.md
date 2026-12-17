# Deterministic Patient-Level Split Design Report (Phase 1B)

**Generated (UTC):** `2026-12-07T18:25:01.988883+00:00`  
**Random Seed:** `42` (`numpy.random.Generator(PCG64(42))`)  
**Source Truth:** Phase 1A audit artifacts under `dataset/audit/` referencing `/home/janani/Neuroverse/BraTS2021_Training_Data.tar`  

---

## 1. Phase 1A Inventory & Spatial Alignment Validation

- **Verified Unique Patients:** `1251` (all 5 modalities present per patient, `6,255` metadata rows).
- **Affine Metadata Check & Explicit Limitation:**
  - `affine_summary` is present for all `6,255` modality rows and shows uniform `ax=LPS`, `diag=[-1.0, -1.0, 1.0]`, and `origin=[0.0, 239.0, 0.0]` (up to `-0.0` vs `0.0` formatting).
  - **Detected Cross-Modality Differences:** `301` patients have differing `sform_code`/`qform_code` values across their 5 modalities (`536` when including `-0.0` vs `0.0` formatting).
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
4. **Rare Singleton Compromise:** Exactly 1 patient (`BraTS2021_01531`) has combination `L1=1_L2=0_L4=1`. Because 1 patient cannot appear in multiple partitions, it is deterministically assigned to `train` (70% majority partition). Consequently, `val` and `test` contain `0` instances of `L1=1_L2=0_L4=1`.

### Stratum Allocation Table
| Stratum | Total | Train (70%) | Val (15%) | Test (15%) |
|---|---:|---:|---:|---:|
| `L1=0_L2=1_L4=0` | 6 | 4 | 1 | 1 |
| `L1=0_L2=1_L4=1_High` | 18 | 12 | 3 | 3 |
| `L1=0_L2=1_L4=1_Low` | 19 | 13 | 3 | 3 |
| `L1=1_L2=0_L4=1` | 1 | 1 | 0 | 0 |
| `L1=1_L2=1_L4=0_High` | 13 | 9 | 2 | 2 |
| `L1=1_L2=1_L4=0_Low` | 14 | 10 | 2 | 2 |
| `L1=1_L2=1_L4=1_Q1` | 295 | 207 | 44 | 44 |
| `L1=1_L2=1_L4=1_Q2` | 295 | 206 | 44 | 45 |
| `L1=1_L2=1_L4=1_Q3` | 295 | 207 | 44 | 44 |
| `L1=1_L2=1_L4=1_Q4` | 295 | 207 | 44 | 44 |
| **Total** | **1251** | **876** | **187** | **188** |

---

## 3. Label & Tumour-Burden Distributions Across Partitions

| Partition | Patients | Label 1 Present | Label 2 Present | Label 4 Present | Mean Tumour Voxels | Median Tumour Voxels | Mean Burden |
|---|---:|---:|---:|---:|---:|---:|---:|
| `overall` | 1251 (100.0%) | 1208 (96.56%) | 1250 (99.92%) | 1218 (97.36%) | 95,967.6 | 89,335.0 | 1.0749% |
| `train` | 876 (70.024%) | 847 (96.69%) | 875 (99.89%) | 853 (97.37%) | 95,754.3 | 88,919.0 | 1.0725% |
| `val` | 187 (14.948%) | 180 (96.26%) | 187 (100.0%) | 182 (97.33%) | 96,510.1 | 89,260.0 | 1.0810% |
| `test` | 188 (15.028%) | 181 (96.28%) | 188 (100.0%) | 183 (97.34%) | 96,421.9 | 90,324.0 | 1.0800% |

- **Balance Assessment:** Presence rates of labels `1` (`~96.5%`), `2` (`~99.9%–100%`), and `4` (`~97.3%–97.4%`) and both mean and median tumour burdens (`~1.07%`–`1.08%`) are closely matched across `train`, `val`, and `test`.
- **Minor Remaining Imbalance:** Only the 1 singleton patient lacking label `2` (`L1=1_L2=0_L4=1`) resides solely in `train`, and discrete integer rounding across small strata (`FTT`, `TTF`) causes ≤0.5% variation in rare-label percentages.

---

## 4. Automated Validation Checks

All automated checks passed:
- Train / Val / Test counts: `876` / `187` / `188` (`total = 1251`).
- Zero patient overlap across partitions: `True`.
- All 5 TAR modality references present per patient: `True`.
- Re-running with `seed=42` produces identical manifests: `True`.

Manifest SHA-256 checksums:
- `train_patients.csv`: `b001c88d769e71f05ae9c9bbdc5190a4d38e4385f88c812934cbf3774b99c1b8`
- `val_patients.csv`: `46db72c9c2689612f56f8da51eb24334212a3bd34368a106d5c4dcf2718c0e40`
- `test_patients.csv`: `e6fafe49979051b6d11e86403b5c5230ae3fe7b0fe1e5e9df3ce4e102e2470ff`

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
