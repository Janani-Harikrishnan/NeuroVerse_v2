# Phase 7: External Dataset Feasibility and Compatibility Report

**Investigation Timestamp:** `2026-12-16T14:50:12+05:30`  
**Project Root:** `/home/janani/Projects/Neuroverse`  
**Phase Scope:** Stage A (Official External Dataset Research) & Stage B (Pipeline Compatibility Analysis) — **Read-Only Feasibility Investigation** (`0` downloads started, `0` Phase 1–6 files altered, `0` training runs launched)  
**Local Storage Constraint Verified (`df -h`):** `/dev/nvme0n1p6` has **`7.9 GB` free** out of `151 GB` (`16 GB` Phase 2C NPZ + `11 GB` Phase 6 results + pre-existing files).

---

## 1. Existing Neuroverse Baseline & Constraints Requiring External Validation

Verification of the implemented repository ([scripts/preprocess_brats.py](file:///home/janani/Projects/Neuroverse/scripts/preprocess_brats.py), [configs/phase6/phase6_base.yaml](file:///home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml), [dataset/clients/PHASE_1C_CLIENT_PARTITION_REPORT.md](file:///home/janani/Projects/Neuroverse/dataset/clients/PHASE_1C_CLIENT_PARTITION_REPORT.md), [PHASE_6_EXPERIMENTAL_EVALUATION_REPORT.md](file:///home/janani/Projects/Neuroverse/PHASE_6_EXPERIMENTAL_EVALUATION_REPORT.md)) establishes the exact baseline invariants that any external dataset must satisfy:

- **Input Tensor Schema:** 4-channel `float32` `[4, D', H', W']` strictly ordered `["flair", "t1", "t1ce", "t2"]`, transposed from `(X, Y, Z)` into `(D, H, W)`, per-patient per-modality nonzero z-score normalized, with union-nonzero `margin=[4,4,4]` cropping (or full `240×240×155` SRI24 LPS aligned at `1×1×1 mm`).
- **Target Label Taxonomy:** `uint8` `[D', H', W']` with integer classes `{0: Background, 1: NCR/NET, 2: Edema, 3: Enhancing Tumour}` (`WT = {1,2,3}`, `TC = {1,3}`, `ET = {3}`). Historically, BraTS 2021 stored ET as raw label `4` and remapped `4 -> 3`.
- **Current Scientific Gap:** All `5` Phase 1C federated client scenarios (`iid`, `quantity_skew`, `tumour_burden_skew`, `region_skew`, `combined_non_iid`) are **synthetic partitions of BraTS 2021** (`876` train / `187` val / `188` test). Consequently, Phase 6 could not test genuine cross-scanner, cross-continent, acquisition-protocol domain shift or non-synthetic multi-hospital personalization.

---

## 2. Stage A — Candidate External Dataset Investigation

We distinguish strictly between: *(i) dataset exists*, *(ii) publicly downloadable via automated/Aspera client*, *(iii) requires registration + manual data access approval*, *(iv) NIH Controlled Data Access / restricted*, and *(v) actually feasible to stage and process within Neuroverse without BraTS 2021 overlap*.

### 2.1 BraTS-Africa (`BRATS-AFRICA`) — Primary Recommended Candidate
- **Official Name & Host:** *Expanding the Brain Tumor Segmentation (BraTS) data to include African Populations (BraTS-Africa)*, Version 1 (`2024/09/04`), hosted on **The Cancer Imaging Archive (TCIA)**.
- **Official URL / DOI:** [TCIA BraTS-Africa Collection](https://www.cancerimagingarchive.net/collection/brats-africa/) (`https://doi.org/10.7937/v8h6-8x67`; Adewole et al., *Radiology: Artificial Intelligence*, 2025).
- **Access Tier & License:** **Public, Complete** (`CC BY 4.0`) for the `1.6 GB` preprocessed Challenge NIfTI + Segmentation archive (`IBM Aspera Connect`) and `17 KB` `BraTS-Africa_TCIA_datainfo.xlsx`. *(A separate raw `Unprocessed NIfTI radiology Images` tier is restricted under `NIH Controlled Data Access Policy` and is not needed.)*
- **Cohort Size & Case Mix:** **`146` adult patients** with preoperative brain tumors retrospectively acquired from `5` diagnostic centers in Nigeria (`CRV`, `LASUTH`, `LILY`, `NKDC`, `MEDHUB`): **`95` adult diffuse gliomas** + **`51` other CNS neoplasms**.
- **Acquisition & Domain Shift Value:** Real `1.5T` clinical MRI scanners (`Siemens Magnetom Essenza`, `Philips Achieva`, `GE SIGNA Explorer`, `GE SIGNA Creator`) with thick anisotropic native slices (`1×1×3 mm` to `1×1×5 mm`), providing genuine lower-field, anisotropic-acquisition, and clinical presentation domain shift compared to predominantly `3T` North American/European BraTS 2021 scans.
- **Format, Geometry & Modalities:** `NIfTI (.nii.gz)`, **`730` series (`146 × 5`)** covering `T1`, `T1ce`, `T2`, `T2-FLAIR`, and segmentation; preprocessed with `CaPTk 1.9.0` to **SRI24 atlas (`240×240×155`), `1×1×1 mm` isotropic**, skull-stripped, `nnUNet`-pre-annotated, and manually reviewed/approved in `ITK-SNAP 4.0.0`.
- **BraTS 2021 Overlap:** **Zero (`0` patients)** — curated retrospectively for BraTS 2023 SSA (`0%` training leakage).
- **Pre-download Verification Gaps (Marked Explicitly):**
  1. While `730` series across `146` subjects minus `585` MR-only series equals `145–146` files (consistent with `5` files per subject), historical BraTS 2023 challenge splits used `60` train / `35` val / `51` test. Upon staging `1.6 GB` in Phase 8, we must verify directly from headers/masks how many of the `146` subjects carry populated ground-truth segmentations vs empty/hidden masks.
  2. Verify raw segmentation integer values (`{0, 1, 2, 3}` BraTS 2023+ schema vs legacy `{0, 1, 2, 4}`) so `ET` is never double-remapped or dropped.
  3. Separate the `95` diffuse gliomas from the `51` other CNS neoplasms using `BraTS-Africa_TCIA_datainfo.xlsx` so primary adult-glioma external generalization (`n <= 95`) is reported cleanly alongside full-cohort (`n <= 146`) evaluation.
- **Storage Feasibility:** **`1.6 GB`** official archive + `~1.8 GB` Phase 2C-equivalent `.npz` (`~3.4 GB` combined) **fits inside the current `7.9 GB` free disk space** without deleting any Phase 1–6 artifact.

### 2.2 UCSF-PDGM (`UCSF-PDGM`, Version 5) — Strong Secondary Candidate (Storage-Blocked Locally)
- **Official Name & Host:** *The University of California San Francisco Preoperative Diffuse Glioma MRI (UCSF-PDGM)* Dataset, Version 5 (`2025/05/30`), hosted on **TCIA** (`Calabrese et al., Radiology: AI 2022, DOI: 10.1148/ryai.220058`).
- **Official URL:** [https://www.cancerimagingarchive.net/collection/ucsf-pdgm/](https://www.cancerimagingarchive.net/collection/ucsf-pdgm/)
- **Access Tier & License:** **Public, Complete** (`CC BY 4.0`) via `IBM Aspera Connect`.
- **Cohort & Overlap:** **`495` unique patients** (`501` studies after duplicate/follow-up consolidation) with WHO Grade II–IV diffuse gliomas, `3.0T` GE Discovery 750 (`3D T2`, `3D FLAIR`, `T1`, `T1ce`, plus `SWI/DWI/HARDI/ASL`), skull-stripped (`brain_mask`), structural volumes aligned in `240×240×155 @ 1×1×1 mm` with BraTS labels `{0, 1, 2, 4}` manually corrected by radiologists (`2` expert reviewers).
- **Verified BraTS 2021 Overlap:** Per TCIA's live `RSNA-ASNR-MICCAI-BRATS-2021` collection record (`https://www.cancerimagingarchive.net/analysis-result/rsna-asnr-miccai-brats-2021/`), **`298` subjects** (`1,192` series, `3 GB` `UCSF-PDGM v1`) are **directly included inside BraTS 2021**, leaving **`~197` non-overlapping UCSF-PDGM subjects**. Filtering strictly requires cross-referencing TCIA's `ID Crosswalk map between BraTS ID and TCIA ID.xlsx` (`78.12 KB`) and `UCSF-PDGM-metadata`.
- **Why Blocked for Immediate Phase 8 Execution:** The official TCIA Version 5 archive bundles all structural + advanced diffusion/perfusion modalities into a single **`142 GB` `IBM Aspera Connect` package**, which is **`18×` larger than the remaining `7.9 GB` free disk** (and nearly equals the entire `151 GB` NVMe partition). Third-party `~6.2 GB` structural repackagings exist on community platforms, but relying on unverified third-party mirrors violates provenance rigor unless verified checksums/crosswalks match TCIA directly. Viable only if `>= 200 GB` external storage is attached.

### 2.3 UPenn-GBM (`UPENN-GBM`, Version 2) — Secondary / Not Recommended
- **Official Name & Host:** *Multi-parametric magnetic resonance imaging (mpMRI) scans for de novo Glioblastoma (GBM) patients from the University of Pennsylvania Health System (UPENN-GBM)*, Version 2 (`2022/10/24`), hosted on **TCIA** (`Bakas et al., Scientific Data 2022, DOI: 10.7937/TCIA.709X-DN49`).
- **Official URL:** [https://www.cancerimagingarchive.net/collection/upenn-gbm/](https://www.cancerimagingarchive.net/collection/upenn-gbm/)
- **Access Tier & License:** **Public, Complete** (`CC BY 4.0`): **`69 GB`** NIfTI + segmentations (`IBM Aspera Connect`), `139.4 GB` DICOM (`TCIA Data Retriever`).
- **Critical Methodological & Storage Obstacles:**
  1. **Severe BraTS 2021 Overlap:** TCIA's `RSNA-ASNR-MICCAI-BRATS-2021` page explicitly lists **`447` UPenn-GBM subjects** inside BraTS 2021!
  2. **Manual vs. Automated Ground-Truth Split:** Out of `630` total (`611` pre-op) subjects, only **`147` subjects** have expert manually corrected masks (`images_segm`); the remainder carry **automated STAPLE ensemble masks (`automated_segm`)**. Exact manual-mask count outside the `447` BraTS-2021 subjects is **Unknown / Not verified** without the crosswalk, creating a severe risk that nearly all gold-standard manual cases are already inside BraTS 2021 while residual cases have only automated predictions.
  3. **Storage:** `69 GB` NIfTI exceeds `7.9 GB` free disk by **`8.7×`**.

### 2.4 TCGA-GBM & TCGA-LGG (`BraTS-TCGA-GBM` / `BraTS-TCGA-LGG`) — Excluded Due to Leakage
- **Official Host & URLs:** TCIA Analysis Results — [brats-tcga-gbm](https://www.cancerimagingarchive.net/analysis-result/brats-tcga-gbm/) (`102` subjects, `767 MB` ZIP, `CC BY 3.0`; `33`-subject test arm removed per TCIA notice) and [brats-tcga-lgg](https://www.cancerimagingarchive.net/analysis-result/brats-tcga-lgg/) (`65` subjects, `536 MB` ZIP, `CC BY 3.0`; `43`-subject test arm removed). Original DICOMs (`135` / `108` subjects) are restricted under `NIH Controlled Data Access Policy`.
- **Why Excluded:** Legacy `BraTS-TCGA-GBM` and `BraTS-TCGA-LGG` cohorts are **foundational training/benchmark subsets subsumed into BraTS 2021** (`1,251` cases). Using them as external test data would introduce unquantified training-set leakage against our `876`-patient BraTS 2021 split unless proven disjoint via TCIA crosswalk — and with the test arms removed, little or no independent cases remain.

### 2.5 Additional Candidate Datasets Investigated (All Excluded for Primary Validation)
1. **LUMIERE** (*Suter et al., Scientific Data 2022*, Figshare, `CC0`, `91` GBM patients / `638` longitudinal scans / `599` 4-modality scans): Anisotropic native `HD-BET` skull-stripped NIfTI (`CT1 ~285×282`, `FLAIR` slice thickness `3.73 ± 0.68 mm`), **automated segmentations only (`HD-GLIO-AUTO`, `DeepBraTumIA`)** with **no manual voxel ground truth** and post-operative/treatment longitudinal confounders (`>50 GB` full bundle). **Excluded.**
2. **Erasmus Glioma Database (EGD)** (BMIA XNAT, `774` patients: `374` manual + `400` automated): Requires XNAT registration and manual administrator data-access approval (`Restricted`); provides **whole-tumor masks only** (no `NCR/NET` or `ET` subregions). **Excluded.**
3. **Burdenko-GBM-Progression** ([TCIA](https://www.cancerimagingarchive.net/collection/burdenko-gbm-progression/), `180` primary GBM patients): Requires **`NIH Controlled Data Access Policy`** approval; annotations are radiotherapy `RTSTRUCT` (`GTV`, `CTV`, `PTV`, organs at risk) on CT+MRI rather than preoperative `NCR/NET/ED/ET` masks. **Excluded.**
4. **BraTS-PEDs (CBTN-CONNECT)** ([TCIA](https://www.cancerimagingarchive.net/collection/brats-peds/), `457` pediatric/young-adult DMG/HGG patients, `32.7 GB` NIfTI): Represents pediatric brainstem/midline pathology rather than adult supratentorial diffuse glioma and exceeds `7.9 GB` free disk (`4.1×`). **Excluded from primary validation** (exploratory pediatric out-of-domain stress test only if external disk is added).

---

## 3. Stage B — Pipeline Compatibility Assessment

Comparing candidate datasets against [scripts/preprocess_brats.py](file:///home/janani/Projects/Neuroverse/scripts/preprocess_brats.py) and `UNet3D` (`[4, 96, 96, 96]` patches, `InstanceNorm3d`, remapped `{0, 1, 2, 3}`):

| Dimension | BraTS 2021 Pipeline | BraTS-Africa (Primary) | UCSF-PDGM (Secondary, w/ Ext. Disk) | UPenn-GBM / TCGA / LUMIERE / EGD |
|---|---|---|---|---|
| **Modalities** | FLAIR, T1, T1ce, T2 | **Exact match** (`4` sequences) | **Exact match** (plus optional HARDI/ASL ignored) | TCGA/UPenn match; Burdenko/LUMIERE incomplete follow-up |
| **Segmentation Labels** | `{0,1,2,4} -> {0,1,2,3}` (`NCR, ED, ET`) | **`{0,1,2,3}` (`ET=3` in BraTS23+; verify on staging)** | `{0,1,2,4} -> {0,1,2,3}` | **EGD fails** (WT only); **LUMIERE fails** (auto only); **Burdenko fails** (RTSTRUCT) |
| **Geometry & Spacing** | SRI24 LPS `240×240×155`, `1 mm³` | **Exact match** (CaPTk SRI24 `1 mm³`, `240×240×155`; natively `1.5T` `3–5 mm` slices!) | `1 mm³` T2/FLAIR aligned (`240×240×155`) | LUMIERE native anisotropic unregistered across time |
| **Intensity Domain** | Per-patient nonzero z-score (`float32`) | Compatible (1.5T SNR & contrast bias differs — desired OOD shift!) | Compatible (3T GE Discovery 750; minor shift) | Same pipeline, except BraTS21 overlap bias |
| **BraTS 2021 Leakage** | Internal reference (`1,251`) | **Zero (`0` overlap)** | **`298` overlap** (`~197` clean after crosswalk) | **`447` UPenn overlap**; **`102` TCGA subsumed** |
| **Direct External Test (A)** | N/A | **YES** (clean `n <= 146`, glioma `n <= 95`) | Conditional on crosswalk + `142 GB` ext. disk | **NO** (leakage / label mismatch / auto GT) |
| **Cross-Dataset Generalization (B)** | Source domain | **YES** (3T North America/Europe -> 1.5T West Africa) | Conditional (narrower 3T->3T shift) | **NO** |
| **Multi-Site Real FL Client (C)** | Synthetic `C1..C5` | **YES** (`C_Africa` +/or `5` Nigerian centers vs BraTS21) | Conditional (only `~197` residual UCSF-3T site) | **NO** |
| **Client-Matched Pers. Eval (D)** | Lacks hospital test splits | **YES** (separate intra-Africa `val/test` split vs BraTS21 `test`) | Conditional (split `~197` clean UCSF cases) | **NO** |

### Key Compatibility Engineering Actions Before Phase 8
1. **Label-Schema Safe Remapper (`scripts/preprocess_external_brats.py`):** Update label verification from hardcoded `{0,1,2,4} -> {0,1,2,3}` to explicit per-dataset schema configuration (`brats2021_legacy: {0:0, 1:1, 2:2, 4:3}` vs `brats2023_standard: {0:0, 1:1, 2:2, 3:3}`), asserting non-empty ET/TC distribution and preventing silent label `3` rejection or double-mapping!
2. **Metadata Stratification (`BraTS-Africa_TCIA_datainfo.xlsx`):** Parse center ID (`CRV`, `LASUTH`, `LILY`, `NKDC`, `MEDHUB`), scanner field strength, and pathology group (`95` diffuse gliomas vs `51` other CNS neoplasms) before constructing Phase 8 test/FL splits.
3. **Crosswalk Guarantee:** Whenever UCSF-PDGM is enabled on external storage in future extensions, mandate programmatic intersection check against TCIA's `BraTS2021_MappingToTCIA` crosswalk before any patient enters train/val/test.
