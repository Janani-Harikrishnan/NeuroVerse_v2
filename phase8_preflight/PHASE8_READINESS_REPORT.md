# NEUROVERSE — Phase 8 Final Readiness Audit Report (`Step H`)

**Audit Date:** `2026-12-16` (`19:57 +05:30`)  
**Verified Current Project Root:** `/home/janani/Projects/Neuroverse` (`3,428+` baseline files + isolated Phase 8 additions; `37 GB` footprint)  
**Final Verdict:** **`GO WITH CONDITIONS`** *(All technical, software, storage, and protocol prerequisites are implemented and unit-tested; zero external downloads or training started. Conditional only on executing **Step 0 `BraTS-Africa` Staging & `--audit-only` Schema/Mask Verification** upon user approval before running Track 1/2/3 experiments.)*

---

## 1–11. Readiness Assessment Table

| # | Audit Category | Classification | Verified Evidence & Observations |
|---:|---|---|---|
| 1 | **Project Preservation Status** | **`PASS`** *(w/ legacy TAR **`WARNING`**)* | Phases 1–7 reports, `66` `best_model.pt` checkpoints, `6` pre-Phase-8 configs, `876/187/188` `.npz` splits, and all SHA-256 split manifests are **100% intact** (`0` files overwritten/deleted; verified in `test_08_preservation_and_storage_guard`). Note: user's removal of legacy `/home/janani/Neuroverse/` also removed `/home/janani/Neuroverse/BraTS2021_Training_Data.tar`; Phase 8 `.npz` inputs are unaffected. See [project_preservation_report.md](file:///home/janani/Projects/Neuroverse/phase8_preflight/project_preservation_report.md). |
| 2 | **Git and Backup Status** | **`WARNING`** | Not a Git repository (`fatal: not a git repository`). No old GitHub remote present. Isolated `phase8` modules protect Phases 1–7 cleanly; clean Git init (excluding `dataset/`, `results/checkpoints/`) + separate external SSD backup recommended with user approval. |
| 3 | **Storage Readiness** | **`PASS`** | Measured via `df -h`: `/dev/nvme0n1p6` (`151 GB`) has **`53 GB` free** (`52.454 GB` via `shutil.disk_usage`, `64%` used). Projected Phase 8 peak (`~6.8–12.5 GB`) leaves **`~40.5–46.2 GB` free** (`>> 10 GB` target and `5.0 GB` guard). See [storage_audit.md](file:///home/janani/Projects/Neuroverse/phase8_preflight/storage_audit.md). |
| 4 | **External Dataset Pipeline Readiness** | **`PASS`** *(real `BraTS-Africa` data **`NOT VERIFIED`** until download)* | Implemented [scripts/preprocess_external_brats.py](file:///home/janani/Projects/Neuroverse/scripts/preprocess_external_brats.py) supporting extracted directory `.nii/.nii.gz`, modality mapping (`t1n->t1, t1c->t1ce, t2w->t2, t2f->flair, seg->seg` + legacy names), quarantine of missing modalities/missing masks/empty masks/geometry mismatches, explicit non-guessed schema validation (`brats2021_legacy` `{0,1,2,4}` vs `brats2023_standard` `{0,1,2,3}`), nonzero z-score, union-FG crop, and SHA-256 manifests. Verified on synthetic data (`test_01..test_03`). |
| 5 | **Dataset Manifest Readiness** | **`PASS`** | Implemented [`Phase8ManifestDataset`](file:///home/janani/Projects/Neuroverse/federated/phase8/manifest_dataset.py) supporting multiple dataset roots (`brats2021` + `brats_africa`), explicit `patient_id, npz_path, dataset, domain, centre, split, label_schema, mask_valid, source_checksum`, `mask_valid` guard, deterministic `PCG64` patch sampling, and backward-compatible `collate_patch_batch`. Verified (`test_04`). |
| 6 | **Federated Implementation Readiness** | **`PASS`** | Implemented isolated [federated/phase8/](file:///home/janani/Projects/Neuroverse/federated/phase8/__init__.py) with `5` independently selectable algorithms (`fedavg`, `fedprox`, `scaffold`, `ddpf_lite`, `ddpf_v2_r1`) configured in separate YAMLs under `configs/phase8/`. |
| 7 | **DDPF-Lite Validation** | **`PASS`** | Implemented [`compute_ddpf_lite_weights`](file:///home/janani/Projects/Neuroverse/federated/phase8/aggregation.py) (`FedAvg × Reliability Gate`) **without** `[0.08, 0.40]` simplex clamping; [`_build_phase8_client_app`](file:///home/janani/Projects/Neuroverse/federated/phase8/runner.py) completely skips MC Dropout and bottleneck hook forward passes when Difficulty & Diversity are off; [`Phase8DDPFStrategy`](file:///home/janani/Projects/Neuroverse/federated/phase8/strategy.py) logs `reliability_score`, `cos_to_median`, `norm_ratio`, `aggregation_weight`. Verified (`test_05`, `test_07`). |
| 8 | **DDPF-Neuro v2 R1 Validation** | **`PASS`** | Implemented [`compute_ddpf_v2_r1_weights`](file:///home/janani/Projects/Neuroverse/federated/phase8/aggregation.py) (`m_k = g(R_k)*p_k*max(eps_floor, 1 + beta_D*(D_k - mean(D)) + beta_Psi*(Psi_k - mean(Psi)))`, configurable `beta=0.15`, bounded simplex `[0.02, 0.70]`), verified finite/nonnegative/sum-to-1, safe missing-diagnostic reversion, unreliable gating, and `run_phase8.py --dry-run` (`exit 0`, `disk_free_gb=52.454`). Verified (`test_06`). |
| 9 | **Six-Client Runner Readiness** | **`PASS`** *(E2E GPU FL run **`NOT VERIFIED`** until `BraTS-Africa` staged)* | [`federated/phase8/runner.py`](file:///home/janani/Projects/Neuroverse/federated/phase8/runner.py) supports `C1..C6` (`C1..C5` BraTS21 + `C6` pooled `BraTS-Africa` preserving `centre`), manifest leakage checks, `Val_macro = 0.5*Val_BraTS21 + 0.5*Val_Africa`, client-matched eligibility guard (`forbids quantity_skew`), and `5.0 GB` storage guard. Real `6`-client Ray GPU training run awaits `BraTS-Africa` staging. Verified (`test_07`, `test_08`). |
| 10 | **Experimental Protocol Freeze Status** | **`PASS`** | [phase8_preflight/experimental_protocol.md](file:///home/janani/Projects/Neuroverse/phase8_preflight/experimental_protocol.md) freezes datasets, pooled `C6` rule, `>= 80` glioma threshold, Track 1/2/3 boundaries, `Val_macro`, `seeds=[42,43,44]`, `2` primary hypotheses (`DDPF-Lite vs FedAvg`, `DDPF-v2-R1 vs DDPF-Lite`), and full SHA-256 checksums. |
| 11 | **Test Results (`task-1065`)** | **`PASS` (`8/8` new Phase 8)** / **`WARNING` (`56/58` historical)** | **`test_phase8.py`: `8/8` PASSED (`0.210 s`)**. Full suite (`tests/`): **`64/66` PASSED**, **`2` errors** in pre-existing legacy tests (`test_reproducible_rerun`, `test_14_deterministic_preprocessing_from_tar`) strictly due to deleted external `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (Phases 1–6 code untouched). |

---

## 12. Remaining Blockers & Unverified External Properties

1. **`BraTS-Africa` Raw Archive Not Yet Staged (`NOT VERIFIED` by design):**
   - Exact count of populated ground-truth masks among `146` subjects (`60` BraTS-2023-train vs `95` gliomas vs `146` series), raw segmentation integer convention (`{0,1,2,3}` vs `{0,1,2,4}`), and per-centre counts in `BraTS-Africa_TCIA_datainfo.xlsx` cannot be verified until Step 0 downloads `1.6 GB` from TCIA.
2. **End-to-End 6-Client GPU Smoke Run (`NOT VERIFIED` until Step 0):**
   - Multi-root Flower Ray simulation on real `BraTS-Africa` NPZ files + `DDPF-Lite` vs `DDPF-v2-R1` execution awaits `BraTS-Africa` staging.
3. **External Raw TAR Dependency in 2 Legacy Unit Tests (`WARNING`):**
   - `test_geometry_audit.py::test_reproducible_rerun` and `test_preprocessing_pilot.py::test_14_deterministic_preprocessing_from_tar` require `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` (deleted outside this workspace). Does **not** affect Phase 8 preprocessed `.npz` training.

---

## 13. Recommended Next Actions (Upon Explicit User Approval)

1. **Step 0 (`BraTS-Africa` Download & Inspection):** Download the official `1.6 GB` TCIA `BraTS-Africa` challenge NIfTI archive + `17 KB` `BraTS-Africa_TCIA_datainfo.xlsx` into `dataset/external/brats_africa/raw/`.
2. **Run Schema-Audit Only (`--audit-only`):** Execute `scripts/preprocess_external_brats.py --audit-only` to inspect observed raw labels, mask presence, geometry, and `(centre, diagnosis)` counts before choosing `--label-schema` and locking `C6 / val_africa / test_africa` manifests.
3. **Run 1-Round `6`-Client GPU Pilot + Domain Shift Audit:** Verify `R_{C6}`, `cos_to_median`, and `Val_macro` behavior before launching the `~5.5 GPU-hour` Track 1–3 matrix (`seeds 42, 43, 44`).
4. **Optional Baseline Git Init (With User Approval):** Initialize a fresh `.git` repository inside `/home/janani/Projects/Neuroverse` with `.gitignore` excluding bulky `.npz`/`.pt`/`.nii.gz` files.
