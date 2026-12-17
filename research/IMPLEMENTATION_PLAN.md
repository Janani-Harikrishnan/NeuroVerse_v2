# Implementation Plan: NEUROVERSE (DDPF-Neuro)

This plan outlines the phased execution of **DDPF-Neuro** from clean data staging to publication-ready experiments.  
**Current Phase:** Phase 0 Completed — awaiting user approval before Phase 1.

---

## Phase 0: Discovery, Scaffolding & Documentation (Completed)
- [x] Inspect `fast_gpu` conda environment, CUDA/GPU specs, and missing dependencies (`tensorboard`).
- [x] Search system for original BraTS 2021 data and inspect `/home/janani/Downloads/archive.zip` without extracting/modifying.
- [x] Verify legacy `/home/janani/Neuroverse/` remains untouched.
- [x] Create full modular directory structure under `/home/janani/Projects/Neuroverse/`.
- [x] Author initial `README.md` and `research/*.md` documentation.

---

## Phase 1: Environment & Raw Dataset Readiness (Next — Requires User Approval)
1. **Dependency Decision:**
   - Ask user approval to install `tensorboard` inside `fast_gpu` (and optionally reconcile `numpy` conda/pip metadata if needed, though `numpy 2.2.6` works).
2. **Disk Space Resolution (Critical):**
   - `/` currently has only `6.4 GB` free; `BraTS2021_Training_Data.tar` is `13 GB` (`13,396,408,320` bytes).
   - Options to discuss with user:
     - Free up disk space (at least `25–30 GB` recommended for raw extraction + new preprocessed cache + checkpoints), **or**
     - Use streaming tar-to-preprocessed extraction (extract one patient at a time or in small batches to `dataset/raw/` or directly preprocess into `dataset/preprocessed/` and remove temporary extracted `.nii.gz`), **or**
     - Stage onto external storage if available.
3. **Raw Dataset Audit (`dataset/audit/`, `scripts/`):**
   - Verify all 1,251 patient directories and check whether `BraTS2021_00495.tar` / `BraTS2021_00621.tar` differ from the versions inside `BraTS2021_Training_Data.tar`.
   - Record volume shapes, voxel spacing, affine orientation, intensity ranges, zero-slice ratios, and segmentation label distributions (`0, 1, 2, 4` -> `WT, TC, ET`).

---

## Phase 2: Clean Preprocessing & Partitioning (`dataset/preprocessed/`, `dataset/splits/`, `dataset/clients/`)
1. Design a reproducible MONAI-based 3D preprocessing pipeline (orientation standardization, foreground cropping, per-modality z-score normalization on non-zero brain mask, label mapping).
2. Generate deterministic patient-level Global Train / Val / Test splits (`dataset/splits/`) with zero leakage.
3. Construct fresh **IID** and **Non-IID** client partitions (`dataset/clients/`) across multiple heterogeneity regimes:
   - Quantity skew
   - Tumor subregion / ET-ratio skew
   - Simulated site/scanner intensity & modality degradation skew
4. Write unit tests in `tests/` verifying zero patient overlap and split invariants.

---

## Phase 3: Centralized Baseline & GPU Budget Calibration (`centralized/`, `evaluation/`)
1. Implement GPU-only 3D segmentation backbone (e.g., 3D UNet / SegResNet / DynUNet / SwinUNETR candidate benchmarked for `7.53 GB` VRAM).
2. Benchmark patch size, batch size, AMP (`fp16`/`bf16`), and gradient accumulation on RTX 5060 Laptop GPU.
3. Train centralized upper bound (`experiments/centralized/`) and validate evaluation metrics (`Dice`, `HD95` for `WT`, `TC`, `ET`).

---

## Phase 4: Federated Baselines (`federated/`, `experiments/federated_baselines/`)
1. Implement Flower (`1.30.0`) GPU client & server simulation infrastructure.
2. Implement and benchmark standard FL baselines on both IID and Non-IID splits:
   - Local-only per-client training
   - FedAvg
   - FedProx
   - Personalized FL baseline (e.g., FedBN / local head)

---

## Phase 5: Proposed Framework — DDPF-Neuro (`proposed_method/`)
1. Implement `proposed_method/uncertainty/` (MC-Dropout / evidential / entropy estimation).
2. Implement `proposed_method/difficulty/` (difficulty scoring from loss, ET/TC hardness, uncertainty).
3. Implement `proposed_method/reliability/` (client update reliability & calibration checks).
4. Implement `proposed_method/diversity/` (privacy-preserving inter-client diversity estimation).
5. Implement `proposed_method/aggregation/` (difficulty-aware, reliability-gated, diversity-preserving aggregation).
6. Implement `proposed_method/personalization/` (site-adaptive personalization layers/updates).
7. Add unit tests for every module in `tests/`.

---

## Phase 6: Comprehensive Experiments, Ablations & Publication (`experiments/`, `results/`, `publication/`)
1. Run full IID and Non-IID benchmark comparisons (`experiments/iid/`, `experiments/non_iid/`).
2. Run component-wise ablation studies (`experiments/ablation/`).
3. Run robustness stress tests (domain shift, noisy clients, missing/degraded modalities) (`experiments/robustness/`).
4. Generate publication tables (`results/tables/`), high-DPI figures (`results/figures/`), and manuscript materials (`publication/`).
