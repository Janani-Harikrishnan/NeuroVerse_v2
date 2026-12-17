# Research Blueprint: DDPF-Neuro

**Title:** Difficulty-Aware and Diversity-Preserving Personalized Federated Learning for Robust Brain Tumor Segmentation Under Heterogeneous Data Distributions  
**Framework Name:** `DDPF-Neuro`  
**Primary Dataset:** BraTS 2021 (Multimodal 3D MRI: `T1`, `T1ce`, `T2`, `FLAIR`; Targets: `WT`, `TC`, `ET`)

---

## 1. Problem Statement & Motivation

Federated Learning (FL) enables collaborative training of 3D brain tumor segmentation models across clinical sites without centralizing sensitive patient MRI scans. However, real-world multi-institutional neuroimaging exhibits severe **statistical and clinical heterogeneity (Non-IID)**:
- **Acquisition & scanner shift:** Intensity distribution differences across MRI protocols/scanners.
- **Tumor morphology & class imbalance:** Varying proportions of Whole Tumor (WT), Tumor Core (TC), and Enhancing Tumor (ET), including missing or small ET subregions.
- **Client sample size & quality skew:** Unequal patient counts, noisy annotations, or hard clinical cases.

Standard aggregation (e.g., FedAvg) weights clients solely by sample count, which:
1. Overfits dominant or easy-distribution clients while starving rare/diverse clients.
2. Amplifies unreliable or high-uncertainty client updates under severe heterogeneity.
3. Lacks mechanisms to balance global knowledge sharing with site-specific personalization.

---

## 2. Core Research Pillars of DDPF-Neuro

### 2.1 Multimodal Brain Tumor Segmentation
- **Input:** 4-channel 3D volumetric MRI (`[T1, T1ce, T2, FLAIR]`).
- **Output Regions:**
  - **Whole Tumor (WT):** Labels `1 ∪ 2 ∪ 4` (BraTS convention; verified during dataset audit).
  - **Tumor Core (TC):** Labels `1 ∪ 4`.
  - **Enhancing Tumor (ET):** Label `4`.
- **Hardware Constraint:** Must fit comfortably within **~7.53 GB VRAM** (RTX 5060 Laptop GPU) using mixed precision (`AMP`), patch-based 3D sliding-window inference, and gradient accumulation where needed.

### 2.2 Predictive Uncertainty Estimation (`proposed_method/uncertainty/`)
- Estimate voxel-level and case-level epistemic/aleatoric uncertainty (e.g., Monte Carlo Dropout, Deep Ensembles / Evidential heads, or predictive entropy / mutual information) without violating the 8 GB VRAM budget.
- Produce calibrated uncertainty maps and scalar client/sample uncertainty summaries.

### 2.3 Client Difficulty Estimation (`proposed_method/difficulty/`)
- Quantify local segmentation difficulty per client and per round using task-grounded signals (e.g., boundary/subregion loss dynamics, ET sparsity, predictive uncertainty statistics, gradient norm / convergence lag).
- Distinguish *genuinely hard clinical cases* from *corrupted/unreliable updates*.

### 2.4 Client Reliability Estimation (`proposed_method/reliability/`)
- Evaluate trustworthiness and consistency of each client's local update using validation consistency, uncertainty-error alignment, update norm stability, and cross-round coherence.
- Down-weight unstable, noisy, or degraded updates during global aggregation.

### 2.5 Distributional Diversity Estimation (`proposed_method/diversity/`)
- Measure inter-client distributional and feature/gradient diversity (e.g., latent representation statistics, modality intensity profiles, tumor subregion composition, or gradient subspace similarity) in a privacy-preserving manner (summary statistics / update geometry, no raw image sharing).

### 2.6 Diversity-Preserving Federated Aggregation (`proposed_method/aggregation/`)
- Combine **difficulty awareness**, **reliability**, and **distributional diversity** into server aggregation weights so that:
  - Reliable hard/minority clients are preserved rather than drowned out by large easy clients.
  - Redundant clients do not monopolize the global update direction.
  - Unreliable or noisy clients are attenuated.

### 2.7 Personalized Federated Learning (`proposed_method/personalization/`)
- Enable client-specific adaptation (e.g., personalized normalization/decoder/head layers, local fine-tuning with proximal regularization, or representation-level personalization) so each site benefits from global generalization while optimizing for local distribution shifts.

### 2.8 Robustness Under Heterogeneous Data Distributions (`experiments/non_iid/`, `experiments/robustness/`)
- Construct controlled **IID** and **Non-IID** BraTS 2021 client partitions from scratch (never reusing legacy `IID_Clients`):
  - **Quantity skew:** Dirichlet or power-law client sizes.
  - **Tumor-burden / subregion skew:** Varying ET/TC volume ratios across clients.
  - **Intensity / domain shift:** Scanner-style contrast, bias-field, noise, or simulated missing/degraded modality perturbations.
  - **Client corruption / noise stress tests:** Label noise or noisy client updates for robustness benchmarking.

---

## 3. Experimental Matrix & Evaluation Protocol

### Baselines & Comparisons
- **Centralized Upper Bound:** Single-site pooled training on the full training split.
- **Local-Only Models:** Per-client isolated training (no federation).
- **Federated Baselines:** FedAvg, FedProx, FedBN / Personalized FL baseline (implemented via Flower).
- **Proposed Method:** `DDPF-Neuro` (full) + systematic **ablation studies** removing uncertainty, difficulty, reliability, diversity, or personalization individually.

### Evaluation Metrics (`evaluation/`)
- **Segmentation Accuracy:** Dice Similarity Coefficient (DSC) and 95th-percentile Hausdorff Distance (HD95) for `WT`, `TC`, `ET`, and mean.
- **Fairness & Worst-Client Performance:** Client-wise standard deviation, worst-client Dice, and bottom-decile case Dice.
- **Uncertainty Calibration:** Expected Calibration Error (ECE), Brier Score, Uncertainty-Error Correlation.
- **Communication & Compute Efficiency:** Rounds to target Dice, GPU memory footprint, wall-clock time per round.

---

## 4. Reproducibility & Engineering Standards

- Fixed random seeds across Python, NumPy, PyTorch, and MONAI transforms.
- Explicit patient-level split manifests (`dataset/splits/`) ensuring zero patient leakage across train/val/test and across FL clients.
- Declarative YAML configs (`configs/`) and full artifact logging (`results/logs/`, `results/checkpoints/`, `results/tables/`, `results/figures/`).
- GPU-only execution enforced across all training and evaluation entrypoints.
