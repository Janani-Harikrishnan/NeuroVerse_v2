# NEUROVERSE — DDPF-Neuro

**Title:** Difficulty-Aware and Diversity-Preserving Personalized Federated Learning for Robust Brain Tumor Segmentation Under Heterogeneous Data Distributions

**Project Root:** `/home/janani/Projects/Neuroverse`  
**Status:** Phase 0 Complete (Environment Inspection, Dataset Discovery, Project Scaffolding, Documentation)

---

## 1. Research Overview

**NEUROVERSE** is a clean-slate, modular, research-grade federated learning (FL) project for multimodal 3D brain tumor segmentation on **BraTS 2021** (`T1`, `T1ce`, `T2`, `FLAIR` -> `WT`, `TC`, `ET`).

The proposed framework, **DDPF-Neuro**, investigates eight interconnected pillars:
1. Multimodal brain tumor segmentation (GPU-only training/evaluation).
2. Predictive uncertainty estimation.
3. Client difficulty estimation.
4. Client reliability estimation.
5. Distributional diversity estimation.
6. Diversity-preserving federated aggregation.
7. Personalized federated learning.
8. Robustness under heterogeneous (Non-IID) data distributions.

> **Strict Clean-Slate Policy:** Legacy IID client partitions and previous scripts under `/home/janani/Neuroverse/` are **not** reused, modified, moved, or deleted.

---

## 2. Directory Structure

```text
Neuroverse/
├── README.md
├── research/               # Blueprint, plan, dataset & environment reports
├── dataset/
│   ├── raw/                # Raw NIfTI staging / references (original BraTS 2021)
│   ├── audit/              # Integrity, shape, intensity, label & metadata audits
│   ├── preprocessed/       # Newly preprocessed volumes/patches (separate from legacy)
│   ├── splits/             # Deterministic train/val/global-test split manifests
│   └── clients/            # Newly constructed IID & Non-IID client partitions
├── centralized/            # Centralized upper-bound training & evaluation
├── federated/
│   ├── clients/            # Flower client implementations
│   ├── server/             # Flower server orchestration
│   └── strategies/         # Baseline FL strategies (FedAvg, FedProx, etc.)
├── proposed_method/        # DDPF-Neuro core modules
│   ├── uncertainty/        # Predictive uncertainty estimation
│   ├── difficulty/         # Client/sample difficulty estimation
│   ├── reliability/        # Client reliability scoring
│   ├── diversity/          # Distributional diversity estimation
│   ├── aggregation/        # Diversity-preserving federated aggregation
│   └── personalization/    # Personalized model adaptation / local heads
├── experiments/
│   ├── centralized/
│   ├── federated_baselines/
│   ├── iid/
│   ├── non_iid/
│   ├── ablation/
│   └── robustness/
├── evaluation/             # Unified metrics (Dice, HD95, calibration, fairness)
├── results/
│   ├── checkpoints/
│   ├── logs/
│   ├── figures/
│   └── tables/
├── publication/            # Paper artifacts, plots, LaTeX tables
├── configs/                # YAML experiment configurations
├── scripts/                # Data audit, preprocessing, and launch utilities
└── tests/                  # Unit and integration tests
```

---

## 3. Environment & Hardware Summary

- **OS:** Ubuntu Linux
- **Conda Environment:** `fast_gpu` (`/home/janani/miniconda3/envs/fast_gpu/bin/python`)
- **Compute Policy:** GPU-only (`cuda:0`); CPU fallback is disabled for training/inference.
- **GPU:** NVIDIA GeForce RTX 5060 Laptop GPU (`7.53 GB` PyTorch-reported / `8151 MiB` total VRAM, CUDA `12.8` in PyTorch `2.10.0+cu128`)
- **Installed Core Stack:** Python `3.10.19`, PyTorch `2.10.0+cu128`, MONAI `1.6.0`, Flower `1.30.0`, NumPy `2.2.6`, SciPy `1.15.3`, Pandas `2.3.3`, Scikit-learn `1.7.2`, Matplotlib `3.10.8`, NiBabel `5.4.2`.
- **Missing Dependency:** `tensorboard` is not currently installed in `fast_gpu`.
- **Disk Constraint:** `/` currently has `6.4G` available (`137G / 151G` used). See [DATASET_STATUS.md](research/DATASET_STATUS.md) before extracting raw BraTS archives.

---

## 4. Documentation Index

- [Research Blueprint](research/RESEARCH_BLUEPRINT.md)
- [Implementation Plan](research/IMPLEMENTATION_PLAN.md)
- [Dataset Status](research/DATASET_STATUS.md)
- [Environment Report](research/ENVIRONMENT_REPORT.md)
