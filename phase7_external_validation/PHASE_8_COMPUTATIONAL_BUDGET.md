# Phase 8 Computational Budget & Resource Feasibility (Stage E)

**Prepared:** `2026-12-16`  
**Target Workstation:** Ubuntu Linux, `32 GB` system RAM, `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.53 GB` VRAM), `fast_gpu` Conda environment, `/dev/nvme0n1p6` (`151 GB` total, **`7.9 GB` currently free**).  
**Provenance Standard:** All baseline unit measurements come directly from Phase 2C, Phase 3, and Phase 6 logs/disk measurements; Phase 8 totals are explicitly marked **`[ESTIMATED]`**.

---

## 1. Measured Reference Baselines (Neuroverse Phases 2C, 3, and 6)

| Quantity | Measured Value | Exact Evidence Source |
|---|---:|---|
| Phase 2C Preprocessing Throughput | **`3.09 patients/s`** (`404.3 s` for `1,251` scans, `8` CPU workers) | [PHASE_2C_FULL_PREPROCESSING_REPORT.md](file:///home/janani/Projects/Neuroverse/PHASE_2C_FULL_PREPROCESSING_REPORT.md) |
| Compressed `float32` NPZ Mean Size / Patient | **`12.45 MB`** (`5.38–26.99 MB`, `15.203 GB` for `1,251` scans; `~16 GB` dir) | [PHASE_2C_FULL_PREPROCESSING_REPORT.md](file:///home/janani/Projects/Neuroverse/PHASE_2C_FULL_PREPROCESSING_REPORT.md) |
| Inference / Calibration Throughput (`188` patients, `mc=5`) | **`126.8–127.6 s`** (`~0.68 s/patient` for 5 MC passes; `~0.14 s/patient` single SW) | [reliability_calibration.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/reliability_calibration.csv) |
| `10`-Round FL Wall Time (`876` train patients, `5` clients): **`FedAvg` / `FedProx` / `Corr. SCAFFOLD`** | **`680.2–755.2 s`** (`~11.3–12.6 min`, mean `~705 s`, outlier `891.4 s`) | [matched_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_comparisons.csv) |
| `10`-Round FL Wall Time: **`DDPF-Neuro`** (`MC + Pers`) | **`837.0–890.1 s`** (`~14.0–14.8 min`; `MC ~80 s`, `Pers ~9–10 s`) | [matched_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_comparisons.csv) |
| Peak Client GPU VRAM (`96³` patches, `batch=1`, `bfloat16`) | **`0.701–0.797 GB`** (`<= 10.6%` of `7.53 GB` VRAM; MC eval peak `0.840 GB`) | [matched_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_comparisons.csv), [PHASE_5_DDPF_NEURO_IMPLEMENTATION_REPORT.md](file:///home/janani/Projects/Neuroverse/PHASE_5_DDPF_NEURO_IMPLEMENTATION_REPORT.md) |
| Checkpoint Footprint per Run (`5` clients) | **`50 MB`** (`best_model.pt` only) / **`295 MB`** (`best_model.pt` + `5` client states) | Verified `du -sh` on `results/phase6/checkpoints/` |
| Current Free Disk Space (`df -h`) | **`7.9 GB` free** (`results/phase6` = `11 GB`, `dataset/preprocessed` = `16 GB`) | Measured `df -h /home/janani/Projects/Neuroverse` (`2026-12-16`) |

---

## 2. Dataset Storage & Preprocessing Estimates (`BraTS-Africa`)

| Resource Item | Primary Option (`BraTS-Africa` Only) | Secondary Option (`UCSF-PDGM` via External Storage) | Confidence |
|---|---:|---:|---|
| Official Download Size | **`1.6 GB`** *(TCIA Challenge NIfTI + seg)* | **`142 GB`** *(TCIA v5 NIfTI + BVEC)* | **Measured / Documented on TCIA** |
| Preprocessed Compressed `float32` NPZ Size | **`~1.82 GB`** (`146 × 12.45 MB`) **`[ESTIMATED]`** | **`~6.16 GB`** (`495` raw or `~2.45 GB` for `197` filtered) **`[ESTIMATED]`** | Derived from `12.45 MB/patient` |
| Temporary Extraction Buffer during Preprocessing | **`~0.5–1.6 GB`** *(streaming TAR/ZIP or sequential dir read)* **`[ESTIMATED]`** | **`~142 GB`** raw download | Estimated |
| Total Peak Storage Required (Dataset + NPZ) | **`~3.4–4.0 GB`** *(if TAR/ZIP kept alongside NPZ)* **`[ESTIMATED]`** | **`>= 150–200 GB`** | Estimated |
| Preprocessing Wall-Clock Time (`8` CPU workers) | **`~47 s`** (`146 / 3.09`) + **`~30 s`** ZIP/header audit = **`~1.3 min`** **`[ESTIMATED]`** | **`~2.7 min`** (full `495`) | Derived from `3.09 patients/s` |
| Fits Currently Available **`7.9 GB` Free Disk**? | **YES (`~3.4–4.0 GB < 7.9 GB`), tight headroom for Phase 8 checkpoints!** | **NO (Blocked — requires external disk)** | Measured |

### Storage Risk Alert (`7.9 GB` Free Disk Headroom)
Even though `BraTS-Africa` (`~3.4 GB` raw+NPZ) fits on `/dev/nvme0n1p6` (`7.9 GB` free), **`7.9 GB - 3.4 GB = 4.5 GB`** remaining leaves minimal OS/swap safety margin (`~1.5–2 GB` needed for clean Linux operation) plus Phase 8 checkpoints (`~350 MB` per `6`-client personalized run × `20` runs = **`~7.0 GB`**, or **`~1.0 GB`** if keeping `best_model.pt` only for baselines + selective client checkpoints!).
- **Required Phase 8 Pre-Flight Storage Action (Non-Destructive Recommendation):**
  1. Either free **`>= 10–15 GB`** on `/dev/nvme0n1p6` *only after* verifying/archiving redundant pre-existing files outside Neuroverse or compressing/moving bulky non-active checkpoints to external media (never silently deleting Phases 1–6!), **OR** attach an external USB SSD / secondary drive for `BraTS-Africa` raw archive + Phase 8 checkpoints, **OR** enable lean Phase 8 checkpoint retention (`~50 MB/run` global + personalized only for `C6` & final `DDPF-Lite/v2` runs -> **`~2.5 GB` total checkpoints**!).

---

## 3. Training, Inference, & Checkpoint Budget for Phase 8 Protocol

Every `6`-client run (`876` BraTS2021 train + `~87` `train_africa` ≈ **`~963` train patients**, `+10%` training steps over Phase 6's `876` patients) running sequentially on the `RTX 5060` (`ray_client_gpus = 1.0`, zero parallel multi-client GPU contention):

| Phase 8 Track | Runs Breakdown | Seeds | Est. Time / Run **`[EST.]`** | Est. Total Runtime **`[EST.]`** | Est. Checkpoint Disk **`[EST.]`** |
|---|---|---:|---:|---:|---:|
| **Step 0: Stage & Preprocess `BraTS-Africa`** | Audit `146` NIfTIs, verify masks/labels, convert NPZ | 1 | `~2 min` | **`~0.05 hr`** | `~1.8 GB` NPZ + `1.6 GB` raw |
| **Track 1: Zero-Shot External Eval (`BraTS21 -> Africa`)** | Eval `12` existing frozen Phase 3 & Phase 6 checkpoints (`146` scans; `4` w/ MC calibration) | N/A (`0` train) | `~0.5–1.7 min` | **`~0.25 hr`** | `~0.1 GB` predictions/CSVs |
| **Track 2: `6`-Client Real+Synthetic FL (`10` Rnds)** | `5` primary algos (`FedAvg, FedProx, Corr-SCAFFOLD, DDPF-Lite, DDPF-v2`) × `3` seeds (`15` runs) + `Original DDPF-Neuro` (`1` run) + `2` Robustness fault checks (`DDPF-Lite`, `FedAvg`, `seed=42`) | `42,43,44` (`3`) + `1` | `~13.0 min` (baselines/Lite) / `~16.2 min` (`v2`) | **`~4.2 hr`** (`18` runs) | `~3.8 GB` (`~50–345 MB`/run lean) |
| **Track 3: Client-Matched Personalization & Local Baselines** | `6` Pure-Local-Only `10`-ep baselines (`C1..C6`, `seed=42`) + `FedAvg+R` & `DDPF-Lite` controls (`2` runs) + client-matched test inference sweeps | `42` (`1`) | `~2–13 min` | **`~0.9 hr`** | `~0.6 GB` |
| **Track 4: Statistical Analysis & Publication Plots** | CPU patient-level Wilcoxon + Holm + plots | N/A | `~2 min` | **`~0.05 hr`** | `< 0.05 GB` |
| **TOTAL PHASE 8 MATRIX** | **`26` training/FL runs + `12` zero-shot evals + preprocessing** | **`3` primary + `1` exp.** | — | **`~5.5 GPU hours`** | **`~7.9 GB` raw+NPZ+ckpts (`~4.5 GB` if raw archived after NPZ)** |

---

## 4. Hardware Safety Compliance (VRAM, RAM, Concurrency)

1. **GPU Memory (`7.53 GB` Limit):** Verified peak client VRAM under `UNet3D(dropout=0.1)` + `bfloat16` AMP + `patch_size=96³` is **`0.701–0.797 GB`** during training and **`0.840 GB`** during `sw_batch_size=4` MC inference (`< 12%` of VRAM).
2. **No Concurrent Multi-Client GPU Execution:** Keep `federated.ray_client_gpus = 1.0` (`[configs/phase6/phase6_base.yaml](file:///home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml)`) so Ray serializes all `6` FL clients onto the single GPU safely without CUDA OOM or CPU-fallback distortion.
3. **System RAM (`32 GB`):** Patient NPZ sizes average `12.45 MB` (`max 26.99 MB`); loading single patients sequentially with `num_workers <= 4` and explicit `gc.collect()` keeps peak RAM well under `8 GB`.
4. **Sequential Execution Priority:** If total runtime (`~5.5 hrs`) needs splitting across sessions, existing Phase 6 checkpoint/resume infrastructure cleanly splits into: `Session 1 (2.5 hrs): Step 0 + Track 1 + Track 2 seed=42`, `Session 2 (3.0 hrs): Track 2 seeds 43,44 + Track 3 + Analysis`.
