# Phase 8 Pre-Flight Audit — Task 6: Final Go/No-Go Readiness Decision

**Audit Timestamp:** `2026-12-16T19:28:52+05:30`  
**Project Root:** `/home/janani/Projects/Neuroverse`  
**Audit Scope:** Strict read-only inspection across storage, Phases 1–7 preservation, external preprocessing pipeline, federated implementation, and Phase 8 experimental design.

---

## 1. Comprehensive Readiness Classification Matrix

| Audit Area | Specific Requirement Checked | Classification | Verified Evidence / Blocking Reason |
|---|---|---|---|
| **Overall Phase 8 Readiness** | Immediate execution of Phase 8 download + experiments right now | **`FAIL` (`NO-GO UNTIL FIXED`)** | Blocked by `< 10–15 GB` free disk, missing external NIfTI / `{0,1,2,3}` / multi-`data_dir` code, unimplemented `DDPF-Lite` fix & `DDPF v2`, and missing Track 2 split/val specs. |
| **1. Storage Readiness** | `>= 10–15 GB` additional storage headroom on `/` (`nvme0n1p6`) | **`FAIL`** | Only **`8.3 GB` free** (`df -h`, `95%` used; Neuroverse = `37 GB`: `dataset=16 GB`, `results=22 GB`). Staging `BraTS-Africa` (`~3.42 GB` raw+NPZ) leaves `~4.9 GB`, violating `runner.py`'s `5.0 GB` safety guard before Phase 8 checkpoints (`~2.5–7.0 GB`). |
| **2. Project Preservation** | Phases 1–6 reports, checkpoints (`1,251` `.npz`, `66` `best_model.pt`), Phase 7 deliverables (`7` files), `configs/` (`6` YAMLs) intact | **`PASS`** | All Phases 1–7 reports, `876/187/188` NPZ volumes, all checkpoints, and all configs verified present and unaltered. |
| **2b. Version Control Safety** | Git status / rollback protection prior to modifying code | **`WARNING`** | Not a Git repository (`fatal: not a git repository`). Modifying shared modules without Git or namespaced Phase 8 modules risks overwriting Phases 1–6 behavior. |
| **3a. External Pipeline — Core Math** | 4-modality ordering `["flair","t1","t1ce","t2"]`, `{0,1,2,4}` mapping, nonzero z-score, union-FG cropping | **`PASS`** | Implemented and verified in `scripts/preprocess_brats.py` and `configs/preprocessing.yaml`. |
| **3b. External Pipeline — `BraTS-Africa` Support** | Directory `.nii.gz` loader (`t1n,t1c,t2w,t2f`), `{0,1,2,3}` schema support, unmasked handling, multi-folder `BraTSNPZDataset` | **`FAIL`** | Currently TAR-only, raises `ValueError` on raw label `3`, expects every row to have a mask, and hardcodes single `data_dir` in `centralized/training/dataset.py:125`. |
| **4a. FL Baselines & Reliability Logging** | `FedAvg`, `FedProx`, `Corrected SCAFFOLD`, `Reliability Gate`, `Ditto`, logging `reliability_score`, `cos_to_median`, `norm_ratio`, `aggregation_weight` | **`PASS` (5-client BraTS)** / **`WARNING` (Strategy vs Baselines)** | All `4` metrics verified logged per round in `DDPFNeuroStrategy` (`strategy.py:173–187`) to `client_round_diagnostics.csv`. Multi-domain `6`-client path blocked by `range(1, 6)` & `train_patients.csv` check in `runner.py:48–58`. |
| **4b. FL Targets (`DDPF-Lite` & `DDPF v2`)** | Exact `FedAvg + Reliability + Ditto` (`DDPF-Lite`) and `Refined DDPF-Neuro v2` (`R1`) | **`FAIL`** | **Bug in `aggregation.py:117`:** `apply_bounds` forces `[0.08, 0.40]` simplex clamping even when only `use_reliability=True` (breaking pure `DDPF-Lite`). **`DDPF v2` (`R1`) is not implemented.** |
| **5a. Experimental Design — Core Isolation** | Patient-level BraTS splits (`876/187/188`), `0` BraTS21 leakage in `BraTS-Africa`, Nigerian 5-centre pooling rationale | **`PASS` (with explicit pooling rule)** | `BraTS-Africa` (`146` total) MUST be pooled as **`1` client `C6`** (`~12–29` patients/centre is too small for `5` independent FL clients). |
| **5b. Experimental Design — Ambiguities & Unstaged Counts** | Exact `BraTS-Africa` mask count (`60` vs `95` vs `146`), raw schema (`3` vs `4`), `Glioma` vs `Other CNS`, Track 2 checkpoint criterion, `test_188` matched counts | **`NOT VERIFIED` / `WARNING`** | Exact mask counts/per-centre counts require staging `BraTS-Africa` (`17 KB` `datainfo.xlsx` + archive); Track 2 macro-validation metric (`0.5*BraTS + 0.5*Africa`) and client-matched `test_188` cluster counts must be formally locked before execution. |

---

## 2. Consolidated Domain-by-Domain Summary

1. **Overall Readiness:** **NO-GO (Conditional)** — Phases 1–7 artifacts are 100% preserved, GPU/Conda environment is healthy, and the scientific roadmap is sound, **but four concrete blockers (`Storage < 10–15 GB`, `External NIfTI/{0,1,2,3}/Multi-Dir Loading`, `DDPF-Lite Simplex Bug & DDPF v2`, and `Track 2 Val/Split Rules`) must be resolved before downloading `BraTS-Africa` or running Phase 8.**
2. **Storage Readiness (`FAIL`):** `8.3 GB` free on `/dev/nvme0n1p6` is below the `10–15 GB` safety target. Attempting to download `1.6 GB`, preprocess `~1.82 GB` NPZ, and write `~2.5–7.0 GB` checkpoints risks mid-run disk exhaustion (`runner.py` rejects `< 5.0 GB`).
3. **Dataset Pipeline Readiness (`FAIL`):** `preprocess_brats.py` cannot read directory NIfTIs, fails on `{0,1,2,3}` raw masks (`ET=3`), and `BraTSNPZDataset` cannot read two split folders simultaneously (`BraTS21` + `BraTS-Africa`).
4. **Federated Implementation Readiness (`FAIL`):** `FedAvg`, `FedProx`, `Corrected SCAFFOLD`, `Reliability Gate` (logging all `4` required fields in `DDPFNeuroStrategy`), and `Ditto` work for `5` BraTS clients; however, `aggregation.py:117` breaks `DDPF-Lite` with unintended `[0.08, 0.40]` weight clamping, `DDPF-Neuro v2` does not exist yet, and `runner.py` / `ddpf_runner.py` / `baselines.py` hardcode `5` single-directory clients.
5. **Experimental Design Readiness (`WARNING` / `NOT VERIFIED`):** Must explicitly lock `BraTS-Africa` as **one pooled client `C6`**, specify domain-balanced checkpoint selection (`0.5 * Val_BraTS21 + 0.5 * Val_Africa`), stratify `Glioma` vs `Other CNS`, and verify exact `BraTS-Africa` mask counts + schema (`{0,1,2,3}` vs `{0,1,2,4}`) in Step 0 before training.

---

## 3. Outstanding Risks & Required Corrections (Action Checklist)

### Mandatory Corrections Prior to Phase 8 Go
1. **Resolve Storage Headroom (`>= 10–15 GB` Free):**
   - Attach/mount secondary storage (or approve user-directed cleanup/archival of bulky redundant files outside active checkpoints — e.g., unpruned Phase 4/5 `latest_server_state.pt` / `last_model.pt` duplicates or non-project files on `/`) **with explicit user approval**, AND enforce lean Phase 8 retention (`best_model.pt` = `50 MB` for baselines, personalized states only on `DDPF-Lite/v2`).
2. **Protect Phases 1–7 Codebase:**
   - Initialize `.git` (excluding `dataset/` and `results/`) OR keep all Phase 8 code strictly under new namespaced modules (`scripts/preprocess_external_brats.py`, `federated/phase8/`, `configs/phase8/`, `experiments/phase8/`) with `0` edits to Phase 1–6 files.
3. **Implement & Unit-Test External Pipeline (`Task 3` Gaps):**
   - Add directory NIfTI loader (`t2f, t1n, t1c, t2w, seg`), `{0,1,2,3}` + `{0,1,2,4}` schema selector, mask-presence validator, and multi-path `BraTSNPZDataset` (`npz_path` column support).
4. **Implement & Unit-Test Phase 8 FL Variants (`Task 4` Gaps):**
   - Fix `DDPF-Lite` in `aggregation.py` (exact `FedAvg * g(R_k^t)` with no `[0.08, 0.40]` clamping; skip bottleneck extraction when Difficulty+Diversity off), implement `Refined DDPF-Neuro v2` (`R1`: `m_k = g(R_k)*p_k*(1 + beta_D*(D_k - D_bar) + beta_Psi*(Psi_k - Psi_bar))`, `[0.02, 0.70]`), add `6`-client (`C1..C6`) + domain-balanced validation + client-matched test evaluation (`test_africa`, `test_188` clusters).
5. **Lock Experimental Design Updates (`Task 5` Gaps):**
   - Pool `BraTS-Africa` into single client `C6` (do not create `5` tiny Nigerian clients), define `val_macro_dice = 0.5 * Val_BraTS21 + 0.5 * Val_Africa`, freeze splits/configs before Track 1 zero-shot evaluation, and inspect `BraTS-Africa_TCIA_datainfo.xlsx` + headers first in Step 0.

---

## 4. Estimated Engineering Time to Become Ready (`[ESTIMATED]`)

| Preparation Step | Estimated Time **`[ESTIMATED]`** |
|---|---:|
| 1. Storage expansion / user-approved cleanup (`>= 10–15 GB` headroom) + Git baseline init | `~0.5 hr` |
| 2. Implement & unit-test `preprocess_external_brats.py` + `npz_path` dataset loader | `~1.0–1.5 hr` |
| 3. Implement & unit-test `DDPF-Lite` fix, `DDPF-Neuro v2`, `6`-client runner & macro-val/client-matched eval | `~1.5–2.0 hr` |
| 4. Stage `BraTS-Africa` (`1.6 GB`), verify masks/labels/`datainfo.xlsx`, finalize Phase 8 YAML & splits | `~0.5–1.0 hr` |
| **Total Time Before Phase 8 Compute Starts** | **`~3.5–5.0 hours`** |
