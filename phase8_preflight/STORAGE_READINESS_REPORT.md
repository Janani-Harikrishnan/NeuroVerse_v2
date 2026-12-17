# Phase 8 Pre-Flight Audit — Task 1: Storage Readiness Report

**Audit Timestamp:** `2026-12-16T19:28:52+05:30`  
**Project Root:** `/home/janani/Projects/Neuroverse`  
**Target Prerequisite:** Confirm whether at least `10–15 GB` of additional storage headroom is available before Phase 8 (`BraTS-Africa` staging, preprocessing, and checkpointing) without deleting or moving existing files.

---

## 1. Current Disk & Project Storage Measurements (`df -h`, `du -sh`, `find`)

| Item / Path | Measured Size | Status / Notes |
|---|---:|---|
| Filesystem `/dev/nvme0n1p6` (`/`) | `151 GB` total / `135 GB` used / **`8.3 GB` free** (`95%` used) | `lsblk` shows `153.9G ext4`, `8.2G FSAVAIL` |
| Other local NVMe partitions (`lsblk`) | `nvme0n1p3` (`298.9G ntfs`), `nvme0n1p5` (`500G ntfs`) | Unmounted NTFS partitions; not currently mounted for Linux workspace |
| Total `/home/janani/Projects/Neuroverse` | **`37 GB`** | Complete active research workspace |
| `dataset/` total | **`16 GB`** | Breakdown below |
| — `dataset/preprocessed/` | `16 GB` | `1,251` compressed `float32` `.npz` files (`876` train, `187` val, `188` test) |
| — `dataset/audit/` | `4.3 MB` | Phase 1A/1B/2A audit outputs |
| — `dataset/clients/` | `1.9 MB` | Phase 1C client manifests |
| — `dataset/splits/` & `dataset/raw/` | `464 KB` / `4.0 KB` | Manifests only (raw TAR untouched outside project root) |
| `results/` total | **`22 GB`** | Breakdown below |
| — `results/checkpoints/` (Phases 3–5) | **`11 GB`** | `federated/`: `7.8 GB`, `ddpf/`: `2.5 GB`, `centralized/`: `726 MB` |
| — `results/phase6/` (Phase 6 checkpoints + logs + tables + figs) | **`11 GB`** | `52` experimental runs + `4` calibration runs |
| — `results/logs/`, `figures/`, `tables/` (Phases 3–5) | `22 MB` / `2.6 MB` / `156 KB` | Logs, curves, CSV tables |
| `phase7_external_validation/` | `80 KB` | `7` Phase 7 deliverables |
| `federated/`, `scripts/`, `tests/`, `centralized/` | `672 KB` / `220 KB` / `156 KB` / `132 KB` | Codebase & test suite |

### Largest Existing Files in Project (Top Observed)
- `results/checkpoints/ddpf/ddpf_neuro_combined_non_iid_pilot_r5_seed42/latest_server_state.pt`: **`294.66 MB`** *(unpruned Phase 5 transient state)*
- `results/checkpoints/centralized/segresnet_seed42/{best_model,last_model}.pt`: **`215.10 MB`** each (`430.2 MB` pair)
- `results/checkpoints/centralized/unet3d_seed42/{best_model,last_model}.pt`: **`147.40 MB`** each (`294.8 MB` pair)
- `results/checkpoints/federated/scaffold_{iid,combined_non_iid}_seed42/latest_server_state.pt`: **`98.25 MB`** each *(unpruned Phase 4 transient states)*
- `results/checkpoints/federated/fedbn_*/*/*.pt`: **`49.18 MB`** per client state across `client_states/` and `best_client_states/`

---

## 2. Estimated Phase 8 Storage Requirements

| Phase 8 Component | Measured Basis | Estimated Size **`[ESTIMATED]`** | Notes |
|---|---|---:|---|
| `BraTS-Africa` raw challenge archive (TCIA) | Official TCIA (`1.6 GB`, `146` subjects, `730` series) | **`1.60 GB`** *(documented)* | NIfTI `.nii.gz` + `17 KB` `datainfo.xlsx` |
| `BraTS-Africa` preprocessed `.npz` (`146` patients) | Phase 2C mean `12.45 MB/patient` | **`~1.82 GB`** | Peak `~3.42 GB` while raw + NPZ coexist |
| Temporary decompression / preprocessing buffer | Streaming/per-patient temp + atomic write | **`~0.50–1.60 GB`** | Peak `+1.60 GB` if archive unzipped alongside raw zip |
| Phase 8 checkpoints (Lean policy vs Full `6`-client states) | Measured `50 MB` (`best_model.pt`) / `295 MB` (`5`-client run) -> `~345 MB` (`6`-client personalized run) | **`~2.5–3.8 GB`** *(lean)* / **`~7.0 GB`** *(full)* | `~26` training/FL runs |
| Phase 8 logs, CSV tables, calibration outputs, figures | Phase 6 logs+tables+figures telemetry | **`~0.20–0.40 GB`** | Per-patient CSVs & PNG plots |
| **Total Additional Disk Needed During Phase 8** | Combined peak footprint | **`~6.6–8.8 GB`** *(lean + archive kept)* / **`~9.8–11.8 GB`** *(unpruned)* | Excludes Linux OS safety buffer (`>= 2 GB`) |

---

## 3. Target Headroom Verdict (`10–15 GB` Prerequisite)

- **Requirement:** `>= 10–15 GB` free storage headroom on `/dev/nvme0n1p6`.
- **Observed Free Space:** **`8.3 GB`** (`~1.7–6.7 GB` **short** of the `10–15 GB` threshold).
- **Operational Risk:** Staging `BraTS-Africa` raw + NPZ (`~3.42 GB`) immediately drops free space to **`~4.9 GB`**. Notice that `federated/simulation/runner.py` line `28` defaults to `min_free_gb = 5.0`, meaning baseline FL safety checks would **immediately fail** or run dangerously close to disk exhaustion (`> 97%` root filesystem usage) once Phase 8 checkpoints accumulate.
- **Storage Verdict:** **`FAIL`** *(Insufficient `10–15 GB` free headroom on `/` prior to external storage mount or user-approved cleanup outside/selective archival of redundant pre-existing transient files).*
