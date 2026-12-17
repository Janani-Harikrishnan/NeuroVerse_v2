# Phase 8 Step A — Project Preservation and Git Audit Report

**Audit Timestamp:** `2026-12-16T19:52:06+05:30`  
**Verified Current New Project Root:** `/home/janani/Projects/Neuroverse` (`3,428` total files on disk, `37 GB` total size)  
**Historical Old Project Confirmation:** The historical GitHub repository (`old Neuroverse`) is treated strictly as external historical reference. All work occurs exclusively inside `/home/janani/Projects/Neuroverse`; zero cloning, restoring, remote-pushing, or overwriting occurred.

---

## 1. Git Repository & Version-Control Audit

| Check | Measured Output | Finding |
|---|---|---|
| `git rev-parse --is-inside-work-tree` | `fatal: not a git repository (or any of the parent directories): .git` | **Not initialized as a Git repo** |
| `.git` directory inspection | `ls: cannot access '/home/janani/Projects/Neuroverse/.git': No such file or directory` | Zero Git metadata exists locally |
| Git remote configuration | None (`N/A` — no `.git` present) | Does **not** point to old GitHub repo |
| Git LFS configuration | Not configured (no `.git` or `.gitattributes`) | `N/A` |
| Tracked vs. untracked file count | `0` tracked / `3,428` untracked workspace files (`N/A` without `.git`) | All Phases 1–7 files sit untracked on filesystem |

### Safe Git Initialization & Backup Recommendations (Not Yet Executed)
- **Do not initialize or connect to the old GitHub repository** without explicit user approval.
- **Recommended Safe Strategy:**
  1. Create a strict `.gitignore` excluding bulky binary/regenerable folders (`dataset/preprocessed/`, `dataset/raw/`, `dataset/external/`, `results/checkpoints/`, `*.npz`, `*.nii.gz`, `*.pt`, `__pycache__/`, `.pytest_cache/`), keeping lightweight code, `configs/`, `dataset/splits/*.csv`, `dataset/clients/**/*.csv`, `results/tables/`, `results/phase6/tables/`, `phase7_external_validation/`, and `phase8_preflight/` under clean Git tracking in a **brand-new dedicated repository** (`git init`) separate from old Neuroverse.
  2. **Essential Large File Backup Strategy (Separate from Git):** Back up `dataset/preprocessed/` (`16 GB`), `results/checkpoints/` (`11 GB`), and `results/phase6/checkpoints/` (`~11 GB`) directly to external SSD or dedicated cloud archive rather than Git/Git LFS or root-partition `.zip` bundles.
- **Immediate Isolation Safeguard Taken in This Task:** All Phase 8 preparation code, manifests, configs, runners, and tests live strictly inside isolated Phase 8 modules (`scripts/preprocess_external_brats.py`, `federated/phase8/`, `configs/phase8/`, `experiments/phase8/`, `tests/test_phase8.py`, `phase8_preflight/`) with zero modifications to Phase 1–7 source files.

---

## 2. Dataset, Checkpoint, Config, & Deliverable Inventory

### A. Preprocessed Datasets (`dataset/`) — `16 GB` Total
- `dataset/preprocessed/train/`: **`876`** `.npz` files
- `dataset/preprocessed/val/`: **`187`** `.npz` files
- `dataset/preprocessed/test/`: **`188`** `.npz` files
- `dataset/preprocessed/pilot/`: **`10`** `.npz` files
- **Legacy Raw TAR Check (`/home/janani/Neuroverse`):** Confirmed `ls: cannot access '/home/janani/Neuroverse': No such file or directory`. When the user removed the deleted old local copy from `/home/janani/Neuroverse/`, `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` was removed with it. All `1,251` already-preprocessed `.npz` files inside `/home/janani/Projects/Neuroverse/dataset/preprocessed/` remain `100%` intact (`0` impact on Phase 8 training/eval, though `2` legacy TAR-streaming unit tests error on missing external archive).
- `dataset/splits/`:
  - `train_patients.csv` (`sha256: b001c88d769e71f05ae9c9bbdc5190a4d38e4385f88c812934cbf3774b99c1b8`)
  - `val_patients.csv` (`sha256: 46db72c9c2689612f56f8da51eb24334212a3bd34368a106d5c4dcf2718c0e40`)
  - `test_patients.csv` (`sha256: e6fafe49979051b6d11e86403b5c5230ae3fe7b0fe1e5e9df3ce4e102e2470ff`)
- `dataset/clients/`: `iid/`, `quantity_skew/`, `tumour_burden_skew/`, `region_skew/`, `combined_non_iid/` (5 client CSVs each, untouched).

### B. Checkpoints & Results (`results/`) — `22 GB` Total
- `results/checkpoints/` (**`11 GB`**): `centralized/` (`726 MB`: `unet3d_seed42`, `segresnet_seed42`), `federated/` (`7.8 GB`: `11` Phase 4 FL runs), `ddpf/` (`2.5 GB`: `ddpf_neuro_combined_non_iid_pilot_r5_seed42`).
- `results/phase6/` (**`11 GB`**): `checkpoints/` (`52` `best_model.pt` runs), `logs/`, `tables/` (`7` CSVs), `figures/` (`4` PNGs).
- `results/logs/` (`22 MB`), `results/figures/` (`2.6 MB`), `results/tables/` (`156 KB`).

### C. Configurations (`configs/`) — All Untouched
- [configs/preprocessing.yaml](file:///home/janani/Projects/Neuroverse/configs/preprocessing.yaml) (`sha256: c3d5873d...`)
- [configs/centralized/unet3d.yaml](file:///home/janani/Projects/Neuroverse/configs/centralized/unet3d.yaml) & [segresnet.yaml](file:///home/janani/Projects/Neuroverse/configs/centralized/segresnet.yaml)
- [configs/federated/fl_base.yaml](file:///home/janani/Projects/Neuroverse/configs/federated/fl_base.yaml) (`sha256: ace6d397...`)
- [configs/ddpf/ddpf_pilot.yaml](file:///home/janani/Projects/Neuroverse/configs/ddpf/ddpf_pilot.yaml) (`sha256: 3d654097...`)
- [configs/phase6/phase6_base.yaml](file:///home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml) (`sha256: 3d7db269...`)

### D. Existing Phase 1–7 Reports & Pre-Flight Docs Verified
- `research/{RESEARCH_BLUEPRINT,IMPLEMENTATION_PLAN,DATASET_STATUS,ENVIRONMENT_REPORT}.md`
- `dataset/audit/{DATASET_AUDIT_REPORT,PHASE_1B_FINAL_VERIFICATION}.md`, `dataset/audit/geometry/geometry_audit_report.md`
- `dataset/splits/SPLIT_DESIGN_REPORT.md`, `dataset/clients/PHASE_1C_CLIENT_PARTITION_REPORT.md`
- `dataset/preprocessed/{PHASE_2B_PILOT_REPORT,PHASE_2B_FINAL_AUDIT}.md`
- Root reports: `PHASE_2C_FULL_PREPROCESSING_REPORT.md`, `PHASE_3_CENTRALIZED_BASELINES_REPORT.md`, `PHASE_4_FEDERATED_BASELINES_REPORT.md`, `PHASE_4_AUDIT_AND_CORRECTIONS.md`, `PHASE_5_DDPF_NEURO_IMPLEMENTATION_REPORT.md`, `PHASE_6_EXPERIMENTAL_EVALUATION_REPORT.md`
- `phase7_external_validation/` (`7` deliverables intact)
- Prior `phase8_preflight/` audit snapshots (`STORAGE_READINESS_REPORT.md`, `PROJECT_PRESERVATION_REPORT.md`, `EXTERNAL_PIPELINE_READINESS.md`, `FL_IMPLEMENTATION_READINESS.md`, `EXPERIMENTAL_DESIGN_AUDIT.md`, `PHASE_8_READINESS_DECISION.md`) — preserved unmodified.
