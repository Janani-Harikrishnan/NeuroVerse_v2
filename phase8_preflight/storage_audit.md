# Phase 8 Step B — Storage Safety Audit

**Verification Timestamp:** `2026-12-16T19:52:06+05:30`  
**Project Root:** `/home/janani/Projects/Neuroverse`  
**Safety Policy:** Maintain at least `10 GB` free after planned preparation/execution wherever possible; preserve existing `5 GB` pre-flight disk guard; do not delete or move datasets; do not create large ZIP backups on `/`.

---

## 1. Verified Filesystem & Mount State (`df -h`, `lsblk`, `du -sh`)

| Mount / Device | Size | Used | Available | Use % | Notes |
|---|---:|---:|---:|---:|---|
| `/dev/nvme0n1p6` (`/`, `ext4`) | `151 GB` (`153.9G`) | `91 GB` | **`53 GB`** (`52.5G` `lsblk`) | `64%` (`60%` `lsblk`) | **Verified exact match** — `~44.7 GB` headroom freed outside Neuroverse since prior `8.3 GB` snapshot |
| `/dev/nvme0n1p1` (`/boot/efi`, `vfat`) | `96 MB` | `51 MB` | `46 MB` | `53%` | System EFI partition |
| `nvme0n1p3` (`ntfs`) | `298.9 GB` | — | — | — | Unmounted local partition (not mounted under `/home/janani`) |
| `nvme0n1p5` (`ntfs`) | `500 GB` | — | — | — | Unmounted local partition |
| External drives mounted (`/media`, `/mnt`) | None | — | — | — | No external drive currently attached/mounted |

---

## 2. Current Neuroverse Storage Footprint (`du -sh`)

| Directory | Measured Size | Contents |
|---|---:|---|
| **`/home/janani/Projects/Neuroverse`** (Total) | **`37 GB`** | Complete active workspace |
| `dataset/` | **`16 GB`** | `preprocessed/` (`16 GB`: `876` train + `187` val + `188` test + `10` pilot `.npz`), `audit/` (`4.3 MB`), `clients/` (`1.9 MB`), `splits/` (`464 KB`), `raw/` (`4.0 KB`) |
| `results/` | **`22 GB`** | `phase6/` (`11 GB`, `52` checkpoints + logs + tables + figures), `checkpoints/` (`11 GB`: `federated=7.8 GB`, `ddpf=2.5 GB`, `centralized=726 MB`), `logs/` (`22 MB`), `figures/` (`2.6 MB`), `tables/` (`156 KB`) |
| Code, configs, docs (`federated/`, `scripts/`, `phase7_external_validation/`, `phase8_preflight/`, `configs/`, `tests/`, `centralized/`) | `< 2 MB` | Lightweight source, configs, and Markdown/CSV artifacts |

---

## 3. Estimated Phase 8 Storage Budget vs. Verified `53 GB` Available

| Phase 8 Component | Basis | Estimated Size **`[ESTIMATED]`** |
|---|---|---:|
| `BraTS-Africa` raw challenge archive (TCIA) | Official TCIA package (`146` subjects, `730` series) | `1.60 GB` |
| Temporary decompression / staging buffer | Archive unpack + atomic NPZ conversion | `~1.60 GB` *(peak during extract)* |
| Preprocessed `BraTS-Africa` `.npz` files (`<= 146`) | Measured Phase 2C mean `12.45 MB/patient` | `~1.82 GB` |
| Phase 8 checkpoints (`~26` training/FL runs) | Measured `50 MB` (`best_model.pt`) / `~345 MB` (`6`-client personalized dir) | `~2.5–7.0 GB` *(lean vs full)* |
| Phase 8 logs, per-patient CSVs, calibration tables & plots | Measured Phase 6 logs+tables+figures footprint | `~0.25–0.50 GB` |
| **Total Estimated Phase 8 Peak Footprint** | Data + Staging Buffer + Full Checkpoints + Results | **`~6.8–12.5 GB`** *(peak while raw+extract coexist)* |
| **Projected Remaining Free Disk After Phase 8** | `53.0 GB - (6.8..12.5 GB)` | **`~40.5–46.2 GB` free** |

---

## 4. Storage Safety Verdict

- **`10 GB` Post-Execution Headroom Target:** **`PASS`** (`~40.5–46.2 GB` free projected, `4×` above `10 GB`).
- **`5 GB` Runner Safety Guard (`min_free_gb=5.0`):** **`PASS`** (`~40.5+ GB >> 5.0 GB`).
- **Recommendation:** While `/` now comfortably accommodates `BraTS-Africa` (`~1.6 GB` raw + `~1.8 GB` NPZ) + Phase 8 checkpoints (`<= 7 GB`), keep lean Phase 8 checkpoint pruning (`prune_scratch_after=True`) enabled and still avoid storing large multi-GB ZIP backups on `/`. Should future optional work ever target `UCSF-PDGM` (`142 GB`), an external SSD or separate partition remains mandatory.
