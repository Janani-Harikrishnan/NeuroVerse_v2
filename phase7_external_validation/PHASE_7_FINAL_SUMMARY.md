# Phase 7 Final Summary: External Dataset Feasibility & Methodological Refinement

**Investigation Timestamp:** `2026-12-16T14:50:12+05:30`  
**Phase Status:** **COMPLETE — STOP BEFORE DOWNLOADS OR PHASE 8 TRAINING**  
**Preservation Check:** Phases 1–6 untouched; `0` external datasets downloaded; `0` training runs executed; `0` packages installed/upgraded.

---

## 1. What Was Investigated & Verified

1. **Full Project & Phase 1–6 Verification:** Audited directory structure, `df -h` storage (`7.9 GB` free on `/dev/nvme0n1p6`), `scripts/preprocess_brats.py`, `federated/ddpf/{difficulty, reliability, diversity, aggregation}.py`, `federated/phase6/{baselines, ddpf_runner, stats}.py`, `configs/phase6/phase6_base.yaml`, checkpoint sizes (`50 MB` global, `295 MB` full 5-client dir), and Phase 3/4Audit/5/6 CSVs and reports.
2. **Official External Dataset Audit (TCIA, *Scientific Data*, *Radiology: AI*, Figshare, XNAT):** Investigated `BraTS-Africa`, `UCSF-PDGM` (`v5`), `UPenn-GBM` (`v2`), `BraTS-TCGA-GBM`, `BraTS-TCGA-LGG`, `LUMIERE`, `EGD`, `Burdenko-GBM-Progression`, and `BraTS-PEDs` with direct live retrieval of official TCIA collection/analysis pages.
3. **BraTS 2021 Crosswalk Leakage Audit:** Verified directly via TCIA's `RSNA-ASNR-MICCAI-BRATS-2021` page that `UCSF-PDGM` shares **`298` subjects** with BraTS 2021, `UPenn-GBM` shares **`447` subjects** (out of `630` total / `147` manual), and `BraTS-TCGA-GBM/LGG` form legacy subsets subsumed into BraTS 2021 — whereas **`BraTS-Africa` (`146` subjects)** has **`0` overlap with BraTS 2021**.

---

## 2. Best External Dataset Candidate & Unknowns Remaining

- **Strongest Candidate:** **`BraTS-Africa`** ([TCIA](https://www.cancerimagingarchive.net/collection/brats-africa/), `DOI: 10.7937/v8h6-8x67`, `CC BY 4.0`, `146` patients across `5` Nigerian `1.5T` centers, `1.6 GB` preprocessed `240×240×155 @ 1 mm³` SRI24 NIfTI, `0` BraTS 2021 overlap).
  - *Why strongest:* Genuine `3T -> 1.5T` scanner/population domain shift, `4` exact MRI modalities (`T1, T1ce, T2, FLAIR`), expert `ITK-SNAP`-reviewed segmentations, and the **only** official TCIA NIfTI archive small enough (`1.6 GB`) to fit inside the machine's current `7.9 GB` free disk space (`UCSF-PDGM` = `142 GB`, `UPenn-GBM` = `69 GB`, `BraTS-PEDs` = `32.7 GB`).
- **Remaining Unknowns (Must Be Verified Upon Phase 8 Step 0 Staging, Without Guessing):**
  1. Exact count of non-empty ground-truth masks in TCIA `BraTS-Africa`'s `730`-series (`146`-subject) public download (`60` challenge-train vs `95` diffuse gliomas vs all `146` implied by `730 / 146 = 5` series).
  2. Exact raw segmentation integer set (`{0,1,2,3}` BraTS 2023+ schema vs legacy `{0,1,2,4}`).
  3. Exact breakdown of the `95` adult diffuse gliomas vs `51` other CNS neoplasms inside `BraTS-Africa_TCIA_datainfo.xlsx` (`17 KB`).

---

## 3. Recommended Methodological Refinement

**Do NOT retain static `Full DDPF-Neuro` (`alpha_D=0.25, alpha_Psi=0.20`, `w in [0.08, 0.40]`) unchanged.** Phase 6 proved this static weight redirection loses clean global Dice to `FedAvg` (`0.8161 vs 0.8199`) and to `FedAvg + Ditto` (`0.8064 vs 0.8180`) on quantity-skewed cohorts.
- **Recommended Primary Candidate:** **`DDPF-Lite` (`FedAvg + Reliability Gate + Ditto Personalization`)** — preserves exact clean `p_k = n_k/N` weighting, adds `0`-byte corruption gating (`+0.04–0.05` Dice resilience in Stage 4), eliminates `~80 s` MC Dropout training overhead, and captures Ditto personalization gains (`+0.0231` client mean / `+0.0463` worst-client over pre-agg).
- **Refined Hypothesis (`DDPF-Neuro v2` / R1):** Test mean-centered bounded uplift $p_k(1 + \beta_D(D_k - \bar{D}) + \beta_\Psi(\Psi_k - \bar{\Psi}))$ ($\beta = 0.15$, `w in [0.02, 0.70]`) head-to-head against `DDPF-Lite` under **real multi-domain FL (`BraTS 2021 + BraTS-Africa`)** and **client-matched test evaluation**. Retain Components A & C in final publications **only if** `v2` demonstrably outperforms `DDPF-Lite` on real cross-site evaluation.

---

## 4. Phase 8 Prerequisites, Workload & Risks

- **Prerequisites Before Phase 8 Launch:**
  1. **Disk Space Management (`Critical`):** Current free disk is **`7.9 GB`**. `BraTS-Africa` raw + NPZ consumes **`~3.4 GB`**, leaving insufficient margin (`4.5 GB`) for a full `26`-run checkpoint suite (`~7.0 GB` unpruned, `~2.5 GB` with `best_model.pt`-only retention on baselines). Free `>= 10–15 GB` outside Neuroverse or attach external storage before launching Phase 8, OR enforce strict `best_model.pt`-only checkpoint pruning for baselines.
  2. **Schema-Safe External Preprocessor:** Support `{0,1,2,3}` vs `{0,1,2,4}` explicitly in NIfTI preprocessing so `ET` is never mis-mapped.
  3. **Client-Matched Test Builder:** Implement deterministic post-training test splits (`test_africa` + client-matched `test_188` sub-cohorts).
- **Estimated Phase 8 Workload (Derived from Phase 2C/3/6 Telemetry):**
  - `26` training/FL runs (`5` primary algos × `3` seeds + `1` `Original DDPF` control + `2` robustness + `6` local baselines + `2` ablations) + `12` zero-shot test evaluations: **`~5.5 GPU hours`** sequentially on the `RTX 5060` (`0.70–0.84 GB` VRAM, zero GPU contention).
- **Major Risks:** (i) Free disk exhaustion mid-run (`7.9 GB` ceiling); (ii) `BraTS-Africa` non-glioma (`51/146`) heterogeneity depressing naive aggregate Dice unless stratified via `datainfo.xlsx`; (iii) Reliability gate (`min_cosine_threshold = -0.15`) potentially penalizing legitimate `1.5T` `BraTS-Africa` gradients if unmonitored.

---

## 5. Go / No-Go Recommendation

**CONDITIONAL GO FOR PHASE 8 (External Validation with `BraTS-Africa` & `DDPF-Lite` vs. `v2` Comparison):**
- **GO** once `>= 10 GB` storage headroom (or external drive / lean `best_model.pt` retention) is confirmed and Step 0 `BraTS-Africa` mask/label counts are verified cleanly.
- **NO-GO** for claiming multi-dataset external validation on `UCSF-PDGM` (`142 GB`), `UPenn-GBM` (`69 GB`, `447` overlap), or `TCGA-GBM` (leaked into BraTS 2021) without external storage expansion and verified BraTS-2021 crosswalk exclusions.

---

### Deliverables Index (`phase7_external_validation/`)
1. [PHASE_7_EXTERNAL_DATASET_FEASIBILITY_REPORT.md](file:///home/janani/Projects/Neuroverse/phase7_external_validation/PHASE_7_EXTERNAL_DATASET_FEASIBILITY_REPORT.md)
2. [EXTERNAL_DATASET_COMPATIBILITY_MATRIX.csv](file:///home/janani/Projects/Neuroverse/phase7_external_validation/EXTERNAL_DATASET_COMPATIBILITY_MATRIX.csv)
3. [DDPF_NEURO_METHODOLOGICAL_REVIEW.md](file:///home/janani/Projects/Neuroverse/phase7_external_validation/DDPF_NEURO_METHODOLOGICAL_REVIEW.md)
4. [PHASE_8_EXTERNAL_VALIDATION_PROTOCOL.md](file:///home/janani/Projects/Neuroverse/phase7_external_validation/PHASE_8_EXTERNAL_VALIDATION_PROTOCOL.md)
5. [PHASE_8_COMPUTATIONAL_BUDGET.md](file:///home/janani/Projects/Neuroverse/phase7_external_validation/PHASE_8_COMPUTATIONAL_BUDGET.md)
6. [RESEARCH_GAP_AND_CONTRIBUTION.md](file:///home/janani/Projects/Neuroverse/phase7_external_validation/RESEARCH_GAP_AND_CONTRIBUTION.md)
7. [PHASE_7_FINAL_SUMMARY.md](file:///home/janani/Projects/Neuroverse/phase7_external_validation/PHASE_7_FINAL_SUMMARY.md)
