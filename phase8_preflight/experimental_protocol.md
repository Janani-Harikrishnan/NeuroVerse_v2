# Phase 8 Experimental Design Freeze (`Step F`)

**Freeze Timestamp:** `2026-12-16T19:54:46+05:30`  
**Status:** **FROZEN PRIOR TO STAGING `BraTS-Africa` OR TRAINING**  
**Immutable Contract:** No configuration hyperparameter, client assignment rule, evaluation metric, primary statistical hypothesis, or checkpoint selection rule in this document may be altered using Track 1 zero-shot results or held-out test metrics.

---

## 1. Frozen Dataset & Six-Client Design

1. **Clients `C1..C5` (BraTS 2021):** Existing `876`-patient Phase 1C training splits (`C1..C5`, `seed=42`). `val_patients.csv` (`187`) and `test_patients.csv` (`188`) remain strictly excluded from all clients.
2. **Client `C6` (`BraTS-Africa` Pooled Regional Client):**
   - Upon `BraTS-Africa` staging (`scripts/preprocess_external_brats.py --audit-only` followed by explicit schema selection and manifest verification), **do NOT split the 5 Nigerian centres (`CRV, LASUTH, LILY, NKDC, MEDHUB`) into independent FL clients** (individual centre sizes are too small for stable 3D optimization and reliable per-centre testing).
   - Pool all verified annotated `BraTS-Africa` training cases into **`1` authentic `1.5T` regional hospital client (`C6`)**, while preserving the `centre` column in manifests for exploratory post-hoc error stratification.
   - **Cohort Rule (No Assumed Mask Counts):**
     - **Primary Cohort Rule:** Use **`Glioma`-only** verified masked cases as the primary evaluation and `C6` cohort **if `>= 80` verified glioma cases have valid non-empty masks**; otherwise document the exact staged count (`n_glioma_valid`, `n_other_cns_valid`, `n_quarantined`) in a `STEP_0_STAGING_MANIFEST_VERIFICATION.md` addendum and define the primary cohort from all verified masked `BraTS-Africa` cases.
     - Regardless of primary FL cohort size, **always report `Glioma-Only` and `All-CNS` metrics separately** in evaluation tables.
   - **Patient-Level `BraTS-Africa` Split (`seed=42`):** Deterministically stratified by `(centre, diagnosis)`: `60%` `train_africa` (`C6`), `15%` `val_africa`, `25%` `test_africa` (strictly held out).

---

## 2. Frozen Three Evaluation Tracks

### Track 1 — Frozen Checkpoint Zero-Shot External Evaluation
- Evaluate frozen Phase 3 & Phase 6 checkpoints (`0` retraining, `0` hyperparameter tuning, `0` feedback from Track 1 results into Track 2/3) on staged `BraTS-Africa` (`Glioma-Only`, `All-CNS`, and separately on the `test_africa` slice for zero-leakage reference).

### Track 2 — Six-Client Cross-Domain Federated Training & Validation (`C1..C6`)
- Five independently selectable algorithms configured via `configs/phase8/*.yaml`:
  1. `fedavg` ([fedavg.yaml](file:///home/janani/Projects/Neuroverse/configs/phase8/fedavg.yaml))
  2. `fedprox` ([fedprox.yaml](file:///home/janani/Projects/Neuroverse/configs/phase8/fedprox.yaml), `mu=0.01`)
  3. `scaffold` ([scaffold.yaml](file:///home/janani/Projects/Neuroverse/configs/phase8/scaffold.yaml), Corrected Option-II with `num_total_clients=6`)
  4. `ddpf_lite` ([ddpf_lite.yaml](file:///home/janani/Projects/Neuroverse/configs/phase8/ddpf_lite.yaml): `FedAvg × Reliability Gate`, zero bounded-simplex clamping `[0.08, 0.40]`, zero MC/bottleneck passes + optional `Ditto`)
  5. `ddpf_v2_r1` ([ddpf_v2_r1.yaml](file:///home/janani/Projects/Neuroverse/configs/phase8/ddpf_v2_r1.yaml): `m_k = g(R_k)*p_k*(1 + 0.15*(D_k - mean(D)) + 0.15*(Psi_k - mean(Psi)))`, `[0.02, 0.70]` simplex + `Ditto`)
- **Frozen Global Checkpoint Selection Criterion:**
  $$\text{Val}_{\text{macro}} = 0.5 \times \text{Val}_{\text{BraTS21}} + 0.5 \times \text{Val}_{\text{Africa}}$$
  Both `val_brats21_mean_dice` and `val_africa_mean_dice` are logged separately alongside `val_macro_mean_dice` at `val_interval=5` (`R5, R10`). Test sets (`test_patients.csv`, `test_africa`) are **never** accessed during checkpoint selection.

### Track 3 — Client Distribution & Personalization Evaluation
- **Client-Matched Evaluation Rule:** Client-matched `test_188` sub-cohorts are permitted **ONLY** for heterogeneous composition scenarios (`tumour_burden_skew`, `region_skew`, `combined_non_iid`) plus `test_africa` for `C6`.
- **Forbidden Case:** Client-matched `test_188` subsetting is **strictly forbidden for `quantity_skew` (and `iid`)** because client compositions are IID; enforced programmatically by `validate_client_matched_eligibility` in [runner.py](file:///home/janani/Projects/Neuroverse/federated/phase8/runner.py).
- Evaluate Global Consensus $\theta^*$, Local-Only baseline, and Ditto Personalized $\phi_k$ cleanly with separate reporting.

---

## 3. Frozen Statistical Design & Random Seeds

- **Frozen Seeds:** Primary multi-seed runs use **`seeds = [42, 43, 44]`** (`3` seeds) for reproducibility and effect-size estimation (`mean ± std`, Student-$t$ `95% CI`).
- **Pre-Specified Primary Hypotheses (`2` Confirmatory Comparisons, Limiting Holm Multiplicity):**
  1. **`DDPF-Lite` vs `FedAvg`** (paired patient-level Wilcoxon signed-rank on `BraTS-Africa` test & `BraTS21 test_188`, `bootstrap 95% CI`, Cohen's $d_z$, Cliff's $\delta$, Holm-adjusted across primary comparisons).
  2. **`DDPF-Neuro v2 R1` vs `DDPF-Lite`** (testing whether residual Difficulty+Diversity uplift improves cross-domain / worst-client outcomes beyond `DDPF-Lite`).
- **Small-Sample External Power Limitation:** Acknowledge explicitly that `test_africa` (`25%` of `<= 95` or `<= 146` ≈ `24–37` scans) has smaller patient-level power than BraTS's `188` test scans, and `n=3` seeds provides reproducibility/effect-size evidence rather than high-powered seed-level hypothesis testing. No significance claim will be made without reporting exact statistical tests and Holm adjustment.

---

## 4. Frozen Checksums (SHA-256)

### A. Frozen Phase 8 Configurations (`configs/phase8/`)
| File | Exact SHA-256 |
|---|---|
| `configs/phase8/phase8_base.yaml` | `e8f42d62c8f0b9477958d3f53e6eb616c9dd2cb7f974e7be5e8b0e1c7d54d1a0` |
| `configs/phase8/fedavg.yaml` | `b706544ae04b9865f39cdece2d69a4b371e7c3b74729a1d018a79d4d0f351ee2` |
| `configs/phase8/fedprox.yaml` | `7b501fa6ea807f69ca01e75a6870fad3285dbfde1cac9e6e14271a461531dc4e` |
| `configs/phase8/scaffold.yaml` | `a95240704a3eec563ee762d792185bf527c8f299bf9bb9ad7eefcedc1ea903f2` |
| `configs/phase8/ddpf_lite.yaml` | `66642078cdbe7c0877d556ecad574bf849c8c027cf7b19c36b7a8fcdba41afe0` |
| `configs/phase8/ddpf_v2_r1.yaml` | `ffff6930a5cdc7a9bd46c32e888ec6d97ae4181e3a835597a01cc70ac0904aba` |

### B. Frozen BraTS 2021 Split & `combined_non_iid` / `tumour_burden_skew` Client Manifests
| File | Exact SHA-256 |
|---|---|
| `dataset/splits/train_patients.csv` | `b001c88d769e71f05ae9c9bbdc5190a4d38e4385f88c812934cbf3774b99c1b8` |
| `dataset/splits/val_patients.csv` | `46db72c9c2689612f56f8da51eb24334212a3bd34368a106d5c4dcf2718c0e40` |
| `dataset/splits/test_patients.csv` | `e6fafe49979051b6d11e86403b5c5230ae3fe7b0fe1e5e9df3ce4e102e2470ff` |
| `dataset/clients/combined_non_iid/C1.csv` | `90a370149a37aa2f28e1c683f0224a89fe632f2ed8cd1385867ae5dca51f039b` |
| `dataset/clients/combined_non_iid/C2.csv` | `78cd4bf62f059df7a9076c44dab77686e0795253a6a54f54f95f343ac5e5b8ed` |
| `dataset/clients/combined_non_iid/C3.csv` | `8e2bfe34aa1fbe584b39fa25e012024e819809758f3ae012bc323b17d59cdb40` |
| `dataset/clients/combined_non_iid/C4.csv` | `46d78600d6ec80c427ac20152a23ea585976085446b8359168a6f16e6baf9e2b` |
| `dataset/clients/combined_non_iid/C5.csv` | `3930618004b84585170ca47fae48af244bb70ce7cb80a115b17ff8f2f9438aef` |
| `dataset/clients/tumour_burden_skew/C1.csv` | `891664ac1ef1a6d70ead6f4fe740a6406f13451976f8b2809352ef641e432e53` |
| `dataset/clients/tumour_burden_skew/C2.csv` | `9b60a1a79ef863926c3fa1cd0adbe2e12ef498087865277095e257ca24b199d5` |
| `dataset/clients/tumour_burden_skew/C3.csv` | `d96418d155c5adf2821dde74a4734b4ab514c7d3cae5769bf20f395021c4423d` |
| `dataset/clients/tumour_burden_skew/C4.csv` | `e8aa3144bbfc471daaf47d72778ffe300b69785ec10200d54474cc8b0e29693e` |
| `dataset/clients/tumour_burden_skew/C5.csv` | `ba04874326aab3b709b8a59caf5e0dba5c76ffdd2cd01fc6a3c59ec2bd06b6e8` |

*(BraTS-Africa `C6`, `val_africa`, and `test_africa` manifest checksums will be appended immediately upon Step 0 staging without modifying any frozen rule above.)*
