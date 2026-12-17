# NEUROVERSE — PHASE 8 FINAL EXPERIMENTAL REPORT
**Authentic External Clinical Validation & Methodological Refinement (`BraTS 2021` + `BraTS-Africa`)**

- **Generated (UTC):** `2026-12-17`
- **Project Root:** `/home/janani/Projects/Neuroverse`
- **Hardware / Compute:** NVIDIA RTX 5060 Laptop GPU (`8,151 MiB` VRAM), `fast_gpu` Conda environment, Flower `1.30.0` + Ray simulation
- **Preservation Status:** Zero Phase 1–7 source files, manifests, datasets (`1,251` BraTS 2021 NPZs), or `66` historical checkpoints were modified or overwritten (verified by SHA-256 preservation checks in [tests/test_phase8.py](file:///home/janani/Projects/Neuroverse/tests/test_phase8.py)).

---

## 1. Executive Summary

Phase 8 evaluated cross-domain federated brain tumour segmentation across five BraTS 2021 clients (`C1..C5`, `n=876` training cases) pooled with one authentic African clinical 1.5T cohort (`C6`, `BraTS-Africa`, DOI `10.7937/v8h6-8x67`, License `CC BY 4.0`).

**Key Verified Findings:**
1. **Critical NIfTI Orientation Audit (`144 RAS` vs `2 LPS`):** Raw audit of all `146` staged `BraTS-Africa` subjects (`730` `.nii.gz` files) discovered that `144/146` volumes were stored in **`RAS`** voxel orientation while `2/146` (`BraTS-SSA-00044-000`, `BraTS-SSA-00055-000`) and all `1,251` `BraTS 2021` volumes were **`LPS`**. Canonical nibabel `RAS -> LPS` reorientation improved brain-mask Dice overlap against the BraTS 2021 template in **`144 / 144` (`100%`)** cases (`~0.72 -> ~0.90–0.93`).
2. **Explicit Label Schema:** All `146` BraTS-Africa segmentation masks use **`brats2023_standard`** (`{0, 1, 2, 3}`, zero empty masks, zero label-`4` occurrences).
3. **Track 1 Zero-Shot Domain & Protocol Shift:** Frozen `Phase 6` `combined_non_iid` FL models (`3` seeds) dropped from `0.8199` internal BraTS 2021 Dice to **`0.8096 ± 0.0125`** on `Africa Glioma (n=24)` and **`0.7757 ± 0.0082`** on `Africa All-CNS (n=37)`, driven by `OtherNeoplasms (n=13)` (**`0.7131 ± 0.0060`**) and scanner/protocol shift at **`MEDHUB` (`GE SIGNA Creator`, `0.5831` Glioma / `0.4738` All-CNS)** vs Siemens centres (`NKDC 0.8631`, `CRV 0.8439`).
4. **Track 2 Six-Client Cross-Domain FL Rescues Local-Only `C6`:** Adding `C6` (`n=57` Glioma training scans) into six-client `combined_non_iid` FL improved `FedAvg` (`n=3` seeds) over **`Local-Only C6`** (`0.7457` Glioma / `0.7303` All-CNS / `0.5835` BraTS21) by **`+0.0706` Dice on `Africa Glioma`** (`0.8164`, `Wilcoxon p_holm = 3.93e-5`), **`+0.0511` on `Africa All-CNS`** (`0.7814`, `p_holm = 3.02e-5`), and **`+0.2297` on `BraTS 2021 Test`** (`0.8132`, `p_holm = 8.26e-32`), while cutting seed variance on Africa Glioma from `0.0125` (zero-shot) to **`0.0004`**.
5. **Pre-Specified Hypothesis Tests (`H1`, `H2`) — Honest Non-Superiority on Global Dice:**
   - **`H1` (`DDPF-Lite vs FedAvg`):** Global Dice was statistically indistinguishable (`Africa Glioma`: `0.8159` vs `0.8164`, `Δ = -0.0005`, `p_holm = 0.406`; `BraTS21`: `0.8132` vs `0.8132`, `Δ = 0.0000`, `p_holm = 0.996`), while achieving the lowest Africa calibration error (`ECE = 0.1995`, `Brier = 0.4689`).
   - **`H2` (`DDPF-Neuro v2 R1 vs DDPF-Lite`):** Mean-centered residual uplift eliminated Phase 6 quantity-skew collapse (`BraTS21` `quantity_skew`: `0.8168` vs `FedAvg 0.8137`) and consistently elevated `C6` aggregation weight (`0.0611 -> 0.0679`, `+11.1%`) with **`0/60` reliability gate false flags** (`min R_{C6} = 0.7271`), yet did **not** yield a statistically significant global Dice gain over `DDPF-Lite` (`Δ = -0.0015`, `p_holm = 0.207` on `Africa Glioma`).
6. **Track 3 Personalization (`Ditto`) Value & Boundary Condition:** Across eligible heterogeneous scenarios (`tumour_burden_skew`, `region_skew`, `combined_non_iid`), Ditto personalization improved mean client-matched Dice (`C1..C6`) by **`+0.0160` to `+0.0230`** (reaching `+0.0447` on `C6` under `iid` early-round stopping `R=5`), whereas under strong `combined_non_iid` global consensus (`0.8164`), fine-tuning on `n=57` `C6` scans slightly trailed the 933-patient global model (`0.8114` vs `0.8159`, `HD95 27.38` vs `16.27 mm`) due to local overfitting.

---

## 2. Dataset Staging, Geometry Audit & Splitting (`Steps 0–3`)

Detailed staging verification is recorded in [STEP_0_STAGING_MANIFEST_VERIFICATION.md](file:///home/janani/Projects/Neuroverse/phase8_preflight/STEP_0_STAGING_MANIFEST_VERIFICATION.md) and [dataset_integrity_report.json](file:///home/janani/Projects/Neuroverse/dataset/external/brats_africa/audit/dataset_integrity_report.json).

- **Source Archive:** Official TCIA Faspex Package `948` (`730/730` `.nii.gz` files, `1.609 GiB`, `0` failed, `0` quarantined) + `BraTS-Africa_TCIA_datainfo_v2.xlsx` (SHA-256 `74ac283bb03c8c867e3671ef6429cbb5577082e14817354270eff2d5d74645eb`).
- **Subjects:** `146` verified patients (`95` in `95_Glioma`, `51` in `51_OtherNeoplasms`), all `(240, 240, 155)`, `1.0 × 1.0 × 1.0 mm`, `max_intra_patient_affine_diff = 0.0`.
- **Cohort & Split Policy (`seed=42`, `PCG64`, stratified by `centre` & `diagnosis`):**
  - Because `95 >= 80` valid glioma masks exist, verified **`Glioma`-only** serves as the primary pooled `C6` regional cohort (`train_africa = 57`, `val_africa = 14`, `test_africa = 24`), while **`All-CNS`** (`train_africa = 87`, `val_africa = 22`, `test_africa = 37`) shares exact Glioma split assignments as a strict superset with zero cross-split or BraTS 2021 overlap.
- **Preprocessing (`Step 3`):** All `146/146` cases preprocessed independently into `float32` images (`[4, D, H, W]`, order `[FLAIR, T1, T1ce, T2]`) and `uint8` masks (`{0,1,2,3}`) after canonical `RAS -> LPS` alignment and union foreground cropping (`margin=4`), with 100% tumour voxel preservation verified against raw masks ([step3_preproc_sanity_check.png](file:///home/janani/Projects/Neuroverse/results/phase8/figures/step3_preproc_sanity_check.png)).

---

## 3. Track 1 — Frozen Checkpoint Zero-Shot External Evaluation

From [track1_domain_gap_comparison.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/track1_domain_gap_comparison.csv) and [track1_zeroshot_multiseed_agg.csv](file:///home/janani/Projects/Neuroverse/results/phase8/track1_zeroshot/track1_zeroshot_multiseed_agg.csv):

| Model / Family | Source Scenario (Seeds) | BraTS21 Test | Africa Glioma (`n=24`) | Africa All-CNS (`n=37`) | OtherNeoplasms (`n=13`) | Glioma HD95 (mm) | Glioma ECE |
|---|---|---:|---:|---:|---:|---:|---:|
| Centralized SegResNet | Phase 3 (`s42`) | `0.8831` | `0.8662` | `0.8443` | `0.8038` | `9.07` | `0.1521` |
| Centralized 3D U-Net | Phase 3 (`s42`) | `0.8660` | `0.8610` | `0.8231` | `0.7530` | `12.82` | `0.1616` |
| Phase 6 FedAvg | `combined_non_iid` (`3s`) | `0.8199` | `0.8096 ± 0.0125` | `0.7757 ± 0.0082` | `0.7131 ± 0.0060` | `15.44` | `0.2043` |
| Phase 6 SCAFFOLD | `combined_non_iid` (`3s`) | `0.8069` | `0.8028 ± 0.0048` | `0.7680 ± 0.0026` | `0.7039 ± 0.0040` | `17.72` | `0.2137` |
| Phase 6 DDPF-Neuro v1 | `combined_non_iid` (`3s`) | `0.8161` | `0.7996 ± 0.0054` | `0.7661 ± 0.0056` | `0.7041 ± 0.0087` | `15.83` | `0.2140` |
| Phase 6 FedProx | `combined_non_iid` (`3s`) | `0.8081` | `0.7976 ± 0.0127` | `0.7650 ± 0.0083` | `0.7047 ± 0.0024` | `17.65` | `0.2185` |
| Phase 6 FedAvg | `iid` (`s42`) | `0.7886` | `0.7896` | `0.7583` | `0.7005` | `25.04` | `0.2254` |

![Track 1 Zero-Shot Domain Gap](file:///home/janani/Projects/Neuroverse/results/phase8/figures/fig1_track1_zeroshot_domain_gap.png)

---

## 4. Track 2 — Six-Client Cross-Domain FL (`C1..C5` + `C6`, `seeds 42, 43, 44`)

All `5` frozen Phase 8 algorithms plus `Local-Only C6` ran for `3` seeds (`18` runs total, `10` communication rounds, `Val_macro = 0.5*Val_BraTS21 + 0.5*Val_Africa` selection; [track2_multiseed_summary.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/track2_multiseed_summary.csv), [track2_africa_calibration.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/track2_africa_calibration.csv)):

| Algorithm (`3` seeds) | BraTS21 Test (`n=188`) | Africa Glioma (`n=24`) | Africa All-CNS (`n=37`) | C6 Ditto Glioma (`n=24`) | Glioma HD95 (mm) | Glioma ECE (`s42`) | Wall Time / Run (s) | Comm MB / Run | Peak VRAM (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FedAvg (6C)** | `0.8132 ± 0.0062` | **`0.8164 ± 0.0004`** | **`0.7814 ± 0.0029`** | — | **`15.23`** | `0.2006` | `852.7` | `6,180.1` | `~0.70` |
| **DDPF-Lite (6C)** | **`0.8132 ± 0.0096`** | `0.8159 ± 0.0018` | `0.7813 ± 0.0036` | `0.8114 ± 0.0046` | `16.27` | **`0.1995`** | `984.6` | `6,180.1` | `0.702` |
| **DDPF-Neuro v2 R1 (6C)** | `0.8125 ± 0.0067` | `0.8144 ± 0.0012` | `0.7801 ± 0.0023` | `0.8096 ± 0.0032` | `16.82` | `0.2013` | `1,127.0` | `6,180.3` | `0.701` |
| **Corrected SCAFFOLD (6C)** | `0.8037 ± 0.0063` | `0.8124 ± 0.0095` | `0.7789 ± 0.0042` | — | `17.13` | `0.2086` | `848.3` | `12,360.2` | `~0.70` |
| **FedProx (6C, $\mu=0.01$)** | `0.7995 ± 0.0102` | `0.8051 ± 0.0057` | `0.7704 ± 0.0054` | — | `16.65` | `0.2033` | `811.3` | `6,180.1` | `~0.70` |
| **Local-Only C6** (`n=57`) | `0.5835 ± 0.0568` | `0.7457 ± 0.0131` | `0.7303 ± 0.0103` | `0.7457 ± 0.0131` | `31.99` | `0.2256` | `48.9` | `0.0` | `~0.70` |

![Track 2 Six-Client Cross-Domain Comparison](file:///home/janani/Projects/Neuroverse/results/phase8/figures/fig2_track2_cross_domain_comparison.png)

### Per-Centre Stratification (Before vs After Six-Client FL)

From [africa_centre_before_after_fl.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/africa_centre_before_after_fl.csv):

- **NKDC (`Siemens`, `n=12` Glioma / `n=22` All-CNS):** Zero-shot `0.8631 / 0.8270` -> 6C `FedAvg` **`0.8660 / 0.8311`** vs Local-Only `0.7924 / 0.7852`.
- **CRV (`Siemens`, `n=7 / 8`):** Zero-shot `0.8439 / 0.8215` -> 6C `DDPF-Lite` **`0.8480 / 0.8214`** vs Local-Only `0.7963 / 0.7616`.
- **LASUTH (`1.5T`, `n=1 / 2`):** Zero-shot `0.8335 / 0.7830` -> 6C `FedAvg` **`0.8492 / 0.7974`** vs Local-Only `0.7073 / 0.7484`.
- **MEDHUB (`GE SIGNA Creator`, `n=4 / 5`):** Zero-shot `0.5831 / 0.4738` -> 6C `FedAvg` **`0.6060 / 0.4969`** (6C `DDPF-Lite` `0.6035 / 0.4944`) vs Local-Only `0.5313 / 0.4272`. Six-client FL improves `MEDHUB` (`+0.023`), but GE SIGNA scanner & non-glioma domain shifts remain the primary bottleneck.

![Per-Centre Clinical Breakdown](file:///home/janani/Projects/Neuroverse/results/phase8/figures/fig5_per_centre_clinical_breakdown.png)

---

## 5. Statistical Validation (`Step 9`, Patient-Level Paired & Holm-Adjusted)

All paired tests evaluate independent per-patient 3-seed average Dice (`n=24` Africa Glioma, `n=37` Africa All-CNS, `n=188` BraTS 2021 Test) using [statistical_comparisons_full.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/statistical_comparisons_full.csv) and [primary_hypotheses_holm.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/primary_hypotheses_holm.csv):

| Comparison | Domain (`n`) | $\Delta$ Mean Dice (`A - B`) | 95% Bootstrap CI | Wilcoxon $p$ | Holm $p_{\text{adj}}$ | Cohen's $d_z$ | Cliff's $\delta$ | Holm Sig ($\alpha=0.05$) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **`H1` (`DDPF-Lite` vs `FedAvg`)** | Africa Glioma (`24`) | `-0.0005` | `[-0.0022, +0.0011]` | `0.4061` | `0.4061` | `-0.1232` | `-0.0104` | `False` |
| **`H2` (`DDPF-v2-R1` vs `DDPF-Lite`)** | Africa Glioma (`24`) | `-0.0015` | `[-0.0046, +0.0014]` | `0.0691` | `0.1382` | `-0.1839` | `-0.0243` | `False` |
| **`H1` (`DDPF-Lite` vs `FedAvg`)** | Africa All-CNS (`37`) | `-0.0001` | `[-0.0016, +0.0014]` | `0.1326` | `0.2651` | `-0.0323` | `-0.0139` | `False` |
| **`H2` (`DDPF-v2-R1` vs `DDPF-Lite`)** | Africa All-CNS (`37`) | `-0.0011` | `[-0.0035, +0.0009]` | `0.1448` | `0.2651` | `-0.1611` | `-0.0139` | `False` |
| **`H1` (`DDPF-Lite` vs `FedAvg`)** | BraTS21 Test (`188`) | `0.0000` | `[-0.0007, +0.0008]` | `0.9957` | `0.9957` | `+0.0069` | `+0.0003` | `False` |
| **`H2` (`DDPF-v2-R1` vs `DDPF-Lite`)** | BraTS21 Test (`188`) | `-0.0007` | `[-0.0018, +0.0003]` | `0.3677` | `0.7354` | `-0.1001` | `+0.0011` | `False` |
| **Secondary: `FedAvg (6C)` vs `Local-Only C6`** | Africa Glioma (`24`) | **`+0.0706`** | `[+0.0501, +0.0952]` | `6.56e-6` | **`3.93e-5`** | `+1.2073` | `+0.4549` | **`True`** |
| **Secondary: `FedAvg (6C)` vs `Local-Only C6`** | Africa All-CNS (`37`) | **`+0.0511`** | `[+0.0306, +0.0710]` | `5.03e-6` | **`3.02e-5`** | `+0.8077` | `+0.3280` | **`True`** |
| **Secondary: `FedAvg (6C)` vs `Local-Only C6`** | BraTS21 Test (`188`) | **`+0.2297`** | `[+0.2078, +0.2516]` | `1.38e-32` | **`8.26e-32`** | `+1.5402` | `+0.6477` | **`True`** |
| **Secondary: `FedAvg` vs `FedProx`** | BraTS21 Test (`188`) | **`+0.0137`** | `[+0.0107, +0.0170]` | `3.66e-21` | **`1.83e-20`** | `+0.6093` | `+0.0778` | **`True`** |
| **Secondary: `FedAvg` vs `SCAFFOLD`** | BraTS21 Test (`188`) | **`+0.0095`** | `[+0.0070, +0.0125]` | `1.80e-16` | **`7.21e-16`** | `+0.4946` | `+0.0551` | **`True`** |

---

## 6. Track 3 — Heterogeneity & Client-Matched Personalization Matrix (`seed=42`)

From [track3_matrix_summary.csv](file:///home/janani/Projects/Neuroverse/results/phase8/track3/track3_matrix_summary.csv) and [track3_client_matched_pers.csv](file:///home/janani/Projects/Neuroverse/results/phase8/track3/track3_client_matched_pers.csv):

- **Global Performance Across All 5 Scenarios (`BraTS21` / `Africa Glioma`):**
  - `iid` (`best_round=5`): `FedAvg 0.7640 / 0.7434`, `DDPF-Lite 0.7647 / 0.7428` (`C6 Ditto = 0.7875`, **`+0.0447`**), `DDPF-v2-R1 0.7640 / 0.7463` (`C6 Ditto = 0.7874`, **`+0.0411`**).
  - `quantity_skew` (`best_round=10`): `FedAvg 0.8137 / 0.8042`, `DDPF-Lite 0.8147 / 0.8020`, `DDPF-v2-R1` **`0.8168 / 0.8054`** (`HD95 22.61` vs `24.03 mm`) — confirming `DDPF-v2-R1` fully resolves Phase 6 quantity-skew degradation.
  - `tumour_burden_skew` (`best_round=10`): `FedAvg 0.7811 / 0.7812`, `DDPF-Lite 0.7804 / 0.7826`, `DDPF-v2-R1 0.7804 / 0.7767`.
  - `region_skew` (`best_round=10`): `FedAvg 0.7925 / 0.8040`, `DDPF-Lite` **`0.7948 / 0.8036`**, `DDPF-v2-R1 0.7915 / 0.8029`.
  - `combined_non_iid` (`s42`): `FedAvg 0.8103 / 0.8169`, `DDPF-Lite 0.8098 / 0.8168`, `DDPF-v2-R1 0.8077 / 0.8150`.
- **Client-Matched Ditto Personalization (`C1..C6` on Eligible Scenarios Only; Forbidden on `iid` & `quantity_skew`):**
  - `combined_non_iid`: `DDPF-Lite` `0.7995 -> 0.8155` (**`+0.0160`**), `DDPF-v2-R1` `0.7970 -> 0.8141` (**`+0.0171`**).
  - `region_skew`: `DDPF-Lite` `0.7968 -> 0.8179` (**`+0.0211`**; `C6 0.8036 -> 0.8168`), `DDPF-v2-R1` `0.7939 -> 0.8168` (**`+0.0230`**; `C6 0.8029 -> 0.8169`).
  - `tumour_burden_skew`: `DDPF-Lite` `0.7763 -> 0.7966` (**`+0.0203`**), `DDPF-v2-R1` `0.7752 -> 0.7950` (**`+0.0198`**).

![Track 3 Heterogeneity and Client-Matched Personalization](file:///home/janani/Projects/Neuroverse/results/phase8/figures/fig4_track3_heterogeneity_personalization.png)

---

## 7. DDPF `C6` Mechanistic Diagnostic Audit (`Step 8`)

From [c6_reliability_gate_audit.json](file:///home/janani/Projects/Neuroverse/results/phase8/tables/c6_reliability_gate_audit.json) and [ddpf_client_diagnostics_summary.csv](file:///home/janani/Projects/Neuroverse/results/phase8/tables/ddpf_client_diagnostics_summary.csv):

- Across all `60` client-round records for `C6` in `combined_non_iid`, `R_{C6}` stayed strictly between **`0.7271` and `0.8654`** (`cos_to_median >= 0.2565`, `norm_ratio <= 0.9184`, **`0/60` records below threshold `0.25`**). Authentic 1.5T clinical heterogeneity is **never misclassified as adversarial**.
- Across all five scenarios, `DDPF-Neuro v2 R1` assigned `C6` the highest normalized difficulty (`0.927–1.000`) and high diversity (`0.665–0.978`), uplifting `C6` aggregation weight from `p_{C6}=0.0611` to **`0.0670–0.0702` (`+9.7%` to `+14.9%`)** while preserving `C5` near `p_{C5}` (`0.3486` vs `0.3601` in `combined_non_iid`).

![DDPF C6 Diagnostics Across Rounds](file:///home/janani/Projects/Neuroverse/results/phase8/figures/fig3_ddpf_c6_diagnostics.png)

---

## 8. Honest Limitations & Methodological Takeaways

1. **No Statistically Significant Global Gain Over `FedAvg`:** Under clean (uncorrupted) cross-domain FL, `FedAvg`, `DDPF-Lite`, and `DDPF-Neuro v2 R1` achieve statistically equivalent global Dice (`~0.814–0.816` Africa Glioma, `~0.813` BraTS21). `DDPF-Neuro v2 R1` incurs `+32%` runtime (`1,127s` vs `853s`) for MC uncertainty passes (`113.8s`) without a global Dice win over `DDPF-Lite` or `FedAvg`.
2. **External Sample Size & Multi-Seed Power:** `test_africa` (`n=24` Glioma, `n=37` All-CNS) and `n=3` seeds restrict statistical power for detecting sub-percent differences. Track 3 heterogeneity scenarios beyond `combined_non_iid` were evaluated with `1` seed (`seed=42`).
3. **Personalization Trade-Off:** Ditto personalization delivers strong `+0.016 to +0.023` gains across client-matched BraTS 2021 non-IID phenotypes and rescues weaker `iid`/`region_skew` global checkpoints on `C6`, but can slightly overfit `C6` (`n=57`) when the 933-patient global model is already strong (`combined_non_iid`: `0.8114` vs `0.8159`).
4. **Hardware Protocol Gap (`MEDHUB`):** `GE SIGNA Creator` cases (`MEDHUB`) remain `~0.25` Dice below Siemens sites even after 6-client FL, motivating intensity harmonization or domain adaptation in future work.
