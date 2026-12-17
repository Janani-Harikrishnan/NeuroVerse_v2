# Phase 8 External Validation & Methodological Refinement Protocol (Stage D)

**Protocol Status:** **DESIGNED ONLY — Awaiting Phase 7 Review & Approval Before Any Data Download or Training**  
**Primary External Cohort:** `BraTS-Africa` (`146` subjects on TCIA, `1.6 GB`, `0` BraTS 2021 overlap, `CC BY 4.0`)  
**Common Backbone Held Constant:** `MONAI UNet(spatial_dims=3, channels=(32,64,128,256,320), norm="INSTANCE", dropout=0.1)` (`12,872,425` params), `DiceCELoss` (`float32`), `AdamW(lr=5e-4)`, native `bfloat16` AMP, `grad_clip_norm=1.0`, sliding-window `96³` (`overlap=0.25`).

---

## 1. Prerequisites & Pre-Training Data Integrity Gates (Step 0)

Before running a single Phase 8 model, execute a deterministic read-only audit of staged `BraTS-Africa`:
1. Download ONLY the official TCIA `BraTS-Africa` NIfTI challenge package (`1.6 GB` via Aspera / TCIA tool) and `BraTS-Africa_TCIA_datainfo.xlsx` (`17 KB`) into `dataset/external/brats_africa/raw/`.
2. **Verify Ground-Truth Completeness & Schema:**
   - Confirm exact count of subjects with non-empty ground-truth segmentation masks (distinguishing `60` BraTS-2023-train vs `95` diffuse gliomas vs `146` total series).
   - Inspect raw integer mask labels (`{0,1,2,3}` vs `{0,1,2,4}`) and verify `0` voxel mismatches after harmonizing into `{0: Bg, 1: NCR/NET, 2: ED, 3: ET}`.
   - Cross-check all subject IDs against `BraTS2021` (`1,251` cases) to programmatically confirm `0` overlap.
   - Verify spatial affines (`240×240×155`, `1×1×1 mm`, `LPS`) and run Phase 2B/2C nonzero z-score preprocessing into `dataset/external/brats_africa/preprocessed/`.
3. **Construct Leakage-Free `BraTS-Africa` Internal Splits (`seed=42`, Stratified by Center & Pathology `Glioma vs Other CNS`):**
   - For **Experiment Track 1 (Zero-Shot External Testing):** Evaluate on **all verified annotated cases** (reporting **`Glioma-Only`** (`n <= 95`) separately from **`All-CNS`** (`n <= 146`)!).
   - For **Experiment Track 2 & 3 (Cross-Domain FL & Client-Matched Personalization):** Split `BraTS-Africa` strictly at patient level into `train_africa` (`60%`), `val_africa` (`15%`), and **`test_africa` (`25%`, never touched during training or round selection)**.

---

## 2. Three Experimental Tracks

### Track 1 — Zero-Shot External Validation (`BraTS 2021 -> BraTS-Africa`)
Evaluate already-frozen Phase 3 & Phase 6 checkpoints (`0` retraining, `0` target-domain adaptation; strictly inference-only!) directly on `BraTS-Africa`:
- **Models Evaluated:** Centralized `3D U-Net (seed=42)`, Centralized `SegResNet (seed=42)`, and Phase 6 `10`-round FL models (`FedAvg`, `FedProx`, `Corrected SCAFFOLD`, `DDPF-Neuro`) across `iid`, `tumour_burden_skew`, and `combined_non_iid` (`seeds 42, 43, 44`).
- **Diagnostic Questions:** How severely does Dice/HD95/Calibration (ECE, Brier, Error AUROC) drop under authentic `3T North American/European -> 1.5T Sub-Saharan African` scanner shift? Does `combined_non_iid` training generalize better OOD than `iid`?
- **No Unreported Domain Adaptation:** Intensity pipeline uses the exact same **per-patient** nonzero z-score transform (unsupervised single-scan normalization; `0` dataset-level statistics fitted on `BraTS-Africa`).

### Track 2 — Heterogeneous Real + Synthetic Multi-Domain Federated Learning (`6` Clients)
Combine `5` BraTS 2021 training clients (`C1..C5`, `876` patients from `combined_non_iid` or `iid` — explicitly labeled as **synthetic BraTS-2021 institutional partitions**) + **`1` genuine external African clinical cohort (`C6 = train_africa`)** (`6` total FL clients; **`1.5T` scanner shift + lower slice resolution + distinct regional tumour burden**):
- **Five Methods Compared (Matched `10` Rounds, `local_epochs=1`, `seeds 42, 43, 44`):**
  1. `FedAvg`
  2. `FedProx` (`mu=0.01`)
  3. `Corrected SCAFFOLD` (Option II update-space drift correction)
  4. **`DDPF-Lite` (`FedAvg + Reliability Gate + Ditto`)** — Recommended parsimonious baseline
  5. **`Refined DDPF-Neuro v2` (`R1`: mean-centered bounded uplift around $p_k$ + Ditto)** — plus `Original DDPF-Neuro` (`seed=42` control)
- **Critical Diagnostic Check on `C6 (BraTS-Africa)`:** Log `R_{C6}`, `cos_to_median`, `norm_ratio`, `D_{C6}`, `Psi_{C6}`, and final `w_{C6}` every round to prove the Reliability Gate does **not** misclassify authentic `1.5T` clinical domain shift as Byzantine/corrupted!
- **Optional Robustness Stress Extension (`seed=42`):** Inject simulated `Gaussian noise` / `Sign-flip` on `C4` inside the `6`-client real+synthetic federation to verify `DDPF-Lite` and `v2` reject corruption while keeping benign `C6` protected.

### Track 3 — Client-Matched Personalization & Multi-Hospital Evaluation
Evaluate **Global Model ($\theta^*$)**, **Pure Local-Only Baseline (trained solely on client $k$'s data)**, and **Ditto Personalized Models ($\{\phi_k\}$)** on:
1. **Natural Hospital Test Split (`BraTS 2021 test_188` vs `test_africa`):**
   - Does `DDPF-Lite` / `DDPF-Neuro v2` personalization on `C6` improve `test_africa` accuracy over both Global $\theta^*$ and `Pure Local Africa-Only` training?
2. **Client-Matched Synthetic Test Splits ($\{\mathcal{D}^{\text{test}}_1, \dots, \mathcal{D}^{\text{test}}_5\}$ from `test_patients.csv`, seed `42`):**
   - Constructed strictly post-training from `test_patients.csv` (`188` patients) matching training-client `(burden, p1, p2, p4)` centroids so personalized models are tested on their *matched hospital population* rather than an unstratified global mix.
3. **Additional Parimonious Ablation (`seed=42`):** Explicitly compare `FedAvg`, `FedAvg + Reliability Gate`, `FedAvg + Reliability Gate + Ditto`, `Full DDPF-Neuro`, and `Refined DDPF-Neuro v2` under identical matched-horizon FL.

---

## 3. Evaluation Metrics Suite

All models must report strictly separated **Global Consensus** vs **Client-Matched Personalized** tables across:
- **Segmentation Accuracy & Boundary:** `WT Dice`, `TC Dice`, `ET Dice`, `Mean Dice`, `WT/TC/ET IoU`, `Mean IoU`, `HD95 (mm)` (documenting exact empty-mismatch counts using Phase 3/6 convention).
- **Federated Fairness & Personalization:** `Client-Matched Mean Dice`, `Worst-Client Dice`, `Client Std`, and per-client gain $\Delta^{\text{pers}}_k = \text{Dice}(\phi_k, \mathcal{D}^{\text{test}}_k) - \text{Dice}(\theta^*, \mathcal{D}^{\text{test}}_k)$.
- **Reliability & Calibration (`mc_samples=5`, `dropout=0.1`):** `ECE (15 bins)`, `Brier Score`, `Voxel Error AUROC (Entropy / MI)`, and `WT/TC/ET` Spearman Uncertainty–Error correlations on `BraTS-Africa`.
- **Efficiency & Systems:** Exact `total_comm_bytes`, `comm_mib` ($\div 1024^2$), `comm_mb` ($\div 10^6$), wall-clock runtime breakdown (`train`, `MC`, `pers`, `val`), and peak GPU VRAM (`GB`).

---

## 4. Statistical Analysis Plan

1. **Multi-Seed Design:** Run **`3` seeds (`42, 43, 44`)** across all `5` primary algorithms in **Track 2 (`6`-client Cross-Domain FL)** and **`1` seed (`42`)** on exploratory robustness/extended ablations (labeled exploratory).
2. **Patient-Level Inference (`BraTS-Africa` $n \approx 95$–$146$ & `BraTS test` $n=188$):** Paired Wilcoxon signed-rank tests comparing predicted `Mean Dice` / `HD95` per scan against `FedAvg` and `DDPF-Lite`, reporting **Bootstrap `95% CI`** (`2,000` resamples, `PCG64`), **Cliff's $\delta$**, **paired Cohen's $d_z$**, and **Holm-Bonferroni adjusted $p_{\text{Holm}}$**.
3. **Seed-Level Inference (`n = 3` vs Exploratory Caveat):** Report `mean ± std` and Student-$t$ `95% CI` across `3` seeds (`df=2`). Explicitly state up front—applying the Phase 6 lesson—that `n = 3` seeds lacks statistical power to survive `>10`-way Holm-Bonferroni correction (`p_Holm >= 0.05` even for large $d_z$), so seed-level comparisons are treated as **effect-size + reproducibility evidence**, whereas patient-level paired tests ($n \ge 95$) supply primary inferential significance.
