# Research Gap, Proposed Contribution, and Scope of Defensible Claims

**Project:** **NEUROVERSE** — *Reliability-Aware Personalized Federated Learning for Multimodal Brain Tumour Segmentation Under Heterogeneous Data Distributions*  
**Reference Date:** `2026-12-16` (Post-Phase 6 Evaluation & Phase 7 External Dataset Feasibility)

---

## 1. Clearly Defined Research Problem

Multi-center neuro-oncology AI cannot pool raw preoperative multiparametric MRI (`T1, T1ce, T2, FLAIR`) centrally due to patient privacy and institutional governance. Yet standard Federated Learning (`FedAvg`, `FedProx`, `SCAFFOLD`) suffers from three interacting failure modes verified empirically in Neuroverse Phases 4–6:
1. **Worst-Client & Hard-Subregion Disparity Under Clinical Skew:** Sample-count weighting ($n_k / N$) underperforms on minority/hard-lesion cohorts (e.g., Phase 6 `tumour_burden_skew` `FedAvg` worst-client `0.6858 ± 0.0399`, `quantity_skew` worst-client `0.7218`), and naive `FedBN` claims are confounded by switching normalization (`BatchNorm3d` vs `InstanceNorm3d`).
2. **Confounding Difficulty with Bad Updates:** Naive uncertainty/loss reweighting penalizes hospitals managing difficult enhancing/necrotic tumour cores (`NCR/NET`, `ET`), whereas blind acceptance leaves the federation vulnerable to corrupted/poisoned gradients (`FedAvg` drops `-0.04` to `-0.06` Dice under single-client Gaussian/sign-flip corruption).
3. **Synthetic Partition & Shared-Test Bias in Prior Literature & Phases 1–6:** Evaluating personalized models solely on synthetic splits of `BraTS 2021` using a shared global test cohort confuses cross-domain accuracy with hospital-local utility and fails to test authentic scanner/field-strength domain shift (`3T` vs `1.5T`).

---

## 2. Specific Contributions & Refinements Backed by Evidence

| Contribution | Empirical Evidence Currently Supporting It | What Is Novel vs. Standard Building Blocks |
|---|---|---|
| **C1. Rigorous Confound-Free FL Benchmarking for 3D Glioma Segmentation** | **Verified (Phases 4–6):** Diagnosed and eliminated `BatchNorm/InstanceNorm` confound (`FedBN`), diagnosed `SCAFFOLD + AdamW` collapse and fixed it (`0.7246 -> 0.8027`), and enforced strict separation of Global ($\theta^*$) vs Personalized ($\{\phi_k\}$) evaluation and binary `MiB` vs `MB`. | Methodological & empirical rigor resolving real confounds in 3D medical FL comparisons. |
| **C2. Geometry-Driven Server Reliability Gate ($R_k^t$) Decoupled from Clinical Uncertainty** | **Verified (Phase 6 Stages 4–5):** Server-only `g(R_k^t)` adds **`0` extra bytes** and protects global convergence under single-client noise (`0.7988 vs 0.7479`) and sign-flip corruption (`0.7939 vs 0.7468`) without penalizing validated MC Dropout uncertainty (`AUROC ~0.797`, `ET Spearman 0.843`). | Explicitly decoupling server update geometry ($R_k^t$) from client predictive uncertainty ($D_k^t$); individual tools (cosine median, Ditto, MC dropout) follow known primitives. |
| **C3. Parsimonious `DDPF-Lite` vs. Quantity-Calibrated `DDPF-Neuro v2` + Client-Matched Evaluation** | **Motivated by Phase 6 Ablation + Phase 7 Review:** Phase 6 proved static `alpha_D=0.25, alpha_Psi=0.20` harms clean quantity-skewed global convergence (`0.8064 vs 0.8180`), while **`FedAvg + Reliability + Ditto`** captures clean accuracy + corruption defense + client fairness (`+0.0231` Mean / `+0.0463` Worst over pre-agg). Phase 8 adds authentic **`BraTS-Africa` (`1.5T`)** external + multi-hospital FL evaluation. | Evidence-led pruning (`DDPF-Lite` vs residual `v2`) + realistic cross-continent (`3T -> 1.5T`) client-matched validation rather than synthetic-only claims. |

---

## 3. Claims Supported Now vs. Claims That CANNOT Yet Be Made

### Claims Strictly Supported After Phase 6
- `Corrected Option-II SCAFFOLD` resolves `AdamW`-coupled control-variate divergence cleanly (`0.8069 ± 0.0097` 3-seed `combined_non_iid`).
- On `InstanceNorm3d` 3D U-Net (`12,872,425` params), `DDPF-Neuro` yields consistently stronger **Client/Personalized Mean (`0.7474–0.7999`)** and **Worst-Client (`0.7134–0.7974`)** Dice than baselines across all 5 synthetic scenarios, and significantly improves global Dice on `iid` (`p_holm=5.95e-13`) and `FedProx`/`SCAFFOLD` on most patient-level paired tests.
- Server-side `Reliability Gate` meaningfully mitigates single-client `Gaussian noise` and `sign-flip` poisoning at **`0` extra communication bytes**.
- MC Dropout (`mc=5, p=0.1`) produces well-ordered subregion uncertainty (`TC/ET Spearman ~0.83–0.90`, `Error AUROC ~0.80`) on BraTS test scans.

### Claims That **CANNOT** Yet Be Made (Explicit Guardrails)
1. **Cannot claim universal Global Dice superiority over `FedAvg`:** `FedAvg` still outperforms static `DDPF-Neuro` on clean `quantity_skew` (`0.8098 vs 0.7977`) and `3`-seed `combined_non_iid` (`0.8199 vs 0.8161`), and `FedAvg + Ditto` outperformed `Full DDPF-Neuro` (`0.8180 vs 0.8064`) cleanly.
2. **Cannot claim Difficulty ($D_k$) and Diversity ($\Psi_k$) improve clean accuracy:** Clean ablations showed `w/o Difficulty` (`0.8124`) and `w/o Diversity` (`0.8098`) scored higher than `Full DDPF-Neuro` (`0.8064`) on `combined_non_iid`.
3. **Cannot claim seed-level statistical significance after multiple-testing correction:** At $n=3$ seeds, no seed-level paired $t$-test survived `24`-way Holm-Bonferroni (`p_holm >= 0.299`).
4. **Cannot claim real-world hospital generalization or external validation yet:** All completed experiments use synthetic partitions of `BraTS 2021` only; zero external datasets (`BraTS-Africa`, `UCSF-PDGM`, etc.) have been downloaded or evaluated.
5. **Cannot claim robustness against colluding majorities (`>=50%` Byzantine) or unverified domain shifts:** Phase 6 robustness tested single-client simulated faults; authentic `1.5T` scanner shifts (`BraTS-Africa`) must be checked for false-positive reliability rejection in Phase 8.
