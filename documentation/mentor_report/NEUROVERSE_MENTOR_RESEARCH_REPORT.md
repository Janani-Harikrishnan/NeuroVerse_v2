# Reliability-Aware Adaptive Aggregation and Personalized Federated Learning for Cross-Domain Brain Tumour Segmentation: An Evaluation on BraTS 2021 and BraTS-Africa

**Project Name:** NEUROVERSE  
**Document Type:** Comprehensive Academic Mentor Research Report (Draft Manuscript Documentation)  
**Author / Student Researcher:** [Author Name Placeholder]  
**Department / School:** [Department Name Placeholder]  
**University / Institution:** [University Name Placeholder]  
**Faculty Mentor / Supervisor:** [Mentor Name and Title Placeholder]  
**Date:** December 2026  
**Document Version:** v1.0 (Post-Phase 8 Complete Experimental Freeze)

---

## Table of Contents

- [List of Figures](#list-of-figures)
- [List of Tables](#list-of-tables)
- [List of Acronyms and Mathematical Notation](#list-of-acronyms-and-mathematical-notation)
- [Section 1 — Abstract](#section-1--abstract)
- [Section 2 — Introduction](#section-2--introduction)
- [Section 3 — Related Work and Literature Review](#section-3--related-work-and-literature-review)
- [Section 4 — Datasets, Auditing, and Canonical Preprocessing Pipeline](#section-4--datasets-auditing-and-canonical-preprocessing-pipeline)
- [Section 5 — Methodology and Proposed Framework: DDPF-Neuro](#section-5--methodology-and-proposed-framework-ddpf-neuro)
- [Section 6 — Experimental Setup and Verification Protocol](#section-6--experimental-setup-and-verification-protocol)
- [Section 7 — Experimental Results](#section-7--experimental-results)
- [Section 8 — Critical Analysis and Discussion](#section-8--critical-analysis-and-discussion)
- [Section 9 — Research Progression: Phase 6 vs Phase 8](#section-9--research-progression-phase-6-vs-phase-8)
- [Section 10 — Limitations](#section-10--limitations)
- [Section 11 — Future Scope and Journal Manuscript Roadmap](#section-11--future-scope-and-journal-manuscript-roadmap)
- [Section 12 — Conclusion](#section-12--conclusion)
- [Section 13 — References](#section-13--references)

---

## List of Figures

- **Figure 1:** Overall cross-domain NEUROVERSE architecture connecting BraTS 2021 (`C1–C5`), TCIA BraTS-Africa (`C6`), federated server scoring, and three-tier evaluation (`diag1_overall_neuroverse_architecture.png`).
- **Figure 2:** Cross-domain preprocessing verification across BraTS 2021 and canonical RAS-to-LPS reoriented BraTS-Africa MRI cohorts (`step3_preproc_sanity_check.png`).
- **Figure 3:** End-to-end deterministic Neuroverse experimental pipeline from TCIA/TAR acquisition to statistical testing (`diag4_end_to_end_methodology_flow.png`).
- **Figure 4:** Single federated communication round client–server workflow (`diag2_federated_client_server_workflow.png`).
- **Figure 5:** Structural comparison of Phase 6 `DDPF-Neuro v1`, Phase 8 `DDPF-Lite`, and Phase 8 `DDPF-Neuro v2 R1` aggregation rules (`diag3_ddpf_aggregation_mechanism.png`).
- **Figure 6:** Phase 6 five-client (`C1–C5`) matched 3D U-Net comparison across five BraTS 2021 heterogeneity scenarios (`phase6_matched_comparison.png`).
- **Figure 7:** Phase 6 component ablation analysis on `combined_non_iid` comparing `v1` sub-module removals (`phase6_component_ablation.png`).
- **Figure 8:** Phase 6 simulated update-corruption and outage stress tests (`phase6_robustness_stress.png`).
- **Figure 9:** Phase 6 uncertainty–error correlation and calibration diagnostics (`phase6_reliability_calibration.png`).
- **Figure 10:** Phase 8 Track 1 zero-shot evaluation of BraTS 2021 models on held-out BraTS-Africa cohorts (`fig1_track1_zeroshot_domain_gap.png`).
- **Figure 11:** Phase 8 Track 2 six-client cross-domain consensus comparison over three seeds (`fig2_track2_cross_domain_comparison.png`).
- **Figure 12:** Phase 8 Track 4 server diagnostics for African clinical site `C6` under `DDPF-Lite` and `DDPF-Neuro v2 R1` (`fig3_ddpf_c6_diagnostics.png`).
- **Figure 13:** Phase 8 Track 3 heterogeneity matrix and Ditto client-matched personalization deltas (`fig4_track3_heterogeneity_personalization.png`).
- **Figure 14:** Phase 8 clinical breakdown across Nigerian acquisition centres before and after six-client federation (`fig5_per_centre_clinical_breakdown.png`).
- **Figure 15:** Methodological evolution from Phases 1–4 through Phase 6 and Phase 7 into Phase 8 (`diag5_phase6_vs_phase8_progression.png`).

---

## List of Tables

- **Table 1:** Comparative synthesis of canonical federated learning, personalization, Byzantine-resilient, and Neuroverse aggregation methods (`table1_literature_comparison.csv`).
- **Table 2:** Audited datasets, MRI acquisition characteristics, label schemas, deterministic splits, and storage budgets (`table2_datasets_and_splits.csv`).
- **Table 3:** Five controlled federated heterogeneity scenarios spanning BraTS 2021 (`C1–C5`) and BraTS-Africa (`C6`) (`table3_federated_client_scenarios.csv`).
- **Table 4:** Phase 8 BraTS-Africa centre-by-diagnosis patient stratification across five Nigerian clinics (`table6_brats_africa_centre_stratification.csv`).
- **Table 5:** Centralized upper-bound baselines (Phase 3) and zero-shot cross-domain transfer on BraTS-Africa (`table4_phase3_centralized_baselines.csv`).
- **Table 6:** Phase 6 matched five-client (`C1–C5`) multi-seed summary across five BraTS 2021 heterogeneity scenarios (`phase6_matched_multiseed_summary.csv`).
- **Table 7:** Phase 6 `DDPF-Neuro v1` component ablation study on `combined_non_iid` (`seed=42`, `phase6_component_ablations.csv`).
- **Table 8:** Phase 6 simulated update-corruption and availability stress evaluation (`phase6_robustness_results.csv`).
- **Table 9:** Phase 6 voxel-level uncertainty–error correlation and calibration metrics (`n=188`, `phase6_reliability_calibration.csv`).
- **Table 10:** Phase 8 Track 1 multi-seed zero-shot transfer from five-client BraTS 2021 federated checkpoints to BraTS-Africa (`phase8_track1_zeroshot_multiseed.csv`).
- **Table 11:** Phase 8 Track 2 six-client cross-domain `combined_non_iid` results across three seeds (`phase8_track2_multiseed_summary.csv`).
- **Table 12:** Formal Holm-adjusted patient-level statistical hypothesis tests (`H1` and `H2`) and secondary comparisons (`phase8_primary_hypotheses_holm.csv`).
- **Table 13:** Phase 8 Track 3 five-scenario six-client heterogeneity matrix (`seed=42`, `phase8_track3_matrix_summary.csv`).
- **Table 14:** Phase 8 Track 3 client-matched global vs Ditto personalized Dice across eligible non-IID scenarios (`phase8_track3_client_matched_pers.csv`).
- **Table 15:** Phase 8 Track 4 server reliability, difficulty, diversity, and aggregation weight diagnostics for `C6` (`phase8_c6_diagnostics_summary.csv`).
- **Table 16:** Phase 8 Track 2 probabilistic calibration (`ECE`, `Brier`) on held-out BraTS-Africa cohorts (`phase8_track2_africa_calibration.csv`).
- **Table 17:** Nigerian centre-level mean Dice and HD95 before vs after six-client federation (`phase8_africa_centre_before_after_fl.csv`).
- **Table 18:** Phase 8 Track 2 parameter count, communication cost (exact bytes, `MiB`, `MB`), and wall-clock overhead (`table5_track2_efficiency_overhead.csv`).
- **Table 19:** Methodological comparison contrasting Phase 6 (five-client intra-domain) and Phase 8 (six-client cross-domain).

---

## List of Acronyms and Mathematical Notation

| Symbol / Acronym | Definition |
| :--- | :--- |
| **AUROC** | Area Under the Receiver Operating Characteristic Curve |
| **CNS** | Central Nervous System (in BraTS-Africa: 95 Glioma + 51 OtherNeoplasms = 146 cases) |
| **CRV, LASUTH, LILY, MEDHUB, NKDC** | Five Nigerian clinical acquisition centres recorded in BraTS-Africa metadata |
| **DDPF-Lite** | Parsimonious Phase 8 variant combining zero-overhead reliability gating with exact sample priors |
| **DDPF-Neuro v1 / v2 R1** | Difficulty-Aware and Diversity-Preserving Personalized Federated Learning (Phase 6 static `v1`; Phase 8 mean-centered residual `v2 R1`) |
| **ECE** | Expected Calibration Error |
| **ET / TC / WT** | Enhancing Tumour (`label 3`), Tumour Core (`labels 1 ∪ 3`), Whole Tumour (`labels 1 ∪ 2 ∪ 3`) |
| **FL** | Federated Learning |
| **FLAIR / T1 / T1ce / T2** | Fluid-Attenuated Inversion Recovery / T1-weighted / Contrast-Enhanced T1 / T2-weighted MRI |
| **HD95** | 95th-Percentile Hausdorff Distance (mm, isotropic $1\,\text{mm}^3$ voxel spacing) |
| **IID / Non-IID** | Independent and Identically Distributed / Non-Identically Distributed |
| **IoU** | Intersection over Union (Jaccard Index) |
| **LPS / RAS** | Left–Posterior–Superior / Right–Anterior–Superior anatomical orientation coordinate systems |
| **MC Dropout** | Monte Carlo Dropout stochastic Bayesian approximation at inference time |
| **NCR/NET** | Necrotic and Non-Enhancing Tumour Core (`label 1`) |
| **TCIA** | The Cancer Imaging Archive |
| **$p_k, w_k^t, \Delta_k^t$** | Client sample prior $n_k / \sum_j n_j$, normalized aggregation weight, and parameter update $\theta_k^t - \theta^t$ |
| **$R_k^t, g(R_k^t)$** | Client reliability score $[0, 1]$ and truncated linear reliability gate at round $t$ |
| **$D_k^t, \Psi_k^t$** | Cohort-normalized client difficulty and update/bottleneck diversity indices at round $t$ |
| **$\theta^*, \phi_k$** | Validation-selected global consensus model parameters and client-personalized Ditto model parameters |

---

## Section 1 — Abstract

**Background and Motivation:** Automated volumetric segmentation of brain tumours from multi-parametric Magnetic Resonance Imaging (MRI) is essential for neurosurgical planning, radiotherapy delineation, and longitudinal response assessment. However, centralized deep learning requires pooling identifiable clinical scans across hospitals, creating regulatory barriers and exacerbating performance disparities when high-resource `3T` benchmarks are deployed on lower-field (`1.5T`) clinical cohorts from underrepresented regions.

**Research Problem:** Standard federated learning (FL) via FedAvg resolves raw data centralization but degrades under severe non-IID client distributions, exhibits vulnerability to corrupted updates, provides no intrinsic fairness for low-sample or difficult clinical domains, and often fails to evaluate whether personalization genuinely outperforms consensus on client-matched cohorts.

**Proposed Approach:** We present **NEUROVERSE**, a reproducible multi-phase research framework built around **DDPF-Neuro** (Difficulty-Aware and Diversity-Preserving Personalized Federated Learning) and an auditable `InstanceNorm3d` 3D U-Net (`12,872,425` parameters). Across Phases 6–8, we formulate two complementary reliability-aware schemes: (i) **DDPF-Lite**, which couples a zero-communication-overhead server reliability gate $g(R_k^t)$ (median cosine alignment, update norm ratio, and temporal consistency) directly with the exact sample prior $p_k$, and (ii) **DDPF-Neuro v2 R1**, which modulates $p_k$ using mean-centered cohort difficulty $D_k^t - \bar{D}^t$ (computed from Monte Carlo Dropout predictive entropy across WT/TC/ET, local training loss, and NCR/ET core prevalence) and bottleneck/decoder diversity $\Psi_k^t - \bar{\Psi}^t$, coupled with proximal Ditto personalization ($\phi_k$).

**Datasets and Methodology:** After auditing `1,251` BraTS 2021 volumes (`876/187/188` deterministic split, `seed=42`) and `146` TCIA BraTS-Africa volumes (`95` adult gliomas split `57/14/24` across Nigerian clinics plus `51` `OtherNeoplasms`), and correcting a systematic `144` RAS vs `2` LPS spatial orientation mismatch in raw BraTS-Africa files, we evaluate five baselines (`FedAvg`, `FedProx`, corrected Option-II `SCAFFOLD`, `DDPF-Lite`, and `DDPF-Neuro v2 R1`) alongside isolated `Local-Only C6` training across three seeds (`42, 43, 44`) in a six-client cross-domain federation (`C1–C5` BraTS 2021 + pooled Nigerian client `C6`), as well as five single-seed heterogeneity scenarios with strict client-matched Ditto evaluation.

**Major Quantitative Findings:** Federated collaboration yields large, statistically significant gains for the African hospital client `C6` over isolated local training (`Local-Only C6`, $n=57$): six-client `FedAvg` raises held-out `Africa_Glioma` (`n=24`) Mean Dice from `0.7457` to `0.8164` ($+0.0706$, Holm $p = 3.93 \times 10^{-5}$) and reduces HD95 from `31.99 mm` to `15.23 mm`. Critically, against our pre-registered primary hypotheses on three seeds in `combined_non_iid`, neither **DDPF-Lite** (`0.8132` BraTS21 / `0.8159` Africa Glioma) nor **DDPF-Neuro v2 R1** (`0.8125` / `0.8144`) outperforms **FedAvg** (`0.8132` / `0.8164`) in global consensus Dice (all Holm-adjusted Wilcoxon $p \ge 0.138$, non-significant). Rather, the empirical value of the DDPF framework lies in: (a) fixing Phase 6 `v1`'s quantity-skew degradation through mean-centered residual weighting, (b) safeguarding honest domain-shifted client `C6` with zero false rejections (`0/140` server round records flagged, minimum reliability `0.7114 > 0.25`) while improving global Dice under simulated sign-flip (`0.7939` vs `0.7804`) and Gaussian noise (`0.7988` vs `0.7605`) attacks in Phase 6, and (c) selective Ditto personalization gains in client-matched non-IID subgroups (up to `+0.1270` Dice for small-tumour quintile `C1` in `tumour_burden_skew` and `+0.0740` for `C2` in `combined_non_iid`).

**Key Limitations and Contribution:** Statistical conclusions remain bounded by 10-round training horizons, `n=24` held-out African glioma test cases, and synthetic `C1–C5` partitioning of BraTS 2021. Nevertheless, NEUROVERSE delivers an honest, strictly audited cross-domain benchmark uniting BraTS 2021 and BraTS-Africa, demonstrating empirically when reliability gating preserves FedAvg optimality, when Ditto helps heterogeneous subgroups versus harming already well-aligned clients, and how negative methodological ablations drive principled federated aggregation design.

---

## Section 2 — Introduction

### 2.1 Background of Brain Tumour Segmentation

Diffuse gliomas and related central nervous system (CNS) neoplasms exhibit highly infiltrative, spatially heterogeneous morphology comprising distinct pathological sub-compartments: the necrotic and non-enhancing tumour core (NCR/NET), peritumoural oedematous/infiltrated tissue (ED), and the active gadolinium-enhancing tumour rim (ET) [6], [7]. Accurate three-dimensional delineation of these compartments defines clinically standardized composite regions: Whole Tumour ($\text{WT} = \text{NCR/NET} \cup \text{ED} \cup \text{ET}$), Tumour Core ($\text{TC} = \text{NCR/NET} \cup \text{ET}$), and Enhancing Tumour ($\text{ET}$) [6]. Manual slice-by-slice contouring across volumetric scans is labour-intensive, time-consuming, and subject to substantial inter-rater variability, motivating automated deep learning segmentation models.

### 2.2 Importance of MRI-Based Segmentation

Multi-parametric MRI is non-invasive and provides complementary soft-tissue contrasts across four standard sequences: T1-weighted (`T1`) for baseline anatomy, contrast-enhanced T1 (`T1ce`) to highlight blood–brain barrier breakdown in enhancing rims, T2-weighted (`T2`) for fluid sensitivity, and T2 Fluid-Attenuated Inversion Recovery (`FLAIR`) to suppress cerebrospinal fluid and expose peritumoural oedema [6]. Quantitative segmentation masks extracted from these four co-registered sequences support surgical resection margin planning, radiation target volume definition, volumetric growth tracking, and downstream radiomic prognostication.

### 2.3 Limitations of Centralized Medical Imaging

Conventional deep segmentation pipelines—exemplified by 3D U-Net [2], SegResNet [3], and nnU-Net [4]—require pooling multi-institutional MRI datasets into a centralized repository. In clinical practice, pooling raw patient scans across regional boundaries violates strict patient privacy regulations, institutional governance policies, and cross-border data-sovereignty frameworks, while incurring severe storage and bandwidth costs for high-resolution 3D volumes. Moreover, when central training cohorts originate predominantly from high-resource North American and European tertiary centres (`3T` scanners), centralized models risk structural underrepresentation of clinical populations scanned in resource-constrained settings [8].

### 2.4 Federated Learning for Distributed Medical Imaging

Federated Learning (FL) [11], [22] enables collaborative model training without transferring raw neuroimaging scans off hospital premises. Participating sites compute local parameter updates on private data and exchange only weights or gradients with an aggregation server, as demonstrated in landmark multi-institutional neuro-oncology initiatives [20], [21]. In low-resource clinical environments where any single regional hospital holds too few annotated cases to train a generalizing 3D convolutional network alone, FL offers a principled mechanism to share statistical strength globally across geographically distant institutions.

### 2.5 Challenges of Heterogeneous Federated Learning

Real-world medical federations violate the independent and identically distributed (`IID`) assumptions of classical FedAvg [11]. Institutions differ across four compounding axes [12], [24]: (i) **quantity skew** (flagship academic centres holding 5–10× more cases than regional clinics), (ii) **lesion/label skew** (differing surgical referral severity, tumour burden distributions, and necrotic-to-oedema ratios), (iii) **feature and scanner domain shift** (`3T` research protocols vs lower-field `1.5T` clinical protocols [8], differing SNR and contrast timings), and (iv) **pathological spectrum shift** (adult diffuse glioma cohorts vs mixed CNS neoplasms in general clinical intake). Under these non-IID conditions, local empirical risk minimization introduces client drift [13], slowing convergence or biasing the consensus model toward dominant high-volume sites.

### 2.6 Client Reliability and Aggregation Challenges

Standard linear aggregation weighted strictly by sample counts ($w_k \propto n_k$) assumes all participating clients submit numerically sound, well-behaved updates. In practical healthcare networks, noisy annotations, hardware faults, misconfigured preprocessing pipelines (for instance, mismatched `RAS` vs `LPS` orientation axes), or adversarial gradient corruptions can inject destabilizing updates into the global model [18], [19]. Conversely, naive Byzantine-resilient rules such as coordinate-wise trimming or rigid norm filtering risk falsely penalizing **legitimate but domain-shifted minority institutions** whose gradients naturally diverge from majority cohorts due to scanner physics rather than malicious intent [24]. Distinguishing genuinely anomalous updates from hard, underrepresented clinical data is therefore a central design challenge.

### 2.7 Need for Personalized Federated Learning

Even a well-converged global consensus model $\theta^*$ minimizes an aggregate objective and may remain suboptimal for clients whose local lesion sizes, tumour sub-region prevalence, or acquisition contrast diverge sharply from the cohort average [15], [16]. Personalized federated learning decouples global representation sharing from local specialization—typically by adapting local client models $\phi_k$ anchored to $\theta^*$ [15]. Crucially, however, personalization claims are frequently inflated when evaluated on an unpartitioned global test set or on IID cohorts; scientifically defensible validation requires strict **client-matched evaluation** comparing personalized $\phi_k$ against consensus $\theta^*$ strictly on test distributions matched to each client's local regime.

### 2.8 Domain Shift and Cross-Domain Generalization

Cross-institutional validation on genuinely independent cohorts frequently exposes hidden generalization gaps invisible under synthetic train/test splits of a single benchmark [8], [23]. In neuro-oncology, **BraTS-Africa** [8] captures adult brain tumours acquired predominantly on `1.5T` MRI systems across five Nigerian centres, introducing lower signal-to-noise ratio, distinct late-stage clinical presentation, and non-glioma `OtherNeoplasms` alongside adult gliomas. Evaluating how Western `3T`-trained federated models (`BraTS 2021`) transfer zero-shot to Sub-Saharan `1.5T` clinics—and whether integrating a low-sample African client `C6` into cross-domain federated training benefits both domains without destabilizing consensus or triggering false reliability rejections—bridges methodological FL research with global health equity.

### 2.9 Research Motivation

Preliminary Neuroverse Phase 6 experiments revealed a critical empirical reality: heuristic reweighting of FedAvg priors using static combinations of client uncertainty and diversity (`DDPF-Neuro v1`) protected global consensus under simulated sign-flip and Gaussian attacks, yet degraded clean `quantity_skew` and `combined_non_iid` performance relative to standard FedAvg because it capped the largest clean contributor (`C5`) at `0.40` weight. Simultaneously, Phase 6 lacked genuine external cross-domain clinical data and evaluated personalization without strict client-matched cohorts. These verified empirical gaps directly motivated the Phase 7 critical redesign and Phase 8 six-client cross-domain validation reported here.

### 2.10 Research Problem Statement

Given $K$ distributed clinical institutions possessing heterogeneous sample sizes, tumour sub-region distributions, predictive uncertainties, and cross-domain MRI characteristics (`3T` BraTS 2021 and `1.5T` BraTS-Africa), how can a federated segmentation framework:
1. Detect and attenuate genuinely unreliable or corrupted updates without misclassifying legitimate cross-domain clinical sites as outliers;
2. Investigate whether difficulty-aware and diversity-preserving weight modulation improves cross-domain or minority-site accuracy over parsimonious reliability-gated sample priors (`DDPF-Lite`) and `FedAvg`; and
3. Provide personalized client models via Ditto that improve client-matched segmentation without degrading already well-aligned sites?

### 2.11 Research Objectives

The primary objectives of the NEUROVERSE project are:
1. Conduct a complete byte-level, NIfTI geometry, and spatial-orientation audit across `BraTS 2021` (`n=1,251`) and `TCIA BraTS-Africa` (`n=146`) with deterministic zero-leakage patient splits.
2. Benchmark centralized 3D segmentation architectures (`3D U-Net` and `SegResNet`) and eliminate normalization and optimizer confounds identified in baseline federated algorithms (`FedAvg`, `FedProx`, `SCAFFOLD`, and `FedBN`).
3. Formalize and ablate `DDPF-Neuro v1`, `DDPF-Lite`, and mean-centered residual `DDPF-Neuro v2 R1`, together with a zero-communication-overhead reliability gate and MC Dropout uncertainty diagnostics.
4. Evaluate cross-domain federation across five `BraTS 2021` clients (`C1–C5`) and one pooled Nigerian `BraTS-Africa` client (`C6`) across zero-shot, three-seed cross-domain, five-scenario heterogeneity, client-matched Ditto personalization, and Nigerian centre-stratified tracks with Holm-corrected paired inference.

### 2.12 Research Questions

- **RQ1 (Zero-Shot Cross-Domain Gap & Orientation Sensitivity):** What is the quantitative performance and calibration gap when models trained purely on `3T` `BraTS 2021` are deployed zero-shot onto `1.5T` Nigerian `BraTS-Africa` `Glioma_only` and `All_CNS` scans?
- **RQ2 (Federated Value for Low-Resource Sites):** Does incorporating an under-resourced regional site (`C6`, $n=57$ training cases) into six-client federated learning statistically outperform isolated local training (`Local-Only C6`) across Nigerian clinical centres without harming `BraTS 2021` accuracy?
- **RQ3 (Hypotheses `H1` and `H2` — Parsimonious Gate vs Difficulty/Diversity Residual Modulation):** Does zero-overhead reliability gating (`DDPF-Lite`, **H1**) preserve FedAvg global accuracy on clean cross-domain runs, and does adding mean-centered difficulty/diversity modulation (`DDPF-Neuro v2 R1`, **H2**) yield statistically significant gains over `DDPF-Lite` under Holm-corrected inference?
- **RQ4 (Corruption Resilience & False-Rejection Safety):** Can median cosine + norm + temporal reliability gating block malicious or corrupted client updates under simulated faults while assigning `0` false rejections to honest domain-shifted `C6` across all scenarios?
- **RQ5 (Client-Matched Personalization Trade-offs):** When evaluated strictly on client-matched cohorts rather than global pools, which heterogeneous client sub-populations gain from Ditto personalization ($\phi_k$), and where does consensus ($\theta^*$) remain superior?

### 2.13 Main Contributions

1. **Audited Multi-Domain MRI FL Benchmark:** End-to-end verification, spatial orientation standardization (`144` `RAS` $\rightarrow$ `LPS` reorientation in BraTS-Africa), and reproducible deterministic partitioning across `1,397` 3D multi-parametric brain MRI volumes (`1,251` BraTS 2021 + `146` TCIA BraTS-Africa).
2. **Elimination of Baseline Confounds:** Audit and correction of the `BatchNorm3d` vs `InstanceNorm3d` confound in `FedBN` comparisons and implementation of update-space drift clamping (`clamp[-2, 2]`) for Option-II `SCAFFOLD` paired with `AdamW`.
3. **Principled Formulations and Honest Ablations (`DDPF-Lite` & `DDPF-Neuro v2 R1`):** Mathematical refinement from Phase 6's heuristic `v1` static mixture to `DDPF-Lite` and mean-centered residual `v2 R1`, paired with rigorous Holm-adjusted statistical reporting confirming parity rather than global superiority over `FedAvg` on clean runs (`p >= 0.138`).
4. **Domain-Shift Safety & Selective Client-Matched Personalization Evidence:** Empirical verification that `C6` achieves `0/140` false reliability flags across all 6-client experiments (scores `0.7114–0.8703`), that federation lifts African centre Dice substantially over local-only training (`+0.0706` Glioma Dice), and that Ditto benefits disadvantaged subgroups (`+0.1270` Dice for small-burden `C1`) while remaining unnecessary on well-served sites.

![Overall NEUROVERSE Architecture](figures/diag1_overall_neuroverse_architecture.png)
*Figure 1: Overall cross-domain NEUROVERSE federated learning architecture integrating BraTS 2021 (`C1–C5`) and TCIA BraTS-Africa (`C6`), zero-raw-MRI server aggregation (`FedAvg`, `FedProx`, corrected `SCAFFOLD`, `DDPF-Lite`, `DDPF-Neuro v2 R1`), domain-balanced checkpoint selection, and three-tier held-out evaluation.*

---

## Section 3 — Related Work and Literature Review

### 3.1 Brain Tumour Segmentation Architectures

Volumetric brain tumour segmentation evolved from 2D slice-wise encoder–decoder U-Nets [1] to dense 3D isotropic convolutions in 3D U-Net [2] capable of capturing inter-slice lesion continuity across T1, T1ce, T2, and FLAIR channels. Myronenko introduced SegResNet [3], augmenting a residual asymmetric 3D encoder–decoder with a variational autoencoder branch for top-ranked BraTS generalization. Isensee et al. demonstrated with nnU-Net [4] that systematic preprocessing, intensity normalization, patch-based sliding-window inference, and combined soft Dice plus Cross-Entropy optimization often contribute more to generalization than bespoke architectural complexity. Built upon MONAI [5], NEUROVERSE fixes a unified 3D U-Net with `InstanceNorm3d` and stochastic `dropout=0.1` across all federated algorithms to isolate optimization and aggregation dynamics cleanly from backbone normalization confounds.

### 3.2 Benchmark Datasets and Global Domain Shift

The Multimodal Brain Tumor Segmentation Benchmark (BraTS) [6], [7] established standardized `1 mm` isotropic co-registered multi-parametric evaluation for WT, TC, and ET across `1,251` curated adult glioma scans in BraTS 2021. External cohorts such as UCSF-PDGM (`495–501` pre-operative diffuse gliomas, high overlap with BraTS 2021) [9], UPenn-GBM (`630` subjects with `147` manual vs automated masks, partial BraTS overlap) [10], and TCGA-GBM/LGG [29] expand North American radiogenomic availability but introduce substantial patient-ID overlap with BraTS 2021 or restrict non-automated segmentations. In contrast, the BraTS-Africa dataset [8] fills a critical geographic and hardware gap by releasing pre-operative clinical `1.5T` MRI scans from five Nigerian centres with canonical `{0, 1, 2, 3}` segmentations across both adult gliomas and `OtherNeoplasms`, enabling overlap-free external validation under genuine resource-constrained domain shift.

### 3.3 Federated Learning in Medical Imaging

McMahan et al. introduced FedAvg [11], aggregating client models proportionally to local sample counts $n_k$. Sheller et al. [20] and the global Federated Tumor Segmentation (FeTS) initiative by Pati et al. [21] validated collaborative 3D brain tumour training across dozens of international clinics without data pooling, while Rieke et al. [22] outlined governance, privacy, and calibration challenges in clinical FL. Subsequent domain generalization frameworks such as FedDG [23] explored cross-client frequency-space episodic alignment across retinal and prostate MRI, yet high-dimensional 3D segmentation under simultaneous non-IID client skew, update corruption, and sub-Saharan `1.5T` field-strength shift remains far less explored.

### 3.4 Heterogeneity-Aware Federated Optimization

To mitigate client drift under non-IID partitions [24], FedProx [12] adds a local proximal $L_2$ penalty $\frac{\mu}{2}\|w - w^t\|_2^2$ anchoring client updates to the broadcast global weights. SCAFFOLD [13] introduces server and client control variates $(c, c_k)$ to correct gradient variance across heterogeneous updates, albeit at `2.0x` parameter communication cost and requiring careful decoupling when paired with adaptive first/second-moment optimizers like `AdamW`. FedBN [14] leaves local BatchNorm statistics unaggregated to accommodate feature shifts; however, as verified in NEUROVERSE Phase 4, directly comparing `BatchNorm3d`-based FedBN against `InstanceNorm3d` models introduces an architectural confound because `InstanceNorm3d` already provides per-sample contrast normalization.

### 3.5 Byzantine-Resilient and Reliability-Aware Aggregation

Linear weighted averaging breaks down completely under arbitrary or sign-flipped updates [19]. Classical Byzantine defenses replace linear averaging with coordinate-wise median or trimmed mean [18], or Euclidean distance selection such as Krum [19]. While theoretically robust in IID regimes, strict distance-based rejection can systematically discard legitimate minority hospitals exhibiting scanner or pathology domain shift [24]. NEUROVERSE addresses this tension using a smooth truncated linear gate $g(R_k^t)$ combining median cosine alignment, relative update norm deviation, and temporal update consistency—blocking catastrophic reversals without falsely rejecting honest domain-shifted client `C6`.

### 3.6 Personalized and Fairness-Aware Federated Learning

Fair resource allocation (q-FFL) [17] upweights high-loss clients to narrow performance variance across sites, while Meta-Learning FL (Per-FedAvg) [16] and Ditto [15] learn explicit local client models $\phi_k$. Ditto optimizes local client risk regularized toward the optimal global model $\theta^*$ via $\frac{\mu_{\text{pers}}}{2}\|\phi_k - \theta^*\|_2^2$, offering a clean separation between global consensus safety and local anatomical/pathology adaptation. NEUROVERSE adopts Ditto as a post-consensus personalization module evaluated strictly on client-matched held-out distributions.

### 3.7 Predictive Uncertainty and Calibration in Medical Segmentation

Gal and Ghahramani [26] established Monte Carlo (MC) Dropout at test time as a practical Bayesian approximation for estimating epistemic uncertainty without redesigning network weights. For clinical reliability, raw segmentation probabilities must additionally satisfy calibration metrics such as Expected Calibration Error (ECE) [27] and proper scoring rules such as the Brier score [28]. NEUROVERSE evaluates both voxel-level error detection (entropy AUROC and Spearman uncertainty–error correlation) and probabilistic calibration (ECE, Brier) alongside federated accuracy.

### 3.8 Literature Comparison Summary

| Citation | Method | Aggregation Mechanism | Non-IID Drift Handling | Byzantine / Reliability Check | Uncertainty / Difficulty | Personalization | Cross-Domain 3D MRI Eval |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [11] McMahan et al. (2017) | FedAvg | Sample-count weighted average $w_k = n_k / \sum n_j$ | None | None | None | None | Baseline |
| [12] Li et al. (2020) | FedProx | Sample-count weighted average | Local proximal $\frac{\mu}{2}\|w - w^t\|_2^2$ | None | None | None | Phases 4, 6, 8 |
| [13] Karimireddy et al. (2020) | SCAFFOLD | Uniform control-variate drift correction (`2x` comm) | Client/server variates $(c_k, c)$ | None | None | None | Corrected `AdamW` variant |
| [14] Li et al. (2021) | FedBN | Aggregate non-BN; local BatchNorm stats | Local BN feature alignment | None | None | Implicit BN | Phase 4 audit (`BN` confound) |
| [15] Li et al. (2021) | Ditto | Global consensus + local personalized branch | Proximal anchor $\frac{\mu_{\text{pers}}}{2}\|\phi_k - \theta^*\|_2^2$ | Decoupled objective resilience | None | Explicit bi-level $\phi_k$ | Client-matched Phase 8 |
| [18] Yin et al. (2018) | Coord-Median / Trim | Coordinate median or trimmed mean | Can drop rare non-IID updates | Coordinate Byzantine tolerance | None | None | Basis for median gate |
| [20, 21] Sheller / Pati (FeTS) | Multi-Inst 3D FL | Sample-weighted institutional FedAvg | Collaborative federation | Institutional QC checks | None in core rule | Limited | BraTS multi-site (no Africa) |
| **Neuroverse (Phase 8)** | **DDPF-Lite** | $w_k \propto g(R_k^t) p_k$ (no `[0.08, 0.40]` clamp) | Exact FedAvg prior when clean | Median cos + norm ratio + temporal | `0` MC cost / `0` comm | Post-hoc Ditto $\phi_k$ | BraTS 2021 + BraTS-Africa |
| **Neuroverse (Phase 8)** | **DDPF-Neuro v2 R1** | $g(R_k^t) p_k [1 + 0.15\Delta D_k + 0.15\Delta\Psi_k]$, $w \in [0.02, 0.70]$ | Mean-centered difficulty/diversity residual | Same zero-comm reliability gate | MC (`M=5`) + bottleneck $W_2$ | Post-hoc Ditto $\phi_k$ | BraTS 2021 + BraTS-Africa |

*Table 1: Methodological positioning of NEUROVERSE (`DDPF-Lite` and `DDPF-Neuro v2 R1`) relative to canonical FL baselines and medical imaging literature (`tables/table1_literature_comparison.csv`).*

---

## Section 4 — Datasets, Auditing, and Canonical Preprocessing Pipeline

### 4.1 BraTS 2021 Dataset Audit, Splits, and Preprocessing (Phases 1A–2C)

Phase 1A performed a non-destructive TAR streaming audit of `BraTS2021_Training_Data.tar` alongside two duplicate single-patient archives (`BraTS2021_00495.tar`, `BraTS2021_00621.tar`), confirming **1,251 unique patients** and **6,255 valid NIfTI files** (`FLAIR`, `T1`, `T1ce`, `T2`, `seg`) with zero missing modalities and zero corrupt files. Phase 2A inspected all `6,255` full $4 \times 4$ NIfTI affines, confirming exact spatial alignment across all five files per subject (`240 x 240 x 155` voxels, `1.0 x 1.0 x 1.0 mm` spacing, canonical `LPS` orientation, original segmentation labels `{0, 1, 2, 4}`).

Phase 1B constructed a stratified deterministic patient-level split (`seed=42`, PCG64) preserving rare label-combination strata and tumour burden distributions across **876 training**, **187 validation**, and **188 held-out test** patients (`0` patient overlap). In Phase 2C, after rejecting a 10-patient pilot mask-based crop anomaly, all `1,251` volumes underwent deterministic canonical preprocessing saved as compressed `float32`/`uint8` NPZ files (`15.203 GB` decimal total):
- **Channel ordering:** `[FLAIR, T1, T1ce, T2]` stacked as `[4, D, H, W]`.
- **Foreground cropping:** Union nonzero MRI mask bounding box across the 4 structural sequences plus a symmetric margin of `4` voxels (`D in [106, 155]`, `H in [142, 216]`, `W in [125, 185]`, mean retained fraction `0.4195`, preserving `120,055,496 / 120,055,496` = `100.00%` of ground-truth tumour voxels).
- **Per-patient, per-modality nonzero z-score normalization:** Computed strictly within each patient's nonzero brain voxels (`eps=1e-8`) with zero background preserved, preventing any cross-patient or validation/test leakage.
- **Canonical segmentation mapping:** `{0 -> 0 (Background), 1 -> 1 (NCR/NET), 2 -> 2 (Edema), 4 -> 3 (Enhancing Tumour)}`.

### 4.2 External Dataset Feasibility Screening (Phase 7)

Phase 7 screened `UCSF-PDGM` (`~495–501` cases, `~142 GB`, `298` cases overlapping BraTS 2021), `UPenn-GBM` (`630` total / `147` manual segmentations, `~69 GB`, `447` overlapping cases), `TCGA-GBM/LGG`, `LUMIERE`, `EGD`, `Burdenko`, and `BraTS-PEDs`. **BraTS-Africa** (official TCIA Collection DOI: `10.7937/v8h6-8x67`) [8] was selected as the optimal Phase 8 external validation and cross-domain federated cohort because it exhibits **0 patient overlap** with BraTS 2021, uses the exact same four MRI modalities and BraTS region definitions, introduces real clinical domain shift (`1.5T` Nigerian scanners), and fits cleanly (`~1.81 GB` preprocessed NPZ) within local storage headroom (`~34–53 GB` free).

### 4.3 BraTS-Africa Audit, Spatial Orientation Defect Discovery, and Canonical Alignment (Phase 8)

Upon downloading the official TCIA BraTS-Africa archive (`948` release files + clinical spreadsheet `BraTS-Africa_TCIA_datainfo_v2.xlsx`), the Phase 8 raw audit verified **146 usable subjects** (`730` NIfTI files): **95 adult Glioma** subjects and **51 `OtherNeoplasms`** subjects across five Nigerian clinical centres (`NKDC`, `CRV`, `MEDHUB`, `LASUTH`, `LILY`). Raw segmentation labels already followed the modern canonical `{0, 1, 2, 3}` schema (`132` patients exhibiting all four labels, `14` partial subsets).

Crucially, the automated geometry audit uncovered an unexpected spatial hazard: **`144` of `146` raw BraTS-Africa volumes were stored in `RAS` orientation while `2` were in `LPS`**, whereas all `1,251` BraTS 2021 volumes were strictly `LPS`. Had raw NumPy arrays been loaded directly without affine canonicalization (`RAS -> LPS` coordinate flipping), cross-domain training and evaluation would have suffered silent left–right and anterior–posterior axis inversion. In Phase 8 Step 3, every NIfTI volume and segmentation mask was canonicalized to `LPS` prior to union margin-4 nonzero cropping and per-patient nonzero z-score normalization (`1,805,978,879` bytes = `1.806 GB` / `1.682 GiB`), preserving `100%` of tumour voxels across all `146` subjects.

![Cross-Domain Preprocessing Verification](figures/step3_preproc_sanity_check.png)
*Figure 2: Canonical `RAS -> LPS` alignment, intensity normalization, and ground-truth segmentation overlay verification on preprocessed BraTS-Africa volumes alongside BraTS 2021 references.*

### 4.4 Deterministic Cross-Domain Patient Splits and Nigerian Centre Stratification

| Dataset | Cohort / Subset | Field Strength | Raw Labels | Raw Orientation -> Canonical | Train | Val | Test | Total | Storage | Role in NEUROVERSE |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **BraTS 2021** | Adult Glioma (Full) | Multi-site ~`3T` | `{0,1,2,4} -> {0,1,2,3}` | `LPS` -> `LPS` | `876` | `187` | `188` | `1,251` | `15.203 GB` | Clients `C1–C5`; Consensus Val & Test |
| **BraTS-Africa** | Primary Glioma | `1.5T` Nigerian (4 centres) | `{0,1,2,3}` canonical | `144 RAS, 2 LPS -> LPS` | `57` | `14` | `24` | `95` | Inside `1.806 GB` | Client `C6`; Ext Val & Primary Ext Test |
| **BraTS-Africa** | `OtherNeoplasms` | `1.5T` Nigerian (incl. LILY) | `{0,1,2,3}` canonical | Mixed -> `LPS` | `30` (excl.) | `8` (excl.) | `13` | `51` | Inside `1.806 GB` | Out-of-pathology sensitivity test |
| **BraTS-Africa** | **All-CNS Combined** | `1.5T` Nigerian (5 centres) | `{0,1,2,3}` canonical | `144 RAS, 2 LPS -> LPS` | `87` | `22` | `37` | `146` | `1.806 GB` (`1.682 GiB`) | Full clinical intake test cohort (`24+13`) |

*Table 2: Unified summary of audited datasets, raw schemas, spatial canonicalization, deterministic splits (`seed=42`), and preprocessed storage footprints (`tables/table2_datasets_and_splits.csv`).*

Because individual Nigerian centres contain too few glioma patients (`NKDC`: 48, `CRV`: 28, `MEDHUB`: 14, `LASUTH`: 5, `LILY`: 0 glioma / 1 `OtherNeoplasm`) to sustain five independent stable 3D U-Net clients, Phase 8 pooled the `57` glioma training cases into a single regional hospital client **`C6`**, while preserving exact centre metadata for stratified evaluation:

| Nigerian Centre | Glioma Train | Glioma Val | Glioma Test | Glioma Total | All-CNS Train | All-CNS Val | All-CNS Test | All-CNS Total |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NKDC** | `29` | `7` | `12` | `48` | `49` | `13` | `22` | `84` |
| **CRV** | `17` | `4` | `7` | `28` | `21` | `5` | `8` | `34` |
| **MEDHUB** | `8` | `2` | `4` | `14` | `10` | `2` | `5` | `17` |
| **LASUTH** | `3` | `1` | `1` | `5` | `6` | `2` | `2` | `10` |
| **LILY** | `0` | `0` | `0` | `0` | `1` | `0` | `0` | `1` |
| **TOTAL** | **`57`** | **`14`** | **`24`** | **`95`** | **`87`** | **`22`** | **`37`** | **`146`** |

*Table 3 (Manifest Table 6): Deterministic (`seed=42`) Nigerian clinical centre stratification in TCIA BraTS-Africa (`tables/table6_brats_africa_centre_stratification.csv`).*

### 4.5 Five Federated Heterogeneity Scenarios (`C1–C5` + `C6`)

Phase 1C partitioned the `876` BraTS 2021 training patients (`seed=42`) across five simulated clients (`C1–C5`) under five controlled non-IID regimes; Phase 8 appended `C6` (`n=57`, global sample prior $p_6 = 57/933 = 0.0611$):

| Scenario | BraTS21 Train Counts (`C1–C5`, `sum=876`) | Africa `C6` | Key Heterogeneity Characteristics | Client-Matched Ditto Test Eligibility |
| :--- | :--- | :---: | :--- | :--- |
| **`iid`** | `176, 175, 175, 175, 175` | `57` | Balanced counts, tumour burden, and label distributions across `C1–C5` | **Forbidden** (indistinguishable IID `C1–C5` test slices) |
| **`quantity_skew`** | `53, 88, 140, 228, 367` | `57` | `6.92:1` BraTS21 size ratio (`p5 = 0.3934`) | **Forbidden** (quantity partitions share global test pool) |
| **`tumour_burden_skew`** | `176, 175, 175, 175, 175` | `57` | Mean tumour burden `0.0030` (`C1`) to `0.0199` (`C5`), `6.63x` span | **Eligible** (`C1–C5` quintile subsets + `C6` Africa) |
| **`region_skew`** | `176, 175, 175, 175, 175` | `57` | Distinct lesion phenotypes: `C1` edema (`0.864`), `C2` ET (`0.386`), `C3` NCR (`0.271`) | **Eligible** (`C1–C5` nearest region centroids + `C6`) |
| **`combined_non_iid`** | `60, 100, 150, 230, 336` | `57` | Joint quantity (`5.60:1`) + burden (`0.0058..0.0127`) + region skew (`p2` `0.821` at `C2`, `p4` `0.434` at `C1`, `p1` `0.349` at `C3`) | **Eligible** (Primary Track 2/3 benchmark: `24/30/31/37/66` + `C6` `24`) |

*Table 4 (Manifest Table 3): Exact client sample counts, non-IID statistics, and Phase 8 client-matched personalization eligibility (`tables/table3_federated_client_scenarios.csv`).*

---

## Section 5 — Methodology and Proposed Framework: DDPF-Neuro

![End-to-End Methodology Pipeline](figures/diag4_end_to_end_methodology_flow.png)
*Figure 3: End-to-end deterministic Neuroverse workflow from raw dataset acquisition and orientation auditing through local training, adaptive aggregation, and Holm-adjusted statistical evaluation.*

### 5.1 Shared 3D U-Net Backbone and Loss Formulation

All federated models (`FedAvg`, `FedProx`, corrected `SCAFFOLD`, `DDPF-Neuro v1`, `DDPF-Lite`, and `DDPF-Neuro v2 R1`) and the `Local-Only C6` reference use an identical `MONAI` `UNet` backbone configured with:
- Spatial dimensions `3`, input channels `4` (`[FLAIR, T1, T1ce, T2]`), output classes `4` (`[BG, NCR/NET, ED, ET]`);
- Feature channels `(32, 64, 128, 256, 320)`, strides `(2, 2, 2, 2)`, `2` residual units per stage, `norm='INSTANCE'` (`InstanceNorm3d`, `63` state keys), and `dropout=0.1` (`12,872,425` trainable parameters).

Local optimization minimizes a compound soft multi-class Dice and Cross-Entropy loss computed strictly in `float32` (`centralized/training/losses.py`):

$$\mathcal{L}(\mathbf{z}, \mathbf{y}) = \lambda_{\text{Dice}} \mathcal{L}_{\text{Dice}}(\text{softmax}(\mathbf{z}), \mathbf{y}_{\text{onehot}}) + \lambda_{\text{CE}} \mathcal{L}_{\text{CE}}(\mathbf{z}, y) \tag{1}$$

where $\lambda_{\text{Dice}} = \lambda_{\text{CE}} = 1.0$, $\mathbf{z} \in \mathbb{R}^{B \times 4 \times D \times H \times W}$ are raw voxel logits, and $\mathcal{L}_{\text{Dice}}$ excludes background (`include_background=False`, `smooth_nr=1e-5`, `smooth_dr=1e-5`). Native `bfloat16` autocasting is used for forward/backward throughput while holding loss and reduction computations in `float32` to avoid the `float16` overflow instability detected in early Phase 3 testing.

### 5.2 Federated Optimization Baselines (FedAvg, FedProx, Corrected SCAFFOLD, FedBN Audit)

Let $\theta^t \in \mathbb{R}^d$ denote the broadcast global parameters at communication round $t \in \{1,\dots,T\}$, $\theta_k^t$ the local parameters after 1 local epoch on client $k \in \mathcal{S}^t$ with $n_k$ training scans, and $\Delta_k^t = \theta_k^t - \theta^t$ the resulting client parameter update.

1. **FedAvg [11]:** Aggregates updates strictly in proportion to sample count prior $p_k = n_k / \sum_{j \in \mathcal{S}^t} n_j$:
   $$\theta^{t+1} = \theta^t + \sum_{k \in \mathcal{S}^t} p_k \Delta_k^t \tag{2}$$

2. **FedProx [12]:** Adds an explicit proximal $L_2$ penalty to each client objective during local training (`proximal_mu = 0.01`):
   $$\mathcal{L}_{\text{FedProx},k}(w) = \mathcal{L}_k(w) + \frac{\mu}{2} \|w - \theta^t\|_2^2 \tag{3}$$

3. **Corrected Option-II SCAFFOLD [13]:** Following the Phase 4 audit—which established that inserting SCAFFOLD control-variate drifts into raw gradients before `AdamW` distorts adaptive first and second moments—NEUROVERSE applies Option-II drift correction directly in **parameter update space** after each `AdamW` step (`drift_clamp = 2.0`):
   $$w^{(s+1)} \leftarrow \text{AdamW}\!\left(w^{(s)}, \nabla \mathcal{L}_k(w^{(s)})\right) - \eta_l \, \text{clip}(c^t - c_k^t, -2.0, 2.0) \tag{4}$$
   At the end of $K_{\text{steps},k}$ local optimizer steps starting from $\theta^t$ and ending at $y_k = \theta_k^t$, client control variates update via Option II:
   $$c_k^{t+1} = c_k^t - c^t + \frac{\theta^t - \theta_k^t}{K_{\text{steps},k}\,\eta_l}, \qquad c^{t+1} = c^t + \frac{1}{N} \sum_{k \in \mathcal{S}^t} (c_k^{t+1} - c_k^t) \tag{5}$$
   where $N=5$ in Phase 6 and $N=6$ in Phase 8.

4. **FedBN Audit Finding [14]:** Phase 4 demonstrated that FedBN requires `BatchNorm3d` (`148` keys, `12,876,529` parameters) whereas the Neuroverse reference architecture uses `InstanceNorm3d` (`12,872,425` parameters). Because normalization choice itself strongly alters multi-contrast MRI segmentation, Phase 6 & 8 exclude `FedBN` from mixed-backbone comparisons rather than confounding aggregation effects with normalization differences.

![Federated Client-Server Workflow](figures/diag2_federated_client_server_workflow.png)
*Figure 4: Step-by-step client–server communication workflow within each NEUROVERSE round ($t = 1 \dots 10$), highlighting zero raw-MRI transmission and domain-balanced checkpoint selection.*

### 5.3 Zero-Overhead Server Reliability Assessment (`reliability.py`)

Before any reweighting or aggregation occurs, the server screens each submitted update $\Delta_k^t$ for numerical integrity (`torch.isfinite`); non-finite or zero-sample updates receive $R_k^t = 0$. Across all numerically valid updates $\mathcal{V}^t$, the server computes a coordinate-wise median reference update $\tilde{\Delta}^t = \text{median}_{j \in \mathcal{V}^t}(\Delta_j^t)$ and three bounded signals (`eta = (0.50, 0.30, 0.20)`):

- **Directional Alignment (`eta_align = 0.50`):**
  $$c_{\text{med},k}^t = \cos\!\left(\Delta_k^t, \tilde{\Delta}^t\right), \qquad s_{\text{align},k}^t = \text{clip}\!\left(\frac{c_{\text{med},k}^t + 1}{2},\, 0,\, 1\right) \tag{6}$$
- **Normalized Magnitude Consistency (`eta_norm = 0.30`, `tau_norm = 1.8`, `sigma_norm = 1.2`):** With $r_k^t = \|\Delta_k^t\|_2 / \text{median}_{j \in \mathcal{V}^t} \|\Delta_j^t\|_2$,
  $$s_{\text{norm},k}^t = \exp\!\left(-\frac{1}{2} \left(\frac{\max(0,\, r_k^t - \tau_{\text{norm}})}{\sigma_{\text{norm}}}\right)^2 \right) \tag{7}$$
- **Temporal Consistency (`eta_temp = 0.20`):** Comparing $\Delta_k^t$ against the client's previous round update $\Delta_k^{t-1}$ (`1.0` at $t=1$),
  $$s_{\text{temp},k}^t = \text{clip}\!\left(\frac{\cos(\Delta_k^t, \Delta_k^{t-1}) + 1}{2},\, 0,\, 1\right) \tag{8}$$

Updates showing explicit adversarial reversal against the median consensus (`len(valid) >= 3` and $c_{\text{med},k}^t < -0.15$) are hard-zeroed; otherwise the reliability score and truncated linear gate (`tau_rel = 0.25`) are computed as:

$$R_k^t = \begin{cases} 0, & \text{if } |\mathcal{V}^t| \ge 3 \text{ and } c_{\text{med},k}^t < -0.15, \\ \text{clip}(0.50\,s_{\text{align},k}^t + 0.30\,s_{\text{norm},k}^t + 0.20\,s_{\text{temp},k}^t,\, 0,\, 1), & \text{otherwise}, \end{cases} \tag{9}$$

$$g(R_k^t) = \text{clip}\!\left(\frac{R_k^t - \tau_{\text{rel}}}{1 - \tau_{\text{rel}}},\, 0,\, 1\right) \tag{10}$$

Crucially, Equations (6)–(10) depend exclusively on parameter deltas already transmitted in FedAvg, incurring **zero extra communication bytes** and **zero client-side MC sampling overhead**.

### 5.4 Predictive Uncertainty and Client Difficulty Estimation (`difficulty.py`)

To quantify client segmentation difficulty without exposing patient scans to the server, `DDPF-Neuro` executes $M=5$ Monte Carlo Dropout passes (`p=0.1` active dropout in inference mode, up to `10` local training batches per round) on $\theta^t$ and measures region-weighted mean predictive voxel entropy across foreground voxels:

$$u_{\text{raw},k}^t = 0.25\,\bar{H}_{\text{WT}} + 0.35\,\bar{H}_{\text{TC}} + 0.40\,\bar{H}_{\text{ET}} \tag{11}$$

Simultaneously, the client records its epoch mean Dice+CE loss $l_{\text{raw},k}^t$ and hard-core voxel ratio $r_{\text{raw},k}^t = |\text{NCR/NET} \cup \text{ET}| / \max(1, |\text{WT}_{\text{fg}}|)$. Notice that only **three scalar summaries** $(u_{\text{raw},k}^t, l_{\text{raw},k}^t, r_{\text{raw},k}^t)$ are uploaded to the server. Using cohort-wide min-max normalization across participating clients (`eps = 1e-8`), the server forms the cohort-normalized difficulty score:

$$D_k^t = \text{minmax}\!\left(0.50\,\hat{u}_k^t + 0.30\,\hat{l}_k^t + 0.20\,\hat{r}_k^t\right) \in [0, 1] \tag{12}$$

Note that difficulty is **strictly decoupled** from reliability: a client with small enhancing core or domain-shifted noisy images (`C6`) receives high $D_k^t$ without sacrificing its reliability $R_k^t$ unless its gradients point maliciously opposite to the cohort median.

### 5.5 Update and Bottleneck Representation Diversity Estimation (`diversity.py`)

Distributional diversity $\Psi_k^t$ combines update-direction complementarity on decoder parameters (weight `0.70`) with 2-Wasserstein Gaussian moment divergence in the U-Net bottleneck latent space (weight `0.30`, `320`-channel spatial average pooling L2-normalized to $\tilde{\mathbf{z}} \in \mathbb{R}^{320}$, transmitting `1,280`-byte mean and variance summary vectors with zero raw image leakage):

$$\psi_{\text{upd},k}^t = 1 - \frac{\sum_{j \neq k} n_j \max\!\left(0,\, \cos(\delta_{\text{rep},k}^t, \delta_{\text{rep},j}^t)\right)}{\sum_{j \neq k} n_j}, \qquad d_{W2,k}^t = \frac{\sum_{j \neq k} n_j \frac{1}{C} \sum_{c=1}^{C} \left[(\mu_{k,c}-\mu_{j,c})^2 + (\sigma_{k,c}-\sigma_{j,c})^2\right]}{\sum_{j \neq k} n_j} \tag{13}$$

$$\Psi_k^t = \text{minmax}\!\left(0.70\,\text{minmax}(\psi_{\text{upd},k}^t) + 0.30\,\text{minmax}(d_{W2,k}^t)\right) \in [0, 1] \tag{14}$$

### 5.6 Evolution of Aggregation Rules: From Phase 6 `v1` to Phase 8 `DDPF-Lite` and `DDPF-Neuro v2 R1`

Phase 6 **`DDPF-Neuro v1`** combined priors statically using $\alpha_D = 0.25, \alpha_\Psi = 0.20$:
$$m_k^t = g(R_k^t)\left[0.55\,p_k + 0.25\,\hat{d}_k^t + 0.20\,\hat{\psi}_k^t\right], \qquad \mathbf{w}^t = \Pi_{\Delta_{[0.08, 0.40]}}\!\left(\frac{\mathbf{m}^t}{\sum_j m_j^t}\right) \tag{15}$$
where $\hat{d}_k^t = D_k^t / \sum_j D_j^t$ and $\hat{\psi}_k^t = \Psi_k^t / \sum_j \Psi_j^t$, followed by Euclidean projection onto the bounded simplex $[0.08, 0.40]$. While `v1` defended well against faults, Phase 7 identified two structural defects under clean quantity skew: (i) reallocating `45%` of total weight away from sample counts inflated noisy small clients regardless of sample efficiency, and (ii) the upper cap $w_{\max} = 0.40$ artificially restricted large clean institutions in skewed cohorts.

Phase 8 therefore evaluated two principled successors (`federated/phase8/aggregation.py`):
- **DDPF-Lite (Parsimonious Baseline):** Eliminates difficulty/diversity terms and `[w_min, w_max]` caps entirely, gating exact sample priors purely by server reliability:
  $$m_k^t = g(R_k^t)\,p_k, \qquad w_k^t = \frac{m_k^t}{\sum_{j \in \mathcal{V}^t} m_j^t} \tag{16a}$$
- **DDPF-Neuro v2 R1 (Mean-Centered Residual Uplift):** Restores sample-size scaling as the multiplicative backbone and perturbs weights smoothly using mean-centered difficulty ($D_k^t - \bar{D}^t$) and diversity ($\Psi_k^t - \bar{\Psi}^t$) residuals (`beta_D = beta_Psi = 0.15`, bounded floor `0.10`, wide simplex `[0.02, 0.70]`):
  $$m_k^t = g(R_k^t)\,p_k\,\max\!\left(0.10,\; 1 + 0.15\,(D_k^t - \bar{D}^t) + 0.15\,(\Psi_k^t - \bar{\Psi}^t)\right), \qquad \mathbf{w}^t = \Pi_{\Delta_{[0.02, 0.70]}}\!\left(\frac{\mathbf{m}^t}{\sum_j m_j^t}\right) \tag{16b}$$
  If all clients fail reliability ($g(R_k^t)=0$), the server preserves $\theta^{t+1} = \theta^t$ rather than corrupting global weights. If diagnostics are missing, `v2 R1` defaults safely to neutral `0.5` ($D_k^t - \bar{D}^t = 0$).

![DDPF Variant Comparison](figures/diag3_ddpf_aggregation_mechanism.png)
*Figure 5: Mathematical refinement from Phase 6 static mixture `v1` to Phase 8 `DDPF-Lite` and mean-centered residual `DDPF-Neuro v2 R1`.*

### 5.7 Ditto Client-Side Personalization (`personalization.py`)

Once federated training selects the optimal validation-frozen global consensus $\theta^*$, each eligible site derives a personalized model $\phi_k$ locally (`local_steps = 15`, `lr = 2.5e-4`, `mu_pers = 0.05`, `blend_gamma = 1.0`) starting from $\phi_k^{(0)} = \theta^*$:

$$\min_{\phi_k}\; \mathcal{L}_k(\phi_k) + \frac{\mu_{\text{pers}}}{2}\|\phi_k - \theta^*\|_2^2 \tag{17}$$

Evaluating $\phi_k$ strictly on client-matched held-out data quantifies when local adaptation meaningfully improves site-level utility without overfitting small local validation pools.

---

## Section 6 — Experimental Setup and Verification Protocol

### 6.1 Hardware, Software Stack, and Resource Discipline

All experiments ran on Ubuntu Linux (`32 GB` system RAM) accelerated by a single **NVIDIA RTX 5060 Laptop GPU** (`~7.5–8.0 GB` VRAM) inside the isolated `fast_gpu` Conda environment (`PyTorch`, `MONAI`, `Flower 1.30.0`, `Ray`, `SciPy`, `Scikit-learn`, `Nibabel`, `Matplotlib`). Because `96 x 96 x 96` patch training consumes `~0.70–0.93 GB` peak VRAM per `3D U-Net` client (`~2.92 GB` for centralized `SegResNet`), Flower/Ray simulated federated clients sequentially on GPU (`~1` client at a time on GPU) without OOM failures, maintaining a `>= 5 GB` disk safety guard (`~34 GB` free post-Phase 8).

### 6.2 Shared Hyperparameters Across Baselines and DDPF Variants

To guarantee apples-to-apples comparisons:
- **Training Horizon:** `15` epochs for Phase 3 centralized upper bounds; **`10` federated communication rounds** $\times$ `1` local epoch per round for all Phase 6 and Phase 8 federated experiments (`max_grad_norm = 1.0`, `AdamW`, cosine/constant learning rate `5e-4` with weight decay `1e-5`, foreground/background patch sampling `pos=2, neg=1`).
- **Validation & Model Selection:** Phase 6 selected $\theta^*$ using `BraTS 2021` `Val` (`n=187`). Phase 8 introduced **domain-balanced macro validation** evaluated at rounds `5` and `10`:
  $$\text{Val}_{\text{macro}} = 0.5\,\text{Val}_{\text{BraTS21}}(n=187) + 0.5\,\text{Val}_{\text{Africa\_Glioma}}(n=14) \tag{18}$$
  Held-out test cohorts (`BraTS21 Test n=188`, `Africa_Glioma n=24`, `Africa_OtherNeoplasms n=13`, `Africa_All_CNS n=37`) **never influenced training, weight updates, or checkpoint selection**.

### 6.3 Evaluation Metrics and Empty-Region Conventions

Segmentation quality is evaluated per patient using whole-volume sliding-window inference (`96 x 96 x 96` patches, `overlap = 0.25`) across `WT`, `TC`, and `ET` for **Dice score**, **IoU**, **Precision**, **Recall**, and **95th-percentile Hausdorff Distance (HD95, mm)**. Empty-region handling sets `Dice = 1.0, HD95 = 0.0` when both prediction and ground truth are empty for a region, and `Dice = 0.0` (excluding non-finite mismatch cases cleanly from `HD95` means with explicit `empty_mismatch_cases` counts) when only one is empty. Calibration reports `15`-bin **ECE** and voxel-level **Brier score** (`max_voxels` subsampling documented in script logs), plus `M=5` MC Dropout **AUROC** and Spearman uncertainty–error correlation. Communication cost explicitly separates exact `bytes`, binary `MiB` ($2^{20}$), and decimal `MB` ($10^6$).

### 6.4 Statistical Testing Protocol and Pre-Registered Hypotheses

For the Phase 8 Track 2 primary benchmark (`combined_non_iid`, seeds `42, 43, 44`), three seeds yield `mean`, `std`, and $t$-based `95%` confidence intervals, while paired per-patient segmentation metrics averaged across the three seeds ($n=188$ BraTS 2021, $n=24$ `Africa_Glioma`, $n=37$ `Africa_All_CNS`) undergo paired two-sided $t$-tests, non-parametric **Wilcoxon signed-rank tests**, paired Cohen's $d$, Cliff's $\delta$, and **Holm–Bonferroni step-down correction** across our two pre-registered primary hypotheses:
- **Primary Hypothesis H1:** `DDPF-Lite` vs `FedAvg` (`H1_primary`) across both `Mean Dice` and `HD95`.
- **Primary Hypothesis H2:** `DDPF-Neuro v2 R1` vs `DDPF-Lite` (`H2_primary`).
Secondary comparisons (`FedAvg` vs `Local-Only C6`, `FedProx`, `SCAFFOLD`, and `DDPF-Neuro v2 R1` vs `FedAvg`) carry separate Holm adjustments within each family.

---

## Section 7 — Experimental Results

### 7.1 Centralized Segmentation Baselines and Cross-Domain Zero-Shot Transfer (Phase 3 + Track 1)

Centralized upper-bound models trained for `15` epochs on all `876` pooled BraTS 2021 training patients define reference ceilings and expose immediate external generalization gaps when tested zero-shot on BraTS-Africa:

| Model (Seed 42) | Params | Train Time (s) | Peak VRAM (GB) | B21 Val Dice | B21 Test Dice (WT / TC / ET) | B21 Test HD95 | Africa Glioma Zero-Shot (`n=24`) | Africa All-CNS Zero-Shot (`n=37`) | Africa OtherNeoplasms (`n=13`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **3D U-Net** (`InstanceNorm3d`) | `12,872,425` | `864.49` | `0.929` | `0.8588` | **`0.8660`** (`0.9062 / 0.8755 / 0.8163`) | `11.64` | **`0.8610`** | **`0.8231`** | `0.7531` |
| **SegResNet** | `18,791,940` | `4,549.45` | `2.918` | `0.8777` | **`0.8831`** (`0.9208 / 0.8902 / 0.8383`) | `8.70` | **`0.8662`** | **`0.8443`** | `0.8040` |

*Table 5 (Manifest Table 4): Centralized 15-epoch baselines on BraTS 2021 and zero-shot generalization on canonical LPS BraTS-Africa cohorts (`tables/table4_phase3_centralized_baselines.csv`).*

On `Glioma_only` (`n=24`), centralized `3D U-Net` transfers remarkably cleanly once `RAS -> LPS` orientation is canonicalized (`0.8610` vs `0.8660` internal, only `-0.0050` drop), whereas `OtherNeoplasms` (`n=13`) suffers a sharp `-0.1129` Mean Dice drop (`0.7531`) and `23.82 mm` HD95, pulling `All_CNS` down to `0.8231`. `SegResNet` shows stronger out-of-pathology robustness (`0.8040` on `OtherNeoplasms`), but requires `5.26x` longer wall time (`4,549.45 s` vs `864.49 s`) and `3.14x` higher peak VRAM (`2.918 GB`), confirming `3D U-Net` as the optimal common backbone for extensive multi-seed FL experimentation on an `8 GB` GPU.

### 7.2 Phase 6 Intra-Domain Five-Client Evaluation (`C1–C5`, BraTS 2021)

#### 7.2.1 Matched Five-Scenario Comparison (`FedAvg`, `FedProx`, `Corrected SCAFFOLD`, `DDPF-Neuro v1`)

| Scenario | Seeds ($n$) | FedAvg Global Dice (Worst) | FedProx Global Dice (Worst) | Corrected SCAFFOLD Dice (Worst) | DDPF-Neuro v1 Global Dice (Worst) | Mean HD95 (FedAvg / DDPF v1) |
| :--- | :---: | :--- | :--- | :--- | :--- | :---: |
| **`iid`** | `1` | `0.7886` (`0.6886`) | `0.7869` (`0.6856`) | `0.7959` (`0.7322`) | **`0.8041`** (`0.7715`) | `29.45` / **`21.87`** |
| **`quantity_skew`** | `1` | **`0.8098`** (`0.7218`) | `0.7907` (`0.7510`) | `0.7959` (`0.7432`) | `0.7977` (**`0.7974`**) | **`25.36`** / `28.32` |
| **`region_skew`** | `1` | **`0.7934`** (`0.7046`) | `0.7753` (`0.7176`) | `0.7899` (**`0.7416`**) | `0.7920` (`0.7214`) | **`29.32`** / `29.50` |
| **`tumour_burden_skew`** | `3` | `0.7798 ± 0.0145` (`0.6858`) | `0.7748 ± 0.0110` (`0.6700`) | `0.7741 ± 0.0079` (`0.6755`) | **`0.7810 ± 0.0129`** (**`0.7134`**) | `33.22` / **`32.91`** |
| **`combined_non_iid`** | `3` | **`0.8199 ± 0.0060`** (`0.7504`) | `0.8081 ± 0.0021` (`0.7278`) | `0.8069 ± 0.0097` (`0.7198`) | `0.8161 ± 0.0118` (**`0.7628`**) | **`21.12`** / `21.87` |

*Table 6: Phase 6 matched five-client (`C1–C5`) evaluation showing global test Mean Dice, worst-client Dice in parentheses, and HD95 (`tables/phase6_matched_multiseed_summary.csv`). Note: in all multi-seed comparisons, `n=3` paired Wilcoxon tests fail significance after Holm correction (`min p_holm = 0.299`).*

![Phase 6 Matched Comparison](figures/phase6_matched_comparison.png)
*Figure 6: Phase 6 global and worst-client Mean Dice across all five BraTS 2021 scenarios (`phase6_matched_comparison.png`).*

#### 7.2.2 Phase 6 Component Ablation and Failure Diagnosis of `DDPF-Neuro v1`

| Variant (`combined_non_iid`, `seed=42`) | Global Test Mean Dice | WT / TC / ET Dice | Mean HD95 | Client Eval Mean Dice | Worst-Client Dice | Client Std |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full `DDPF-Neuro v1`** | `0.8064` | `0.8603 / 0.8018 / 0.7572` | `25.32` | `0.7797` (Ditto) | `0.7354` | `0.0295` |
| **w/o Difficulty (Component A)** | `0.8124` | `0.8657 / 0.8088 / 0.7626` | `22.33` | `0.7813` (Ditto) | `0.7353` | `0.0299` |
| **w/o Reliability (Component B)** | `0.8067` | `0.8605 / 0.8019 / 0.7577` | `24.69` | `0.7754` (Ditto) | `0.7282` | `0.0313` |
| **w/o Diversity (Component C)** | `0.8098` | `0.8635 / 0.8051 / 0.7609` | `24.06` | `0.7843` (Ditto) | `0.7452` | `0.0280` |
| **w/o Adaptive Agg (Component D — clean sample weights)** | **`0.8180`** | **`0.8698 / 0.8162 / 0.7680`** | **`20.48`** | **`0.7873`** (Ditto) | **`0.7455`** | `0.0273` |
| **w/o Personalization (Global eval across client cohorts)** | `0.8064` | `0.8603 / 0.8018 / 0.7572` | `25.32` | `0.7566` (Global) | `0.6891` | `0.0440` |
| **Multiplicative Naive Aggregation** | `0.7982` | `0.8531 / 0.7911 / 0.7504` | `25.42` | `0.7696` (Ditto) | `0.7362` | **`0.0257`** |

*Table 7: Phase 6 ablation on `combined_non_iid` (`seed=42`, `tables/phase6_component_ablations.csv`). Removing Component D's heuristic `v1` reweighting (`w/o Adaptive Agg`) yields `+0.0116` global Dice and `-4.84 mm` HD95, directly motivating the Phase 7/8 `DDPF-Lite` and `v2 R1` reformulations.*

![Phase 6 Component Ablation](figures/phase6_component_ablation.png)
*Figure 7: Phase 6 ablation demonstrating that `v1` adaptive reweighting hurt clean `combined_non_iid` convergence compared to clean FedAvg weights (`w/o Adaptive Agg`), while Ditto personalization narrowed client variance.*

#### 7.2.3 Phase 6 Simulated Corruption, Fault Tolerance, and Uncertainty–Error Correlation

| Fault / Uncertainty Experiment (`combined_non_iid`, `seed=42`) | Method | Global Test Mean Dice | Mean HD95 | Client Eval Mean (Worst) | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Sign-Flip Attack (`C4` at R2,4,6,8)** | `FedAvg` | `0.7804` | `30.22` | `0.7161` (`0.6650`) | Unfiltered negative gradients degrade consensus |
| **Sign-Flip Attack (`C4` at R2,4,6,8)** | `DDPF v1 w/o Rel` | `0.7468` | `39.36` | `0.7182` (`0.6617`) | Difficulty/diversity without gating amplifies poison |
| **Sign-Flip Attack (`C4` at R2,4,6,8)** | **`DDPF-Neuro v1`** | **`0.7939`** | **`28.09`** | **`0.7611` (`0.7088`)** | Reliability gate assigns `R_4 = 0`, blocking attack |
| **Gaussian Noise (`C4` at R2,4,6,8, `sigma=0.5`)** | `FedAvg` | `0.7605` | `34.62` | `0.7326` (`0.6990`) | High-variance updates corrupt averaged layers |
| **Gaussian Noise (`C4` at R2,4,6,8, `sigma=0.5`)** | `DDPF v1 w/o Rel` | `0.7479` | `35.32` | `0.7328` (`0.7075`) | Ungated weighting fails to suppress noise |
| **Gaussian Noise (`C4` at R2,4,6,8, `sigma=0.5`)** | **`DDPF-Neuro v1`** | **`0.7988`** | **`25.37`** | **`0.7722` (`0.7423`)** | Norm-ratio attenuation limits noisy drift (`+0.0383`) |
| **Client Outage (`C1,C3` offline R2,4,6,8)** | `FedAvg` / `DDPF v1` | `0.8124` / **`0.8130`** | `22.85` / **`22.04`** | `0.7690` / **`0.7860`** | Comparable consensus; higher worst-client Ditto |
| **Unequal Participation (`fraction=0.6`)** | `FedAvg` / `DDPF v1` | **`0.8028`** / `0.7955` | `21.85` / **`21.67`** | `0.7614` / **`0.7676`** | FedAvg retains higher global Dice |

*Table 8: Phase 6 stress tests under simulated update poisoning and partial availability (`tables/phase6_robustness_results.csv`). Caveat: stress tests were executed in Phase 6 (`5` BraTS21 clients) and not re-run in the `6`-client Phase 8 federation.*

| Method (`combined_non_iid`, `n=188`, `M=5`) | ECE Mean (± Std) | Brier Mean (± Std) | Voxel Error AUROC (Entropy / MI) | Spearman Correlation (WT / TC / ET / Overall Entropy vs Error) |
| :--- | :---: | :---: | :---: | :---: |
| **`FedAvg`** | **`0.1892 ± 0.1627`** | **`0.4249 ± 0.3037`** | **`0.8041` / `0.7936`** | `0.8270 / 0.8874 / 0.8400 / 0.7841` |
| **`FedProx`** | `0.1962 ± 0.1667` | `0.4451 ± 0.3092` | `0.7882` / `0.7722` | `0.8439 / 0.9006 / 0.8421 / 0.7993` |
| **`Corrected SCAFFOLD`** | `0.2021 ± 0.1618` | `0.4552 ± 0.2990` | `0.7854` / `0.7742` | `0.8332 / 0.8875 / 0.8408 / 0.7986` |
| **`DDPF-Neuro v1`** | `0.1978 ± 0.1678` | `0.4425 ± 0.3098` | `0.7965` / `0.7852` | `0.8267 / 0.8925 / 0.8428 / 0.7890` |

*Table 9: Phase 6 MC Dropout (`M=5`, `p=0.1`) uncertainty–error correspondence and calibration on held-out BraTS 2021 (`tables/phase6_reliability_calibration.csv`). Strong rank correlation (`0.784–0.901`) validates entropy as a localized difficulty proxy, though raw `ECE` (`~0.19–0.20`) shows uncalibrated confidence.*

![Phase 6 Robustness and Calibration](figures/phase6_robustness_stress.png)
*Figure 8: Phase 6 robustness under simulated sign-flip and Gaussian attacks, demonstrating reliability gating necessity.*

![Phase 6 Calibration](figures/phase6_reliability_calibration.png)
*Figure 9: Phase 6 predictive entropy–error correlation and voxel error detection AUROC (`~0.79–0.80`) on BraTS 2021 test scans.*

---

### 7.3 Phase 8 Track 1: Zero-Shot Transfer of BraTS 2021 Federated Checkpoints to BraTS-Africa

Evaluating Phase 6 five-client `combined_non_iid` checkpoints (`3` seeds: `42, 43, 44`) without any African training scans (`zeroshot`) establishes the federated pre-adaptation baseline:

| FL Family (3 Seeds, Phase 6 B21 Only) | Cohort | Mean Dice Mean (± Std) | WT / TC / ET Dice | Mean HD95 | ECE Mean | Brier Mean |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`FedAvg`** | `Glioma_only` (`n=24`) | **`0.8096 ± 0.0125`** | `0.8764 / 0.7907 / 0.7617` | **`15.44`** | **`0.2043`** | **`0.4720`** |
| **`Corrected SCAFFOLD`** | `Glioma_only` (`n=24`) | `0.8028 ± 0.0048` | `0.8712 / 0.7813 / 0.7557` | `17.72` | `0.2137` | `0.4947` |
| **`DDPF-Neuro v1`** | `Glioma_only` (`n=24`) | `0.7996 ± 0.0054` | `0.8726 / 0.7787 / 0.7477` | `15.83` | `0.2140` | `0.4910` |
| **`FedProx`** | `Glioma_only` (`n=24`) | `0.7976 ± 0.0127` | `0.8732 / 0.7665 / 0.7532` | `17.65` | `0.2185` | `0.5045` |
| **`FedAvg`** | `All_CNS` (`n=37`) | **`0.7757 ± 0.0082`** | `0.8463 / 0.7390 / 0.7418` | **`18.04`** | **`0.2369`** | **`0.5257`** |
| **`FedAvg`** | `OtherNeoplasms` (`n=13`) | **`0.7131 ± 0.0060`** | `0.7907 / 0.6434 / 0.7051` | **`22.86`** | **`0.2971`** | **`0.6248`** |

*Table 10: Phase 8 Track 1 multi-seed zero-shot transfer from five-client BraTS 2021 federated consensus models onto held-out BraTS-Africa cohorts (`tables/phase8_track1_zeroshot_multiseed.csv`).*

![Phase 8 Track 1 Zero-Shot Domain Gap](figures/fig1_track1_zeroshot_domain_gap.png)
*Figure 10: Track 1 zero-shot evaluation highlighting mild adult glioma domain drop (`~0.01` vs internal FL) versus sharp `-0.097` drop on unseen `OtherNeoplasms` (`fig1_track1_zeroshot_domain_gap.png`).*

---

### 7.4 Phase 8 Track 2: Six-Client Cross-Domain Federation (`C1–C5` + `C6`, 3 Seeds) & Statistical Tests

Training across all six clients (`C1–C5` BraTS 2021 under `combined_non_iid` + `C6` Nigerian glioma training cases, $n=57$, seeds `42, 43, 44`) yields the primary Phase 8 cross-domain comparison:

| Algorithm (6 Clients, 3 Seeds) | BraTS21 Test (`n=188`) Mean Dice [95% CI] | B21 HD95 | Africa Glioma (`n=24`) Mean Dice [95% CI] | Africa WT / TC / ET | Africa Glioma HD95 | Africa All-CNS (`n=37`) Mean Dice [95% CI] | C6 Ditto Pers (`n=24`) Dice (HD95) |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- | :--- |
| **`FedAvg (6C)`** | **`0.8132 ± 0.0062`** `[0.7977, 0.8286]` | `23.12` | **`0.8164 ± 0.0004`** `[0.8153, 0.8175]` | `0.8745 / 0.8013 / 0.7733` | **`15.23`** | **`0.7814 ± 0.0029`** `[0.7741, 0.7887]` | `—` |
| **`DDPF-Lite (6C)`** | **`0.8132 ± 0.0096`** `[0.7893, 0.8371]` | `23.17` | `0.8159 ± 0.0018` `[0.8114, 0.8204]` | `0.8752 / 0.8006 / 0.7718` | `16.27` | `0.7813 ± 0.0036` `[0.7724, 0.7902]` | **`0.8114 ± 0.0046`** (`27.38`) |
| **`DDPF-Neuro v2 R1 (6C)`** | `0.8125 ± 0.0067` `[0.7960, 0.8290]` | **`23.06`** | `0.8144 ± 0.0012` `[0.8114, 0.8174]` | `0.8752 / 0.7981 / 0.7699` | `16.82` | `0.7801 ± 0.0023` `[0.7745, 0.7857]` | `0.8096 ± 0.0032` (`27.97`) |
| **`Corrected SCAFFOLD (6C)`** | `0.8037 ± 0.0063` `[0.7881, 0.8193]` | `24.18` | `0.8124 ± 0.0095` `[0.7887, 0.8361]` | `0.8763 / 0.7908 / 0.7700` | `17.13` | `0.7789 ± 0.0042` `[0.7685, 0.7894]` | `—` |
| **`FedProx (6C, mu=0.01)`** | `0.7995 ± 0.0102` `[0.7742, 0.8248]` | `26.41` | `0.8051 ± 0.0057` `[0.7909, 0.8193]` | `0.8735 / 0.7792 / 0.7626` | `16.65` | `0.7704 ± 0.0054` `[0.7570, 0.7838]` | `—` |
| **`Local-Only C6` (`n=57`)** | `0.5835 ± 0.0568` `[0.4424, 0.7246]` | `64.82` | `0.7457 ± 0.0131` `[0.7131, 0.7784]` | `0.8169 / 0.6888 / 0.7315` | `31.99` | `0.7303 ± 0.0103` `[0.7048, 0.7558]` | `0.7457 ± 0.0131` (`31.99`) |

*Table 11: Phase 8 Track 2 six-client cross-domain benchmark across three seeds (`42, 43, 44`, `tables/phase8_track2_multiseed_summary.csv`).*

![Phase 8 Track 2 Cross-Domain Comparison](figures/fig2_track2_cross_domain_comparison.png)
*Figure 11: Track 2 three-seed cross-domain comparison demonstrating equivalence of `FedAvg`, `DDPF-Lite`, and `DDPF-Neuro v2 R1`, clear superiority over `Local-Only C6`, and modest lag of `FedProx` (`fig2_track2_cross_domain_comparison.png`).*

#### Formal Statistical Hypothesis Testing (`H1`, `H2`, and Secondary Comparisons)

| Evaluation Domain | Comparison ID | Pair (A vs B) | Metric | Diff (A − B) [95% CI] | Uncorr. Wilcoxon $p$ | Holm $p$ | Paired Cohen's $d$ | Cliff's $\delta$ | Holm Sig. ($\alpha=0.05$) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Africa_Glioma_n24`** | **`H1_primary`** | `DDPF-Lite` vs `FedAvg` | `mean_dice` | `-0.0005` `[-0.0022, +0.0011]` | `0.4061` | `0.4061` | `-0.123` | `-0.010` | **False** |
| **`Africa_Glioma_n24`** | **`H2_primary`** | `DDPF-v2 R1` vs `DDPF-Lite` | `mean_dice` | `-0.0015` `[-0.0046, +0.0014]` | `0.0691` | `0.1382` | `-0.184` | `-0.024` | **False** |
| **`Africa_AllCNS_n37`** | **`H1_primary`** | `DDPF-Lite` vs `FedAvg` | `mean_dice` | `-0.0001` `[-0.0016, +0.0014]` | `0.1326` | `0.2651` | `-0.032` | `-0.014` | **False** |
| **`Africa_AllCNS_n37`** | **`H2_primary`** | `DDPF-v2 R1` vs `DDPF-Lite` | `mean_dice` | `-0.0011` `[-0.0035, +0.0009]` | `0.1448` | `0.2651` | `-0.161` | `-0.014` | **False** |
| **`BraTS21_Test_n188`** | **`H1_primary`** | `DDPF-Lite` vs `FedAvg` | `mean_dice` | `0.0000` `[-0.0007, +0.0008]` | `0.9957` | `0.9957` | `+0.007` | `+0.0003` | **False** |
| **`BraTS21_Test_n188`** | **`H2_primary`** | `DDPF-v2 R1` vs `DDPF-Lite` | `mean_dice` | `-0.0007` `[-0.0018, +0.0003]` | `0.3677` | `0.7354` | `-0.100` | `+0.0011` | **False** |
| **`Africa_Glioma_n24`** | Secondary | `FedAvg (6C)` vs `Local-Only C6` | `mean_dice` | **`+0.0706`** `[+0.0501, +0.0952]` | `6.56e-06` | **`3.93e-05`** | **`+1.207`** | `+0.455` | **True** |
| **`Africa_AllCNS_n37`** | Secondary | `FedAvg (6C)` vs `Local-Only C6` | `mean_dice` | **`+0.0511`** `[+0.0306, +0.0710]` | `5.03e-06` | **`3.02e-05`** | **`+0.808`** | `+0.328` | **True** |
| **`Africa_Glioma_n24`** | Secondary | `FedAvg` vs `FedProx` | `mean_dice` | `+0.0113` `[+0.0062, +0.0167]` | `4.94e-04` | **`0.0025`** | `+0.843` | `+0.104` | **True** |
| **`BraTS21_Test_n188`** | Secondary | `FedAvg` vs `FedProx` | `mean_dice` | `+0.0137` `[+0.0107, +0.0170]` | `3.66e-21` | **`1.83e-20`** | `+0.609` | `+0.078` | **True** |
| **`BraTS21_Test_n188`** | Secondary | `FedAvg` vs `SCAFFOLD` | `mean_dice` | `+0.0095` `[+0.0070, +0.0125]` | `1.80e-16` | **`7.21e-16`** | `+0.495` | `+0.055` | **True** |

*Table 12: Patient-level statistical validation combining per-patient means across seeds `42, 43, 44` (`tables/phase8_primary_hypotheses_holm.csv` and `tables/phase8_statistical_comparisons_full.csv`). Neither `H1` nor `H2` reaches statistical significance (`DDPF-Lite` vs `FedAvg` `|diff| <= 0.0005`; `DDPF-v2 R1` vs `DDPF-Lite` `|diff| <= 0.0015`), whereas six-client FL decisively outperforms `Local-Only C6`, `FedProx`, and `SCAFFOLD` on multiple endpoints.*

---

### 7.5 Phase 8 Track 3: Five-Scenario Heterogeneity Matrix and Client-Matched Personalization (`seed=42`)

| Scenario (`seed=42`) | Algorithm (6C) | Best Round | Val Macro Dice | B21 Test Dice (HD95) | Africa Glioma Dice (HD95) | Africa All-CNS Dice | C6 Ditto Pers Dice (HD95) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`iid`** | `FedAvg` / `DDPF-Lite` / `DDPF-v2 R1` | `5 / 5 / 5` | `0.7305 / 0.7325 / 0.7325` | `0.7640 / 0.7647 / 0.7640` | `0.7434 / 0.7428 / 0.7463` | `0.7395 / 0.7388 / 0.7428` | `— / 0.7875 / 0.7874` |
| **`quantity_skew`** | `FedAvg` / `DDPF-Lite` / `DDPF-v2 R1` | `10 / 10 / 10` | `0.7713 / 0.7708 / 0.7733` | `0.8137 / 0.8147 / 0.8168` | `0.8042 / 0.8020 / 0.8054` | `0.7760 / 0.7742 / 0.7760` | `— / 0.7966 / 0.7978` |
| **`tumour_burden_skew`** | `FedAvg` / `DDPF-Lite` / `DDPF-v2 R1` | `10 / 10 / 10` | `0.7503 / 0.7503 / 0.7493` | `0.7811 / 0.7804 / 0.7804` | `0.7812 / 0.7826 / 0.7767` | `0.7586 / 0.7596 / 0.7563` | `— / 0.7678 / 0.7663` |
| **`region_skew`** | `FedAvg` / `DDPF-Lite` / `DDPF-v2 R1` | `10 / 10 / 10` | `0.7560 / 0.7589 / 0.7553` | `0.7925 / 0.7948 / 0.7915` | `0.8040 / 0.8036 / 0.8029` | `0.7772 / 0.7771 / 0.7771` | `— / 0.8168 / 0.8169` |
| **`combined_non_iid`** | `FedAvg` / `DDPF-Lite` / `DDPF-v2 R1` | `10 / 10 / 10` | `0.7772 / 0.7756 / 0.7724` | `0.8103 / 0.8098 / 0.8077` | `0.8169 / 0.8168 / 0.8150` | `0.7848 / 0.7852 / 0.7827` | `— / 0.8070 / 0.8070` |

*Table 13: Phase 8 Track 3 single-seed (`seed=42`) cross-domain heterogeneity sweep (`tables/phase8_track3_matrix_summary.csv`). Critically, under **`quantity_skew`**, `DDPF-Neuro v2 R1` resolves Phase 6 `v1`'s performance drop completely (`0.8168` BraTS21 vs FedAvg `0.8137`; `0.8054` Africa Glioma vs FedAvg `0.8042`).*

Evaluating Ditto $\phi_k$ strictly against global consensus $\theta^*$ on client-matched cohorts reveals strong subgroup specificity:

| Scenario (`seed=42`) | Algorithm | `C1` $\Delta$ (Global $\rightarrow$ Pers) | `C2` $\Delta$ (Global $\rightarrow$ Pers) | `C3` $\Delta$ (Global $\rightarrow$ Pers) | `C4` $\Delta$ (Global $\rightarrow$ Pers) | `C5` $\Delta$ (Global $\rightarrow$ Pers) | `C6` Africa $\Delta$ (Global $\rightarrow$ Pers) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`tumour_burden_skew`** | `DDPF-Lite` | **`+0.1270`** (`0.5876 -> 0.7146`) | **`+0.0229`** (`0.7978 -> 0.8207`) | `-0.0098` (`0.8393 -> 0.8295`) | `-0.0006` | `-0.0029` | `-0.0148` (`0.7826 -> 0.7678`) |
| **`tumour_burden_skew`** | `DDPF-v2 R1` | **`+0.1223`** (`0.5900 -> 0.7123`) | **`+0.0220`** (`0.7979 -> 0.8199`) | `-0.0134` | `+0.0004` | `-0.0021` | `-0.0104` (`0.7767 -> 0.7663`) |
| **`region_skew`** | `DDPF-Lite` | **`+0.0347`** (`0.7117 -> 0.7464`) | `+0.0063` | **`+0.0618`** (`0.6467 -> 0.7085`) | `+0.0002` | `+0.0105` | **`+0.0132`** (`0.8036 -> 0.8168`) |
| **`region_skew`** | `DDPF-v2 R1` | **`+0.0378`** (`0.7081 -> 0.7459`) | `+0.0062` | **`+0.0687`** (`0.6408 -> 0.7095`) | `+0.0018` | `+0.0093` | **`+0.0140`** (`0.8029 -> 0.8169`) |
| **`combined_non_iid`** | `DDPF-Lite` | `+0.0029` | **`+0.0719`** (`0.6437 -> 0.7156`) | **`+0.0311`** (`0.7397 -> 0.7708`) | `+0.0054` | `-0.0054` | `-0.0098` (`0.8168 -> 0.8070`) |
| **`combined_non_iid`** | `DDPF-v2 R1` | `+0.0019` | **`+0.0740`** (`0.6378 -> 0.7118`) | **`+0.0369`** (`0.7353 -> 0.7722`) | `+0.0051` | `-0.0071` | `-0.0080` (`0.8150 -> 0.8070`) |

*Table 14: Client-matched Ditto personalization Dice shifts ($\Delta = \phi_k - \theta^*$) on eligible scenarios (`tables/phase8_track3_client_matched_pers.csv`). Disadvantaged, morphologically extreme sites (`C1` small burden `+0.127`, `C2` edema-heavy `+0.074`, `C3` NCR-heavy `+0.069`) gain substantially from Ditto adaptation, whereas dominant consensus-aligned sites (`C4, C5`) and low-sample `C6` in `combined_non_iid` (`-0.008` to `-0.010`) often match or prefer $\theta^*$.*

![Phase 8 Track 3 Heterogeneity and Personalization](figures/fig4_track3_heterogeneity_personalization.png)
*Figure 13: Track 3 global consensus trajectories across all five heterogeneity regimes and client-matched Ditto personalization gains (`fig4_track3_heterogeneity_personalization.png`).*

---

### 7.6 Phase 8 Track 4: Server Diagnostics for `C6`, Calibration, Nigerian Centre Equity, and Overhead

Across all **`140`** round-level diagnostic records logged for Nigerian client `C6` (across Track 2 multi-seed and Track 3 heterogeneity runs), **zero updates were rejected (`0 / 140` flagged below `tau_rel = 0.25`)**: `C6` reliability ranged tightly from **`0.7114` to `0.8703`**, minimum cosine alignment to the cohort median was **`+0.2565`**, and maximum relative norm ratio was **`0.9299`**. Under `DDPF-Neuro v2 R1`, the server automatically identified `C6` as the highest-difficulty (`D_6 in [0.927, 1.000]`) and most diverse (`Psi_6 in [0.665, 0.978]`) client, uplifting its aggregation weight relative to raw sample prior `0.0611`:

| Scenario (`seed=42`) | Algorithm | Client `C6` Reliability $R_6$ | `cos_med` | Norm Ratio | Difficulty $D_6$ | Diversity $\Psi_6$ | Sample Prior $p_6$ | Final Weight $w_6$ (Relative Uplift) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`iid`** | `DDPF-Lite` / `v2 R1` | `0.7551` / `0.7601` | `0.3500` / `0.3660` | `0.706` / `0.706` | `0.500` / **`1.000`** | `0.500` / **`0.960`** | `0.0611` | `0.0565` / **`0.0700`** (`+14.6%`) |
| **`quantity_skew`** | `DDPF-Lite` / `v2 R1` | `0.7676` / `0.7645` | `0.4017` / `0.3936` | `0.821` / `0.817` | `0.500` / **`0.960`** | `0.500` / **`0.836`** | `0.0611` | `0.0589` / **`0.0702`** (`+14.9%`) |
| **`tumour_burden_skew`** | `DDPF-Lite` / `v2 R1` | `0.7653` / `0.7676` | `0.3812` / `0.3872` | `0.695` / `0.702` | `0.500` / **`0.973`** | `0.500` / **`0.725`** | `0.0611` | `0.0577` / **`0.0670`** (`+9.7%`) |
| **`region_skew`** | `DDPF-Lite` / `v2 R1` | `0.7616` / `0.7611` | `0.3747` / `0.3719` | `0.710` / `0.708` | `0.500` / **`0.927`** | `0.500` / **`0.978`** | `0.0611` | `0.0576` / **`0.0687`** (`+12.4%`) |
| **`combined_non_iid`** | `DDPF-Lite` / `v2 R1` | `0.7661` / `0.7647` | `0.3872` / `0.3812` | `0.801` / `0.800` | `0.500` / **`0.947`** | `0.500` / **`0.665`** | `0.0611` | `0.0586` / **`0.0679`** (`+11.1%`) |

*Table 15: Mean server diagnostic trajectory for African hospital client `C6` across all five scenarios (`tables/phase8_c6_diagnostics_summary.csv`).*

![Phase 8 C6 Diagnostics](figures/fig3_ddpf_c6_diagnostics.png)
*Figure 12: Server diagnostics across clients `C1–C6` confirming `C6` maintains safe reliability (`> 0.71`) while receiving `+9.7%` to `+14.9%` mean-centered residual uplift under `DDPF-Neuro v2 R1` (`fig3_ddpf_c6_diagnostics.png`).*

#### BraTS-Africa Calibration & Nigerian Centre Stratification

| Method (`6C, seed=42`) | Glioma ECE (`n=24`) | Glioma Brier (`n=24`) | All-CNS ECE (`n=37`) | All-CNS Brier (`n=37`) |
| :--- | :---: | :---: | :---: | :---: |
| **`DDPF-Lite`** | **`0.1995 ± 0.1455`** | **`0.4689 ± 0.2773`** | **`0.2244 ± 0.1709`** | **`0.5088 ± 0.3190`** |
| **`FedAvg`** | `0.2006 ± 0.1461` | `0.4708 ± 0.2780` | `0.2258 ± 0.1710` | `0.5116 ± 0.3195` |
| **`DDPF-Neuro v2 R1`** | `0.2013 ± 0.1463` | `0.4737 ± 0.2783` | `0.2276 ± 0.1733` | `0.5156 ± 0.3219` |
| **`FedProx`** | `0.2033 ± 0.1413` | `0.4897 ± 0.2741` | `0.2325 ± 0.1640` | `0.5332 ± 0.3007` |
| **`SCAFFOLD`** | `0.2086 ± 0.1540` | `0.4934 ± 0.2942` | `0.2340 ± 0.1807` | `0.5324 ± 0.3385` |
| **`Local-Only C6`** | `0.2256 ± 0.1605` | `0.5997 ± 0.2747` | `0.2423 ± 0.1811` | `0.6027 ± 0.2949` |

*Table 16: Track 2 external probabilistic calibration on BraTS-Africa (`tables/phase8_track2_africa_calibration.csv`).*

Across individual Nigerian hospitals, six-client FL (`seed=42` cohort means) substantially outperforms `Local-Only C6` at every single clinic while providing slight gains even over BraTS 2021 zero-shot models (`Phase 6 ZeroShot FedAvg`):

| Clinic (`Glioma / All-CNS Test n`) | Local-Only C6 (Glioma / All-CNS) | Zero-Shot B21 FedAvg (Glioma / All-CNS) | 6C FedAvg (Glioma / All-CNS) | 6C DDPF-Lite (Glioma / All-CNS) | 6C DDPF-v2 R1 (Glioma / All-CNS) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NKDC` (`n=12 / 22`)** | `0.7914 / 0.7856` | `0.8631 / 0.8270` | `0.8660` / **`0.8311`** | `0.8653 / 0.8306` | **`0.8662`** / **`0.8311`** |
| **`CRV` (`n=7 / 8`)** | `0.7958 / 0.7630` | `0.8439` / **`0.8215`** | `0.8468 / 0.8186` | **`0.8480`** / `0.8214` | `0.8461 / 0.8186` |
| **`MEDHUB` (`n=4 / 5`)** | `0.5307 / 0.4273` | `0.5831 / 0.4738` | **`0.6060 / 0.4969`** | `0.6035 / 0.4944` | `0.5959 / 0.4867` |
| **`LASUTH` (`n=1 / 2`)** | `0.7070 / 0.7490` | `0.8335 / 0.7830` | **`0.8492`** / `0.7974` | `0.8478 / 0.7955` | `0.8450` / **`0.7992`** |

*Table 17: Nigerian centre-level clinical Dice before and after six-client FL (`seed=42`, `tables/phase8_africa_centre_before_after_fl.csv`). Notice `MEDHUB` consistently lags (`0.596–0.606` Glioma; `0.487–0.497` All-CNS), exposing inter-clinic heterogeneity.*

![Nigerian Clinical Centre Breakdown](figures/fig5_per_centre_clinical_breakdown.png)
*Figure 14: Per-centre evaluation across `NKDC`, `CRV`, `MEDHUB`, and `LASUTH` comparing `Local-Only C6`, zero-shot `BraTS21`, and six-client FL (`fig5_per_centre_clinical_breakdown.png`).*

#### Communication Cost and Computational Overhead (`6C, 10 Rounds`)

| Algorithm (6C, 10 Rounds) | Params | Comm / Round (`bytes`) | Total Comm `10R` (`MiB` / `MB`) | Rel. Comm | 3-Seed Mean Wall Time (s) | Additional Overhead Source |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`FedAvg (6C)`** | `12,872,425` | `618,010,140` | `5,893.803` / `6,180.101` | `1.000x` | `852.74` | Sample-weighted average |
| **`FedProx (6C)`** | `12,872,425` | `618,010,140` | `5,893.803` / `6,180.101` | `1.000x` | `811.29` | Local proximal $L_2$ term |
| **`Corrected SCAFFOLD (6C)`** | `12,872,425` | `1,236,020,280` | `11,787.606` / `12,360.203` | **`2.000x`** | `848.31` | Server/client control variates |
| **`DDPF-Lite (6C)`** | `12,872,425` | `618,010,140` | `5,893.803` / `6,180.101` | `1.000x` | `984.61` | Server reliability gate + post-hoc Ditto (`0` MC) |
| **`DDPF-Neuro v2 R1 (6C)`** | `12,872,425` | `618,027,066` | `5,893.964` / `6,180.271` | `1.00003x` (`+169.3 KB`) | **`1,127.04`** | `M=5` MC Dropout diagnostics (`+32.2%` runtime vs FedAvg) |
| **`Local-Only C6`** | `12,872,425` | `0` | `0.000` / `0.000` | `0.000x` | `48.86` | Isolated local training (`n=57`) |

*Table 18 (Manifest Table 5): Exact Phase 8 Track 2 communication footprint (`bytes`, binary `MiB`, decimal `MB`) and 3-seed average simulation wall times (`tables/table5_track2_efficiency_overhead.csv`).*

---

## Section 8 — Critical Analysis and Discussion

### 8.1 Why DDPF Does Not Exceed FedAvg in Global Consensus Dice

The primary empirical lesson of NEUROVERSE is unambiguous: on clean six-client federated runs (`H1`, `H2`), neither `DDPF-Lite` (`0.8132` B21 / `0.8159` Africa Glioma) nor `DDPF-Neuro v2 R1` (`0.8125` / `0.8144`) outperforms `FedAvg` (`0.8132` / `0.8164`) in global test Mean Dice (Holm $p \ge 0.138$). The statistical explanation is rooted in data efficiency: under `combined_non_iid` without Byzantine noise, weighting by sample size $p_k = n_k / \sum_j n_j$ minimizes gradient estimator variance across empirical risk distributions. Uplifting low-sample, high-variance updates (`C6`: `n=57`, `C1`: `n=60`) slightly increases variance around the global optimum, yielding global Dice equivalence (`<= 0.0020` difference) rather than raw global superiority.

### 8.2 Diagnosing Phase 6 `v1` Quantity-Skew Degradation vs `DDPF-Lite` / `v2 R1` Resolution

Phase 6's `DDPF-Neuro v1` lost `-0.0121` Dice to `FedAvg` on `quantity_skew` (`0.7977` vs `0.8098`) because its static mixture $0.55 p_k + 0.25 \hat{d}_k + 0.20 \hat{\psi}_k$ and rigid `[0.08, 0.40]` simplex cap artificially transferred `45%` of total aggregation weight toward uncertain/small clients regardless of data volume. Phase 8 Track 3 demonstrates that reformulating the mechanism completely eliminated this pathology: on `quantity_skew`, `DDPF-Lite` (`0.8147` B21) and `DDPF-Neuro v2 R1` (`0.8168` B21, `0.8054` Africa Glioma) match or slightly edge out `FedAvg` (`0.8137` B21, `0.8042` Africa Glioma) without sacrificing `C5`'s high-sample statistical anchor. Moreover, `DDPF-Lite` achieves this parity with **zero MC Dropout overhead** and **exact `1.000x` FedAvg communication bytes**.

### 8.3 When Ditto Personalization Works — and When It Fails

Strict client-matched testing refutes the naive assumption that personalization always improves client accuracy:
- **Strong Personalization Wins:** In `tumour_burden_skew`, small-tumour quintile `C1` suffers severely under the global consensus (`0.5876`–`0.5900` Dice) due to background dominance; `15` steps of Ditto proximal fine-tuning lifts `C1` to `0.7146` (`+0.1270` Dice, HD95 `-39.2 mm` from `67.36` to `28.12 mm`). Likewise, morphologically skewed sub-populations (`region_skew` `C3` NCR-dominant: `+0.0687`; `combined_non_iid` `C2` edema-dominant: `+0.0740`) realize substantial gains.
- **Consensus Dominance on Low-Sample or Well-Served Clients:** High-volume `C5` (`n=336`, `combined_non_iid`) loses `-0.0054` to `-0.0071` under Ditto because global $\theta^*$ already generalizes better than short local fine-tuning, and low-sample `C6` (`n=57` train) drops slightly (`-0.0080` to `-0.0148`) in `combined_non_iid` and `tumour_burden_skew` while gaining modestly (`+0.0132` to `+0.0140`) only under `region_skew`. Personalization should therefore be triggered selectively rather than unconditionally.

### 8.4 Federated Value vs Local Isolation (`Local-Only C6`) and Zero-Shot BraTS 2021

The decisive clinical justification for federation in low-resource neuro-oncology lies in contrasting **`Local-Only C6`** (`n=57`) against six-client federation (`FedAvg 6C`): cross-domain FL boosts held-out Nigerian glioma Dice by **`+0.0706`** (`0.7457 -> 0.8164`, Holm $p = 3.93 \times 10^{-5}$, Cohen's $d = 1.21$) and cuts boundary error HD95 by **`-16.76 mm`** (`31.99 -> 15.23 mm`). Importantly, six-client FL (`0.8164`) also slightly improves over `5C` zero-shot `FedAvg` (`0.8096`) and closes nearly half of the `OtherNeoplasms` zero-shot gap relative to `Local-Only` while leaving BraTS 2021 global Dice untouched (`0.8132`).

### 8.5 Domain-Shift Safety of the Reliability Gate

Before Phase 8, a critical methodological risk (`C3` in Phase 7 review) warned that server median-cosine gating could mistake legitimate `1.5T` Nigerian domain shift for Byzantine corruption and silence `C6`. Across `140` six-client diagnostic rounds, `C6` recorded `0` false rejections (`min R_6 = 0.7114`, `min cos_med = +0.2565`, `max norm_ratio = 0.9299`), proving empirically that coordinate-median directional consistency separates genuine clinical domain shifts from adversarial reversals (`cos_med < -0.15`).

### 8.6 Engineering and Data Auditing Lessons (`RAS` vs `LPS`, Confounds, `FedProx`/`SCAFFOLD`)

Discovering that `144 / 146` BraTS-Africa raw scans used `RAS` while BraTS 2021 used `LPS` illustrates why explicit NIfTI affine audits must precede multi-institutional medical FL. Furthermore, `FedProx` (`mu=0.01`) trailed `FedAvg` significantly on both `BraTS21` (`-0.0137`, Holm $p = 1.83 \times 10^{-20}$) and `Africa_Glioma` (`-0.0113`, Holm $p = 0.0025$), confirming that overly stiff proximal penalties restrain cross-domain adaptation within a 10-round budget, while `SCAFFOLD` incurred `2.0x` communication cost without beating `FedAvg`.

---

## Section 9 — Research Progression: Phase 6 vs Phase 8

![Phase 6 vs Phase 8 Progression](figures/diag5_phase6_vs_phase8_progression.png)
*Figure 15: Research evolution across NEUROVERSE phases, isolating Phase 6 synthetic stress evaluations from Phase 8 cross-domain hypothesis testing.*

| Dimension | Phase 6 (`DDPF-Neuro v1`, 5 Clients) | Phase 8 (`DDPF-Lite` & `v2 R1`, 6 Clients) |
| :--- | :--- | :--- |
| **Client Cohorts** | `5` synthetic partitions (`C1–C5`) of BraTS 2021 (`n=876` train) | `5` BraTS 2021 (`C1–C5`) + **`C6` genuine `1.5T` BraTS-Africa** (`n=57`) |
| **Spatial Standardization** | Homogeneous `LPS` BraTS 2021 | Discovered & corrected **`144 RAS -> LPS`** mismatch in BraTS-Africa |
| **Validation Model Selection** | Single-domain `BraTS21 Val` (`n=187`) | **Domain-balanced macro validation** (`0.5 B21 + 0.5 Africa_Glioma`) |
| **Aggregation Formulation** | Static `[0.55 p + 0.25 D + 0.20 Psi]` + `[0.08, 0.40]` clamp | **`DDPF-Lite`** ($g(R_k)p_k$) & **`v2 R1`** (mean-centered residual, `[0.02, 0.70]`) |
| **Personalization Evaluation** | Global test pool (`n=188`, confounded for IID/quantity) | Strict **client-matched** rule (forbidden on IID & quantity skew) |
| **Fault Stress Tests Executed?** | **Yes** (`sign_flip`, `gaussian_noise`, `outage`, `unequal`) | **Not re-run** on 6-client topology (explicitly marked `NOT RUN`) |
| **Statistical Rigor** | `3` seeds on 2 scenarios (`min p_holm = 0.299`) | Pre-registered `H1, H2`, 3-seed CIs, Wilcoxon + **Holm-adjusted** `p` |
| **Zero-Shot & Centre Equity** | Absent | Explicit Track 1 zero-shot & **4 Nigerian clinics** + `OtherNeoplasms` |

*Table 19: Architectural, data-cohort, and statistical separation between NEUROVERSE Phase 6 and Phase 8.*

---

## Section 10 — Limitations

1. **Statistical Power and Sample Size (`C6`, `n=24 / 37`):** BraTS-Africa held-out test subsets (`24` Glioma, `37` All-CNS, and only `1–12` cases per Nigerian centre) constrain statistical power for detecting sub-percent (`0.001–0.002`) consensus differences (`H1`, `H2`), and Track 3's five-scenario heterogeneity sweep used a single random seed (`seed=42`).
2. **Short Communication Horizon (`10` Rounds):** All Phase 6 and Phase 8 federated experiments ran for `10` communication rounds (`1` local epoch/round) due to RTX 5060 GPU compute constraints (`~14–19 min` per 6-client 10-round run), leaving late-round (`25–50+` rounds) convergence of `SCAFFOLD` and `FedProx` unverified.
3. **Synthetic Origin of `C1–C5` Partitions:** While `C6` represents authentic Nigerian hospital data, `C1–C5` remain deterministic partitions of pooled BraTS 2021 cases rather than five physically separate `3T` institutions with independent scanner manufacturers.
4. **Phase 8 Robustness Gap & Uncalibrated Probabilities:** Byzantine sign-flip and Gaussian noise stress tests were verified in Phase 6 (`5` clients) rather than re-executed in Phase 8 (`6` clients), and raw ECE (`0.19–0.23`) remains elevated across all methods without post-hoc temperature scaling.
5. **Privacy Scope & Regulatory Boundaries:** NEUROVERSE preserves data locality and limits `DDPF-v2 R1` diagnostics to 3 scalars and 320-channel latent Gaussian moments (`16.9 KB/round`), but **does not implement Differential Privacy ($\epsilon,\delta$-DP) or Secure Aggregation**, nor has it undergone prospective multi-centre clinical validation or regulatory clearance.

---

## Section 11 — Future Scope and Journal Manuscript Roadmap

1. **Phase 9 Targeted Stress & Multi-Seed Completion:** Re-execute sign-flip and Gaussian corruption tests directly inside the `6`-client BraTS 2021 + BraTS-Africa federation (`C4` or `C6` targeted), and expand `quantity_skew` and `region_skew` Track 3 experiments to three seeds (`42, 43, 44`).
2. **Extended Communication Horizons (`25–50` Rounds) & Adaptive Triggering:** Investigate longer-horizon convergence of `SCAFFOLD` and `FedProx`, and replace fixed post-hoc Ditto (`gamma = 1.0`) with validation-gated personalization triggered only when local validation predicts improvement over consensus $\theta^*$.
3. **Multi-Centre African Expansion (`FED-AFRICA` Sub-Centres) & Mixed Pathology Handling:** Incorporate `OtherNeoplasms` (`51` cases) as a dedicated multi-pathology diagnostic stress test or localized personalized adaptation track (`MEDHUB` performance gap investigation: `0.596` Glioma / `0.487` All-CNS).
4. **Post-Hoc Temperature Scaling & Differential Privacy Integration:** Add lightweight client-side temperature calibration to lower raw ECE (`~0.20 -> <0.05`) without altering Dice rankings, and benchmark formal gradient clipping + Gaussian noise (`DP-SGD` / Secure Aggregation) trade-offs.
5. **Target Journal Submission Positioning:** Position the manuscript cleanly for *Medical Image Analysis*, *IEEE Transactions on Medical Imaging*, or *Radiology: Artificial Intelligence* as an honest cross-domain federated validation study uniting parsimonious reliability gating (`DDPF-Lite`), domain-shift safety, and selective client-matched Ditto personalization across Western `3T` and African `1.5T` neuro-oncology cohorts.

---

## Section 12 — Conclusion

NEUROVERSE establishes an audited, strictly reproducible cross-domain federated brain tumour segmentation framework connecting `1,251` multi-institutional `3T` BraTS 2021 scans (`C1–C5`) with `146` `1.5T` Nigerian BraTS-Africa scans (`C6`). Five evidence-backed conclusions emerge:
1. **Audit First:** Discovering `144 / 146` inverted `RAS` orientations in raw BraTS-Africa volumes and correcting `FedBN` normalization and `SCAFFOLD+AdamW` update-space confounds proved indispensable prior to cross-domain modeling.
2. **Federation Over Isolation:** Six-client federated learning lifts African hospital Glioma Mean Dice from `0.7457` (`Local-Only C6`) to `0.8164` (`+0.0706`, Holm $p = 3.93 \times 10^{-5}$) and halves HD95 (`31.99 -> 15.23 mm`).
3. **Honest Global Dice Parity (`H1, H2`):** Neither `DDPF-Lite` (`0.8132 / 0.8159`) nor `DDPF-Neuro v2 R1` (`0.8125 / 0.8144`) outperforms `FedAvg` (`0.8132 / 0.8164`) in clean global consensus Dice (Holm $p \ge 0.138$), while mean-centered residual uplift cleanly resolves Phase 6 `v1`'s `quantity_skew` loss (`0.8168` vs FedAvg `0.8137`).
4. **Domain-Shift Reliability Safety:** The zero-overhead median cosine reliability gate rejects adversarial poisoning in Phase 6 (`0.7939` vs `0.7804` sign-flip; `0.7988` vs `0.7605` Gaussian) while incurring **`0 / 140` false flags** on honest domain-shifted `C6` (`min R_6 = 0.7114`).
5. **Selective Client-Matched Ditto Benefit:** Under client-matched evaluation, Ditto delivers substantial gains for morphologically skewed minority sites (`+0.1270` Dice for small-burden `C1`, `+0.0740` for edema-heavy `C2`), whereas global consensus remains equal or superior on dominant sites.

---

## Section 13 — References

1. O. Ronneberger, P. Fischer, and T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2015, doi: `10.1007/978-3-319-24574-4_28`.
2. Ö. Çiçek, A. Abdulkadir, S. S. Lienkamp, T. Brox, and O. Ronneberger, "3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation," in *Medical Image Computing and Computer-Assisted Intervention (MICCAI)*, 2016, doi: `10.1007/978-3-319-46723-8_49`.
3. A. Myronenko, "3D MRI Brain Tumor Segmentation Using Autoencoder Regularization," in *MICCAI Brainlesion (BrainLes) Workshop*, 2018 (pub. 2019), doi: `10.1007/978-3-030-11726-9_28`.
4. F. Isensee, P. F. Jaeger, S. A. A. Kohl, J. Petersen, and K. H. Maier-Hein, "nnU-Net: a self-configuring method for deep learning-based biomedical image segmentation," *Nature Methods*, vol. 18, pp. 203–211, 2021, doi: `10.1038/s41592-020-01008-z`.
5. M. J. Cardoso et al., "MONAI: An open-source framework for deep learning in healthcare," *arXiv preprint arXiv:2211.02701*, 2022, doi: `10.48550/arXiv.2211.02701`.
6. B. H. Menze et al., "The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS)," *IEEE Transactions on Medical Imaging*, vol. 34, no. 10, pp. 1993–2024, 2015, doi: `10.1109/TMI.2014.2377694`.
7. U. Baid et al., "The RSNA-ASNR-MICCAI BraTS 2021 Benchmark on Brain Tumor Segmentation and Radiogenomic Classification," *arXiv preprint arXiv:2107.02314*, 2021, doi: `10.48550/arXiv.2107.02314`.
8. M. Adewole, J. D. Rudie, A. Gbadamosi et al., "The BraTS-Africa Dataset: Expanding the Brain Tumor Segmentation Data to Capture African Populations," *Radiology: Artificial Intelligence*, vol. 7, no. 4, e240528, 2025, doi: `10.1148/ryai.240528`. TCIA Dataset Collection doi: `10.7937/v8h6-8x67`.
9. E. Calabrese et al., "The University of California San Francisco Preoperative Diffuse Glioma MRI Dataset," *Radiology: Artificial Intelligence*, vol. 4, no. 6, e220058, 2022, doi: `10.1148/ryai.220058`.
10. S. Bakas et al., "The University of Pennsylvania glioblastoma (UPenn-GBM) cohort: advanced MRI, clinical, genomics, & radiomics," *Scientific Data*, vol. 9, 453, 2022, doi: `10.1038/s41597-022-01560-7`.
11. H. B. McMahan, E. Moore, D. Ramage, S. Hampson, and B. A. y Arcas, "Communication-Efficient Learning of Deep Networks from Decentralized Data," in *Proc. International Conference on Artificial Intelligence and Statistics (AISTATS)*, PMLR, 2017, arXiv:1602.05629.
12. T. Li, A. K. Sahu, M. Zaheer, M. Sanjabi, A. Talwalkar, and V. Smith, "Federated Optimization in Heterogeneous Networks," in *Proc. Machine Learning and Systems (MLSys)*, 2020, arXiv:1812.06127.
13. S. P. Karimireddy, S. Kale, M. Mohri, S. Reddi, S. Stich, and A. T. Suresh, "SCAFFOLD: Stochastic Controlled Averaging for Federated Learning," in *Proc. International Conference on Machine Learning (ICML)*, PMLR, 2020.
14. X. Li, M. Jiang, X. Zhang, M. Kamp, and Q. Dou, "FedBN: Federated Learning on Non-IID Features via Local Batch Normalization," in *Proc. International Conference on Learning Representations (ICLR)*, 2021, arXiv:2102.07623.
15. T. Li, S. Hu, A. Beirami, and V. Smith, "Ditto: Fair and Robust Federated Learning Through Personalization," in *Proc. International Conference on Machine Learning (ICML)*, PMLR, 2021, arXiv:2012.04221.
16. A. Fallah, A. Mokhtari, and A. Ozdaglar, "Personalized Federated Learning with Theoretical Guarantees: A Model-Agnostic Meta-Learning Approach," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020, arXiv:2002.07948.
17. T. Li, M. Sanjabi, A. Beirami, and V. Smith, "Fair Resource Allocation in Federated Learning," in *Proc. International Conference on Learning Representations (ICLR)*, 2020, arXiv:1905.10497.
18. D. Yin, Y. Chen, R. Kannan, and P. Bartlett, "Byzantine-Robust Distributed Learning: Towards Optimal Statistical Rates," in *Proc. International Conference on Machine Learning (ICML)*, PMLR, 2018, arXiv:1803.01498.
19. P. Blanchard, E. M. El Mhamdi, R. Guerraoui, and J. Stainer, "Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent," in *Advances in Neural Information Processing Systems (NeurIPS)*, 2017, arXiv:1703.02757.
20. M. J. Sheller, B. Edwards, G. A. Reina et al., "Federated learning in medicine: facilitating multi-institutional collaborations without sharing patient data," *Scientific Reports*, vol. 10, 12598, 2020, doi: `10.1038/s41598-020-69250-1`.
21. S. Pati, U. Baid, B. Edwards et al., "Federated learning enables big data for rare cancer boundary detection," *Nature Communications*, vol. 13, 7346, 2022, doi: `10.1038/s41467-022-33407-5`.
22. N. Rieke, J. Hancox, W. Li et al., "The future of digital health with federated learning," *npj Digital Medicine*, vol. 3, 119, 2020, doi: `10.1038/s41746-020-00323-1`.
23. Q. Liu, C. Chen, J. Qin, Q. Dou, and P.-A. Heng, "FedDG: Federated Domain Generalization on Medical Image Segmentation via Episodic Learning in Continuous Frequency Space," in *Proc. IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2021, doi: `10.1109/CVPR46437.2021.00107`.
24. P. Kairouz, H. B. McMahan et al., "Advances and Open Problems in Federated Learning," *Foundations and Trends in Machine Learning*, vol. 14, no. 1–2, pp. 1–210, 2021, doi: `10.1561/2200000083`.
25. D. J. Beutel, T. Topal, A. Mathur et al., "Flower: A Friendly Federated Learning Research Framework," *arXiv preprint arXiv:2007.14390*, 2020, doi: `10.48550/arXiv.2007.14390`.
26. Y. Gal and Z. Ghahramani, "Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning," in *Proc. International Conference on Machine Learning (ICML)*, 2016.
27. C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proc. International Conference on Machine Learning (ICML)*, 2017.
28. G. W. Brier, "Verification of Forecasts Expressed in Terms of Probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950, doi: `10.1175/1520-0493(1950)078<0001:VOFEIT>2.0.CO;2`.
29. S. Bakas et al., "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features," *Scientific Data*, vol. 4, 170117, 2017, doi: `10.1038/sdata.2017.117`.
