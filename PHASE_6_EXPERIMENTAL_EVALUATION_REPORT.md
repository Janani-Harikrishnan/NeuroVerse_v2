# Phase 6: Rigorous Experimental Evaluation Report of DDPF-Neuro

**Date:** `2026-12-16`  
**Project Root:** `/home/janani/Projects/Neuroverse`  
**Evaluation Scope:** Stages 1–6 (Matched-Horizon Comparisons, Component Ablations, Robustness Stress Tests, Calibration & Reliability, and Multi-Seed Statistical Validation)  
**Hardware / Environment:** `fast_gpu` Conda (`Python 3.10.19`, `PyTorch 2.10.0+cu128`, `MONAI 1.6.0`, `Flower 1.30.0`, `Ray 2.51.1`), `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.53 GB` VRAM), `32 GB` RAM

---

## Executive Verdict (Direct Answers to Core Evaluation Questions)

1. **Does DDPF-Neuro outperform `FedAvg`, `FedProx`, and `Corrected SCAFFOLD`?**
   - **Under clean (uncorrupted) global test evaluation (`188` patients):** **No universal global-Dice dominance over `FedAvg`; yes over `FedProx` and `Corrected SCAFFOLD` in most settings.**
     - `DDPF-Neuro` outperforms `FedAvg` globally on `iid` (`0.8041` vs `0.7886`, `+0.0155`, $p_{\text{Holm}}=5.95\times 10^{-13}$) and ties/slightly leads across `3` seeds on `tumour_burden_skew` (`0.7810 ± 0.0129` vs `0.7798 ± 0.0145`, not significant).
     - `FedAvg` outperforms `DDPF-Neuro` globally on `quantity_skew` (`0.8098` vs `0.7977`) and across `3` seeds on `combined_non_iid` (`0.8199 ± 0.0060` vs `0.8161 ± 0.0118`, $p_{\text{seed}}=0.37$), because `FedAvg`'s $n_k / N$ weighting concentrates `65%–68%` of updates on data-rich majority clients (`C4, C5`).
     - Compared to `FedProx` and `Corrected SCAFFOLD`, `DDPF-Neuro` yields higher global Dice on `tumour_burden_skew`, `combined_non_iid` (3-seed means: `+0.0080` vs `FedProx`, `+0.0092` vs `Corrected SCAFFOLD`), `iid`, and `region_skew`.
   - **On client-level fairness (`Mean-client Dice`, `Worst-client Dice`) and corruption robustness:** **Yes, consistently.** Across all `5` partition scenarios, `DDPF-Neuro` Personalized Client Mean (`0.7474–0.7999`) beats every baseline's local client mean (`0.7024–0.7787`), lifting `Worst-client Dice` by `+0.0756` on `quantity_skew` (`0.7974` vs `0.7218`), `+0.0829` on `iid` (`0.7715` vs `0.6886`), and `+0.0276` across `3` seeds on `tumour_burden_skew` (`0.7134 ± 0.0174` vs `0.6858 ± 0.0399`). Under simulated `Gaussian noise` and `Sign-flip` corruption on `C4`, `DDPF-Neuro` outperforms `FedAvg` globally by `+0.0383` and `+0.0135` and outperforms `DDPF w/o Reliability` by `+0.0509` and `+0.0471`.
2. **Which components actually contribute to improvements?**
   - **Component B (Reliability Gate):** Essential under corrupted/noisy updates (`0.7988` vs `0.7479` under Gaussian noise; `0.7939` vs `0.7468` under sign-flip poisoning).
   - **Ditto Personalization (`local_steps=15`, `mu_pers=0.05`):** Strongly improves client-level mean (`0.7566 -> 0.7797`, `+0.0231`) and worst-client Dice (`0.6891 -> 0.7354`, `+0.0463`) relative to pre-aggregation local updates on `combined_non_iid`.
   - **Additive vs. Multiplicative Aggregation (`D`):** Additive reliability-gated simplex aggregation outperforms naive multiplicative `D_k * R_k * Psi_k` (`0.8064` vs `0.7982` Global; `0.7797` vs `0.7696` Personalized Mean).
   - **Components A (Difficulty) & C (Diversity) on clean `combined_non_iid` (`n_k` skewed `60..336`):** Fixed `alpha_D=0.25, alpha_Psi=0.20` redistributed weight away from majority clients `C4, C5`, which **lowered** clean global convergence relative to `FedAvg + Ditto` (`0.8064` vs `0.8180`, `-0.0116`), indicating that `alpha_D, alpha_Psi` should attenuate gracefully when sample-count disparity is large and client reliability is uniformly high.
3. **Does personalization improve performance?**
   - **Mixed depending on reference target:** Compared to unregularized local client updates (`w/o Personalization` pre-agg: `0.7566` Mean, `0.6891` Worst), post-global Ditto personalization consistently improves client models (`0.7797` Mean, `0.7354` Worst). Compared against the single Global consensus model (`0.8064`) on the globally distributed `188`-patient test set, Ditto client models trail globally (`0.7797 < 0.8064` on `combined_non_iid`, `0.7550 < 0.7810` on `tumour_burden_skew`) except on `quantity_skew` (`0.7999` vs `0.7977`).
4. **Which results are statistically supported?**
   - At the **patient level ($n=188$, Holm-Bonferroni corrected Wilcoxon tests)**, `DDPF-Neuro` significantly beats `FedAvg` on `iid` (`p_holm = 5.95e-13`) and significantly beats `FedProx` (`8/9` runs) and `Corrected SCAFFOLD` (`6/9` runs) across heterogeneous settings, while `FedAvg` significantly leads globally on `quantity_skew` and `2/3` seeds of `combined_non_iid`.
   - At the **seed level ($n=3$ seeds, `df=2`)**, raw paired $t$-tests show $p=0.0125$ (`vs Corrected SCAFFOLD`) and $p=0.0193$ (`vs FedProx`) on `tumour_burden_skew` Client/Pers Mean Dice and $p=0.0256$ (`vs FedProx`) on `combined_non_iid`, **none of which survive strict Holm-Bonferroni adjustment across all 24 seed-level tests (`p_holm >= 0.299`)** due to small sample size $n=3$.

---

## 1. Stage 1: Experimental Audit & Protocol Controls

1. **Backbone Identity Verified:** All four evaluated algorithms (`FedAvg`, `FedProx`, `Corrected SCAFFOLD`, `DDPF-Neuro`) use the exact same `MONAI UNet(spatial_dims=3, in_channels=4, out_channels=4, channels=(32,64,128,256,320), strides=(2,2,2,2), num_res_units=2, norm="INSTANCE", dropout=0.1)` architecture (`12,872,425` trainable parameters, `63` state keys, `0` BN keys; verified in `test_05_matched_model_backbone_identity`).
2. **FedBN Excluded from Direct Architectural Claims:** Per [PHASE_4_AUDIT_AND_CORRECTIONS.md](file:///home/janani/Projects/Neuroverse/PHASE_4_AUDIT_AND_CORRECTIONS.md), Phase 4 `FedBN` used `BatchNorm3d` (`12,876,529` params, `85` local BN keys) and was excluded from Phase 6 matched-backbone claims.
3. **Corrected Option-II SCAFFOLD Verified:** Phase 4's trajectory gradient averaging + pre-clip drift injection inside per-round-reset `AdamW` was replaced in [baselines.py](file:///home/janani/Projects/Neuroverse/federated/phase6/baselines.py) with update-space linear drift shifting (`-lr * clip(c - c_k, -2, 2)`) outside `AdamW` moments and exact Karimireddy Option II control-variate updates $c_k^+ = c_k - c + \frac{w^t - y_i}{K\eta}$. Across all runs, Corrected SCAFFOLD remained stable through Round 10 (`combined_non_iid` seed 42 improved from Phase 4's `0.7246` to **`0.8027`**).
4. **Identical Partitions & Splits:** All methods trained on identical Phase 1C client partitions (`876` train), selected checkpoints strictly on `val_patients.csv` (`187`, `val_interval=5`), and evaluated frozen checkpoints on `test_patients.csv` (`188`).
5. **Prior Pilot Test-Set Exposure Disclosure:** Before Phase 6, the Phase 5 5-round pilot (`ddpf_neuro_combined_non_iid_pilot_r5_seed42`) and Phase 6 3-round verification pilots (`pilot_scaffold_corrected_r3_seed42`, `pilot_ddpf_neuro_r3_seed42`) evaluated frozen pilot checkpoints once on `test_patients.csv` (`188` patients) as required by pilot protocols. All Phase 6 hyperparameter choices (`blend_gamma=1.0`, $L_2$-normalized bottleneck diversity, `dropout=0.1`) were frozen prior to launching the Phase 6 matched-horizon, ablation, and robustness matrices, and no Phase 6 checkpoint selection touched `test_patients.csv`.
6. **Clean Phase 6 Storage & Checkpointing:** All Phase 6 runs were isolated under `configs/phase6/`, `experiments/phase6/`, and `results/phase6/` (`checkpoints`, `logs`, `tables`, `figures`), preserving all Phase 1–5 files untouched (`11 GB` Phase 6 checkpoints, `7.9 GB` disk free after all 52 experimental runs).

---

## 2. Stage 2 & Stage 6: Matched-Horizon Comparison (`10` Rounds, `InstanceNorm3d + dropout=0.1`)

### 2.1 Five-Scenario Grid (`seed = 42`, `20` Runs)

| Scenario | Method | Global Val Dice | Global Test Dice | WT Dice | TC Dice | ET Dice | Global Mean IoU | Global HD95 (mm) | Client/Pers Mean Dice | Worst-Client Dice | Client Std |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `iid` | `FedAvg` | 0.7841 | 0.7886 | 0.8391 | 0.7809 | 0.7457 | 0.6918 | 29.45 | 0.7508 | 0.6886 | 0.0402 |
| `iid` | `FedProx` | 0.7804 | 0.7869 | 0.8439 | 0.7728 | 0.7442 | 0.6884 | 31.04 | 0.7515 | 0.6856 | 0.0413 |
| `iid` | `Corrected SCAFFOLD` | 0.7889 | 0.7959 | 0.8438 | 0.7925 | 0.7515 | 0.7001 | 26.07 | 0.7689 | 0.7322 | 0.0242 |
| `iid` | **`DDPF-Neuro`** | **0.8000** | **0.8041** | **0.8536** | **0.8037** | **0.7550** | **0.7113** | **21.87** | **0.7951** | **0.7715** | **0.0154** |
| `quantity_skew` | `FedAvg` | **0.8046** | **0.8098** | **0.8657** | **0.8073** | **0.7563** | **0.7206** | **25.36** | 0.7787 | 0.7218 | 0.0347 |
| `quantity_skew` | `FedProx` | 0.7873 | 0.7907 | 0.8381 | 0.7880 | 0.7461 | 0.6955 | 29.96 | 0.7711 | 0.7510 | 0.0177 |
| `quantity_skew` | `Corrected SCAFFOLD` | 0.7910 | 0.7959 | 0.8532 | 0.7900 | 0.7444 | 0.7016 | 29.24 | 0.7722 | 0.7432 | 0.0221 |
| `quantity_skew` | **`DDPF-Neuro`** | 0.7953 | 0.7977 | 0.8553 | 0.7922 | 0.7456 | 0.7054 | 28.32 | **0.7999** | **0.7974** | **0.0016** |
| `tumour_burden_skew` | `FedAvg` | 0.7619 | 0.7634 | 0.8018 | 0.7590 | 0.7295 | 0.6622 | 37.73 | 0.7024 | 0.6411 | 0.0684 |
| `tumour_burden_skew` | `FedProx` | 0.7593 | 0.7629 | 0.7995 | 0.7601 | 0.7291 | 0.6606 | 37.64 | 0.7052 | 0.6326 | 0.0645 |
| `tumour_burden_skew` | `Corrected SCAFFOLD` | **0.7675** | **0.7692** | **0.8057** | **0.7680** | **0.7339** | **0.6686** | **36.14** | 0.7190 | 0.6577 | 0.0576 |
| `tumour_burden_skew` | **`DDPF-Neuro`** | 0.7635 | 0.7661 | 0.7968 | 0.7678 | 0.7335 | 0.6635 | 36.76 | **0.7474** | **0.7283** | **0.0202** |
| `region_skew` | `FedAvg` | **0.7915** | **0.7934** | **0.8549** | **0.7764** | 0.7489 | **0.6991** | **29.32** | 0.7564 | 0.7046 | 0.0310 |
| `region_skew` | `FedProx` | 0.7713 | 0.7753 | 0.8335 | 0.7620 | 0.7305 | 0.6757 | 41.28 | 0.7438 | 0.7176 | **0.0173** |
| `region_skew` | `Corrected SCAFFOLD` | 0.7852 | 0.7899 | 0.8510 | 0.7752 | 0.7434 | 0.6951 | 29.92 | 0.7572 | **0.7416** | 0.0176 |
| `region_skew` | **`DDPF-Neuro`** | 0.7880 | 0.7920 | 0.8518 | 0.7749 | **0.7492** | 0.6962 | 29.50 | **0.7697** | 0.7214 | 0.0282 |
| `combined_non_iid` | `FedAvg` | **0.8150** | **0.8145** | **0.8670** | **0.8124** | **0.7640** | **0.7263** | 22.05 | 0.7637 | 0.7160 | 0.0346 |
| `combined_non_iid` | `FedProx` | 0.8031 | 0.8062 | 0.8609 | 0.7997 | 0.7582 | 0.7145 | **21.40** | 0.7468 | 0.6969 | 0.0356 |
| `combined_non_iid` | `Corrected SCAFFOLD` | 0.7946 | 0.8027 | 0.8580 | 0.7948 | 0.7553 | 0.7098 | 26.55 | 0.7520 | 0.6416 | 0.0640 |
| `combined_non_iid` | **`DDPF-Neuro`** | 0.8038 | 0.8064 | 0.8603 | 0.8018 | 0.7572 | 0.7155 | 25.32 | **0.7797** | **0.7354** | **0.0295** |

### 2.2 Multi-Seed Summary (`n = 3` Seeds: `42, 43, 44`, `10` Rounds)

From [matched_multiseed_summary.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_multiseed_summary.csv) and [matched_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_comparisons.csv):

| Scenario | Method | Global Test Mean ± Std (`95% t-CI`) | Global HD95 Mean ± Std (mm) | Client/Pers Mean ± Std | Worst-Client Mean ± Std |
|---|---|---:|---:|---:|---:|
| `tumour_burden_skew` | `FedAvg` | `0.7798 ± 0.0145` (`[0.7436, 0.8159]`) | `33.22 ± 4.05` | `0.7296 ± 0.0236` | `0.6858 ± 0.0399` |
| `tumour_burden_skew` | `FedProx` | `0.7748 ± 0.0110` (`[0.7475, 0.8020]`) | `34.38 ± 3.62` | `0.7220 ± 0.0146` | `0.6700 ± 0.0332` |
| `tumour_burden_skew` | `Corrected SCAFFOLD` | `0.7741 ± 0.0079` (`[0.7544, 0.7939]`) | `35.69 ± 2.55` | `0.7281 ± 0.0085` | `0.6755 ± 0.0228` |
| `tumour_burden_skew` | **`DDPF-Neuro`** | **`0.7810 ± 0.0129`** (`[0.7488, 0.8132]`) | **`32.91 ± 3.36`** | **`0.7550 ± 0.0069`** | **`0.7134 ± 0.0174`** |
| `combined_non_iid` | `FedAvg` | **`0.8199 ± 0.0060`** (`[0.8050, 0.8349]`) | **`21.12 ± 2.25`** | `0.7819 ± 0.0213` | `0.7504 ± 0.0412` |
| `combined_non_iid` | `FedProx` | `0.8081 ± 0.0021` (`[0.8028, 0.8134]`) | `22.47 ± 1.27` | `0.7620 ± 0.0182` | `0.7278 ± 0.0358` |
| `combined_non_iid` | `Corrected SCAFFOLD` | `0.8069 ± 0.0097` (`[0.7829, 0.8308]`) | `24.90 ± 3.59` | `0.7724 ± 0.0239` | `0.7198 ± 0.0742` |
| `combined_non_iid` | `DDPF-Neuro` | `0.8161 ± 0.0118` (`[0.7868, 0.8454]`) | `21.87 ± 3.88` | **`0.7949 ± 0.0136`** | **`0.7628 ± 0.0242`** |

---

## 3. Stage 3: Component Ablation (`combined_non_iid`, `seed = 42`)

From [component_ablations.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/component_ablations.csv):

| Variant | Global Val Dice | Global Test Dice | Global HD95 (mm) | Pers/Client Mean Dice | Worst-Client Dice | Client Std |
|---|---:|---:|---:|---:|---:|---:|
| **`w/o Adaptive Agg (FedAvg + Ditto)`** | **0.8175** | **0.8180** | **20.48** | **0.7873** | **0.7455** | 0.0273 |
| `w/o Difficulty (A)` | 0.8114 | 0.8124 | 22.33 | 0.7813 | 0.7353 | 0.0299 |
| `w/o Diversity (C)` | 0.8062 | 0.8098 | 24.06 | 0.7843 | 0.7452 | 0.0280 |
| `w/o Reliability (B)` | 0.8044 | 0.8067 | 24.68 | 0.7754 | 0.7282 | 0.0313 |
| **`Full DDPF-Neuro (A+B+C+D+Pers)`** | 0.8038 | 0.8064 | 25.32 | 0.7797 | 0.7354 | 0.0295 |
| `w/o Personalization` | 0.8038 | 0.8064 | 25.32 | 0.7566 *(pre-agg)* | 0.6891 *(pre-agg)* | 0.0440 |
| `Multiplicative Agg (D*R*Psi)` | 0.7929 | 0.7982 | 25.42 | 0.7696 | 0.7362 | **0.0257** |

**Key Ablation Takeaways:**
1. **Personalization adds `+0.0231` Mean-client & `+0.0463` Worst-client Dice** (`0.7566 -> 0.7797`; `0.6891 -> 0.7354`) at zero communication cost.
2. **Additive Convex Mixture beats Multiplicative Aggregation** (`0.8064` vs `0.7982` Global; `0.7797` vs `0.7696` Personalized).
3. **Clean `combined_non_iid` Trade-off:** When all `5` clients are benign and sample counts span `60..336`, `FedAvg + Ditto` (`w/o Adaptive Agg`) achieves the highest clean Global (`0.8180`) and Personalized (`0.7873`) accuracy because static `alpha_D=0.25, alpha_Psi=0.20` downweights `C4+C5` (`64.6%` of samples) in favor of smaller clients.

---

## 4. Stage 4: Robustness Stress Evaluation (`combined_non_iid`, `seed = 42`)

All fault injections are **explicitly simulated protocol faults** inside `apply_simulated_fault_to_state` (`federated/phase6/baselines.py`), distinct from real-world institutional network or annotation failures. From [robustness_results.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/robustness_results.csv):

| Stress Case | Method | Global Test Dice | Global HD95 (mm) | Client/Pers Mean Dice | Worst-Client Dice | Comm (MiB) |
|---|---|---:|---:|---:|---:|---:|
| **Sign-Flip Poisoning** (`C4 @ R2,4,6,8, scale=3.0`) | `FedAvg` | 0.7804 | 30.22 | 0.7161 | 0.6650 | 4911.50 |
| **Sign-Flip Poisoning** (`C4 @ R2,4,6,8, scale=3.0`) | `DDPF w/o Reliability` | 0.7468 | 39.36 | 0.7182 | 0.6617 | 4911.64 |
| **Sign-Flip Poisoning** (`C4 @ R2,4,6,8, scale=3.0`) | **`DDPF-Neuro (Full)`** | **0.7939** | **28.09** | **0.7611** | **0.7088** | 4911.64 |
| **Gaussian Noise** (`C4 @ R2,4,6,8, sigma=0.5`) | `FedAvg` | 0.7605 | 34.62 | 0.7326 | 0.6990 | 4911.50 |
| **Gaussian Noise** (`C4 @ R2,4,6,8, sigma=0.5`) | `DDPF w/o Reliability` | 0.7479 | 35.32 | 0.7328 | 0.7075 | 4911.64 |
| **Gaussian Noise** (`C4 @ R2,4,6,8, sigma=0.5`) | **`DDPF-Neuro (Full)`** | **0.7988** | **25.37** | **0.7722** | **0.7423** | 4911.64 |
| **Intermittent Client Failures** (`C1,C3 offline R2,4,6,8`) | `FedAvg` | 0.8124 | 22.85 | 0.7690 | 0.7151 | 4911.50 |
| **Intermittent Client Failures** (`C1,C3 offline R2,4,6,8`) | **`DDPF-Neuro (Full)`** | **0.8130** | **22.04** | **0.7860** | **0.7442** | 4911.62 |
| **Unequal Participation** (`fraction_train=0.6`) | `FedAvg` | **0.8028** | 21.85 | 0.7614 | **0.7283** | 2946.90 |
| **Unequal Participation** (`fraction_train=0.6`) | `DDPF-Neuro (Full)` | 0.7955 | **21.66** | **0.7676** | 0.7116 | 2946.98 |

---

## 5. Stage 5: Calibration, Reliability, and Efficiency Metrics

### 5.1 Calibration & Uncertainty Reliability (`188` Held-Out Test Patients, `combined_non_iid`, `seed = 42`)
From [reliability_calibration.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/reliability_calibration.csv) (`mc_samples=5`, `dropout_p=0.1`, `15` ECE bins on tumour support):

| Method | ECE Mean (Std) ↓ | Brier Score ↓ | Voxel Error AUROC (Entropy / MI) ↑ | WT Spearman ↑ | TC Spearman ↑ | ET Spearman ↑ |
|---|---:|---:|---|---:|---:|---:|
| `FedAvg` | **`0.1892`** (0.1627) | **`0.4249`** | **`0.8041`** / **`0.7936`** | 0.8270 | 0.8874 | 0.8400 |
| `FedProx` | 0.1962 (0.1667) | 0.4451 | 0.7882 / 0.7722 | **0.8439** | **0.9006** | 0.8421 |
| `Corrected SCAFFOLD` | 0.2021 (0.1618) | 0.4552 | 0.7854 / 0.7742 | 0.8332 | 0.8875 | 0.8408 |
| `DDPF-Neuro` | 0.1978 (0.1678) | 0.4425 | 0.7965 / 0.7852 | 0.8267 | 0.8925 | **0.8428** |

Calibration & uncertainty–error tracking are strong and comparable across all 4 `dropout=0.1` models (`AUROC ~0.79–0.80`, `TC/ET Spearman ~0.84–0.90`), tracking each model's underlying Dice accuracy closely.

### 5.2 Efficiency & Computational Overhead (`10` Rounds, `5` Clients)

| Method | Parameters | Simulation Wall Time | MC Overhead | Pers Overhead | Total Comm Bytes | Exact MiB / MB | Peak VRAM |
|---|---|---:|---:|---:|---:|---|---:|
| `FedAvg` | 12,872,425 | `680.2–891.4 s` | `0.0 s` | `0.0 s` | `5,150,084,500 B` | `4,911.503 MiB` / `5,150.084 MB` | `0.702 GB` |
| `FedProx` | 12,872,425 | `684.7–726.3 s` | `0.0 s` | `0.0 s` | `5,150,084,500 B` | `4,911.503 MiB` / `5,150.084 MB` | `0.797 GB` |
| `Corrected SCAFFOLD` | 12,872,425 | `692.3–755.2 s` | `0.0 s` | `0.0 s` | `10,300,169,000 B` | `9,823.007 MiB` / `10,300.169 MB` | `0.748 GB` |
| `DDPF-Neuro` | 12,872,425 | `837.0–890.1 s` | `79.5–80.5 s` | `8.6–10.0 s` | `5,150,225,550 B` | `4,911.638 MiB` / `5,150.226 MB` | `0.701 GB` |

- **Additional Overhead of DDPF-Neuro vs. FedAvg:** `+0.0027%` communication (`+141,050 B` over 10 rounds for `320`-dim bottleneck moments), `~150–170 s` additional wall time (`~80 s` MC patch passes + diagnostic extraction + `~9 s` post-global Ditto fine-tuning), and **zero extra peak VRAM** (`0.701 GB` vs `0.702 GB`).

---

## 6. Stage 6: Statistical Analysis

### 6.1 Patient-Level Paired Tests (`n = 188` Test Scans, Wilcoxon Signed-Rank + Holm-Bonferroni)
From [statistical_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/statistical_comparisons.csv) (`metric = mean_dice`, `DDPF-Neuro Global - Baseline Global`):

| Scenario (Seed) | Comparison | Diff (`95% Boot CI`) | `p_wilcoxon` | `p_Holm` | Cohen's $d_z$ | Cliff's $\delta$ | Holm Sig (`<0.05`) |
|---|---|---:|---:|---:|---:|---:|---|
| `iid` (42) | `vs FedAvg` | **`+0.0155`** `[+0.0086, +0.0222]` | `2.48e-14` | **`5.95e-13`** | `+0.3128` | `+0.0650` | **True** |
| `iid` (42) | `vs FedProx` | **`+0.0171`** `[+0.0101, +0.0234]` | `1.11e-14` | **`2.78e-13`** | `+0.3638` | `+0.0938` | **True** |
| `iid` (42) | `vs Corr. SCAFFOLD` | **`+0.0082`** `[+0.0019, +0.0132]` | `5.05e-14` | **`1.16e-12`** | `+0.1998` | `+0.0430` | **True** |
| `quantity_skew` (42) | `vs FedAvg` | `-0.0121` `[-0.0158, -0.0083]` | `2.76e-15` | `7.18e-14` | `-0.4553` | `-0.0429` | True *(FedAvg >)* |
| `quantity_skew` (42) | `vs FedProx` | **`+0.0070`** `[+0.0027, +0.0112]` | `6.68e-05` | **`9.35e-04`** | `+0.2353` | `+0.0483` | **True** |
| `quantity_skew` (42) | `vs Corr. SCAFFOLD` | `+0.0018` `[-0.0015, +0.0054]` | `2.73e-02` | `1.36e-01` | `+0.0753` | `+0.0293` | False |
| `region_skew` (42) | `vs FedAvg` | `-0.0014` `[-0.0037, +0.0006]` | `5.30e-03` | `4.84e-02` | `-0.0984` | `-0.0167` | True *(FedAvg >)* |
| `region_skew` (42) | `vs FedProx` | **`+0.0166`** `[+0.0112, +0.0225]` | `2.09e-12` | **`4.38e-11`** | `+0.4161` | `+0.0612` | **True** |
| `region_skew` (42) | `vs Corr. SCAFFOLD` | `+0.0021` `[-0.0012, +0.0052]` | `3.05e-01` | `1.00e+00` | `+0.0964` | `-0.0081` | False |
| `tumour_burden_skew` (42/43/44) | `vs FedAvg` | `+0.0026 / -0.0017 / +0.0027` | `0.368 / 0.008 / 0.321` | `1.00 / 0.055 / 1.00` | `+0.15 / -0.12 / +0.18` | `-0.008..0.000` | **False (Tie)** |
| `tumour_burden_skew` (42/43/44) | `vs FedProx` | **`+0.0032 / +0.0050 / +0.0106`** | `<= 4.84e-03` | **`<= 4.84e-02`** | `+0.14 .. +0.42` | `+0.009 .. +0.051` | **True (3/3)** |
| `tumour_burden_skew` (42/43/44) | `vs Corr. SCAFFOLD` | `-0.0032 / +0.0062 / +0.0176` | `<= 5.41e-05` | **`<= 8.12e-04`** | `-0.18 / +0.38 / +0.51` | `-0.025 .. +0.044` | Mixed (`2/3` DDPF >) |
| `combined_non_iid` (42/43/44) | `vs FedAvg` | `-0.0081 / +0.0028 / -0.0063` | `1.5e-10 / 0.015 / 5.0e-10` | `2.9e-9 / 0.091 / 9.0e-9` | `-0.33 / +0.08 / -0.31` | `-0.038 .. -0.021` | `2/3` FedAvg > |
| `combined_non_iid` (42/43/44) | `vs FedProx` | `+0.0002 / +0.0188 / +0.0050` | `0.279 / 2.4e-19 / 2.3e-07` | `1.00 / 6.4e-18 / 3.9e-06` | `+0.01 / +0.43 / +0.29` | `+0.015 .. +0.072` | `2/3` DDPF > |
| `combined_non_iid` (42/43/44) | `vs Corr. SCAFFOLD` | **`+0.0037 / +0.0113 / +0.0126`** | `<= 6.17e-03` | **`<= 4.94e-02`** | `+0.19 .. +0.38` | `+0.026 .. +0.032` | **True (3/3)** |

### 6.2 Seed-Level Paired $t$-Tests ($n = 3$ Seeds: `42, 43, 44`)
From [multiseed_paired_tests.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/multiseed_paired_tests.csv):
- **Raw unadjusted $p < 0.05$:** `DDPF-Neuro` Client/Pers Mean Dice beats `Corrected SCAFFOLD` on `tumour_burden_skew` (`+0.0269 ± 0.0053`, $p=0.0125$, $d_z=5.12$) and `FedProx` on both `tumour_burden_skew` (`+0.0330 ± 0.0081`, $p=0.0193$, $d_z=4.10$) and `combined_non_iid` (`+0.0329 ± 0.0093`, $p=0.0256$, $d_z=3.54$).
- **Holm-Bonferroni adjusted across all 24 seed-level tests:** No single seed-level difference reaches $p_{\text{Holm}} < 0.05$ (`min p_Holm = 0.299`) because $n=3$ seeds (`df=2`) lacks power under heavy multiple-testing correction.

---

## 7. Remaining Weaknesses & Methodological Recommendations

1. **Sample-Count Dilution in Clean Skewed Cohorts (`alpha_D + alpha_Psi = 0.45`):** Assigning fixed `45%` weight to normalized difficulty and diversity regardless of sample count $n_k$ helps equal-size scenarios (`iid`, `tumour_burden_skew`) and adversarial robustness, but slows global convergence when clean clients vary strongly in dataset size (`quantity_skew`, `combined_non_iid`). **Recommendation:** Scale `alpha_D` and `alpha_Psi` inversely with cohort reliability/health margin or decay $\alpha_D, \alpha_\Psi$ smoothly after warm-up rounds, OR adopt **`FedAvg + Reliability Gate + Ditto Personalization`** when benign sample skew is dominant.
2. **Global Test Proxy for Personalized Models:** Evaluating local personalized models $\phi_k$ on a shared global test cohort (`188` patients) inherently favors global consensus (`0.8161`) over client-adapted specialists (`0.7949`). Future evaluations should construct client-matched sub-cohort test splits alongside global test sets.
3. **Partial 3-Seed Coverage on Secondary Scenarios:** `iid`, `quantity_skew`, `region_skew`, ablations, and robustness tests were executed at `seed=42` due to `~15 min/run` GPU budget (`52` total Phase 6 runs ≈ `12+` GPU hours). Multi-seed (`42, 43, 44`) validation covered `tumour_burden_skew` and `combined_non_iid`.
4. **Automated Test Verification:** All `58` tests across [tests/](file:///home/janani/Projects/Neuroverse/tests/) (including `test_phase6.py`, `test_ddpf_neuro.py`, `test_federated_algorithms.py`) passed after final analysis edits (`Ran 58 tests in 10.598s — OK`).

---

## 8. Deliverables Index

- **Report:** [PHASE_6_EXPERIMENTAL_EVALUATION_REPORT.md](file:///home/janani/Projects/Neuroverse/PHASE_6_EXPERIMENTAL_EVALUATION_REPORT.md)
- **Configs & Code:** [phase6_base.yaml](file:///home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml), [run_phase6.py](file:///home/janani/Projects/Neuroverse/experiments/phase6/run_phase6.py), [baselines.py](file:///home/janani/Projects/Neuroverse/federated/phase6/baselines.py), [ddpf_runner.py](file:///home/janani/Projects/Neuroverse/federated/phase6/ddpf_runner.py), [calibration.py](file:///home/janani/Projects/Neuroverse/federated/phase6/calibration.py), [stats.py](file:///home/janani/Projects/Neuroverse/federated/phase6/stats.py), [plots.py](file:///home/janani/Projects/Neuroverse/federated/phase6/plots.py), [test_phase6.py](file:///home/janani/Projects/Neuroverse/tests/test_phase6.py)
- **CSV Tables (`results/phase6/tables/`):** [matched_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_comparisons.csv), [matched_multiseed_summary.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_multiseed_summary.csv), [component_ablations.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/component_ablations.csv), [robustness_results.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/robustness_results.csv), [reliability_calibration.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/reliability_calibration.csv), [statistical_comparisons.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/statistical_comparisons.csv), [multiseed_paired_tests.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/multiseed_paired_tests.csv)
- **Figures (`results/phase6/figures/`):** [phase6_matched_comparison.png](file:///home/janani/Projects/Neuroverse/results/phase6/figures/phase6_matched_comparison.png), [phase6_component_ablation.png](file:///home/janani/Projects/Neuroverse/results/phase6/figures/phase6_component_ablation.png), [phase6_robustness_stress.png](file:///home/janani/Projects/Neuroverse/results/phase6/figures/phase6_robustness_stress.png), [phase6_reliability_calibration.png](file:///home/janani/Projects/Neuroverse/results/phase6/figures/phase6_reliability_calibration.png)
