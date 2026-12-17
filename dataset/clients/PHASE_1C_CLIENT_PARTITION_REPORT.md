# Phase 1C Client Partition Report (IID & Non-IID Scenarios)

**Generated (UTC):** `2026-12-08T16:44:57.211442+00:00`  
**Random Seed:** `42` (`numpy.random.Generator(PCG64(42))`)  
**Source Patients:** `dataset/splits/train_patients.csv` (`876` unique patients ONLY)  
**Exclusion Confirmation:** Validation (`187` patients) and Test (`188` patients) were **strictly excluded** from all client partitions; `/home/janani/Neuroverse/BraTS2021_Training_Data.tar` was never modified or extracted.

---

## 1. Partitioning Methodology & Client Allocation Strategy

All five scenarios partition the exact `876` training patients across five simulated clinical sites (`C1`–`C5`) without duplication or omission, referencing only original TAR member paths:

1. **Scenario A — `iid`:** Stratified round-robin dealing across Phase 1B strata (`PCG64(42)`), yielding balanced counts (`176, 175, 175, 175, 175`), matched tumour burden, and matched subregion proportions.
2. **Scenario B — `quantity_skew`:** Capacity-weighted stratified sampling with explicit skewed site sizes `[53, 88, 140, 228, 367]` (~`6.92x` ratio), isolating dataset-size heterogeneity while keeping composition representative.
3. **Scenario C — `tumour_burden_skew`:** Balanced capacities `[176, 175, 175, 175, 175]` with Gumbel-perturbed Gaussian affinity over normalized `tumor_voxels` rank toward site quantiles `(0.10, 0.30, 0.50, 0.70, 0.90)` (`T=0.35`), creating overlapping yet strongly shifted lesion-size distributions.
4. **Scenario D — `region_skew`:** Balanced capacities `[176, 175, 175, 175, 175]` with Gumbel-perturbed affinity over standardized subregion proportions `(p1, p2, p4)` toward 5 clinical archetypes: `C1` Edema-dominant, `C2` ET-rich, `C3` NCR/NET-rich, `C4` Mixed/Balanced, `C5` Active Core+ET.
5. **Scenario E — `combined_non_iid`:** Combines quantity skew `[60, 100, 150, 230, 336]` (~`5.60x` ratio) with joint 4D standardized `(tumor_burden, p1, p2, p4)` affinity matching (`C1` small/ET+NCR hard minority site, `C2` small-medium/edema, `C3` medium/NCR-rich, `C4` large/ET-rich, `C5` moderate-large/edema-mixed dominant site).

---

## 2. Cross-Scenario Comparison Summary

| Scenario | Client Sizes (C1..C5) | Size CV | Mean Burden Range (Ratio) | L1 Prop Range | L2 Prop Range | L4 Prop Range |
|---|---|---:|---|---:|---:|---:|
| `iid` | [176, 175, 175, 175, 175] | 0.0023 | 0.0272% (1.03x) | 0.011 | 0.020 | 0.018 |
| `quantity_skew` | [53, 88, 140, 228, 367] | 0.6425 | 0.1945% (1.2x) | 0.029 | 0.035 | 0.033 |
| `tumour_burden_skew` | [176, 175, 175, 175, 175] | 0.0023 | 1.6960% (6.75x) | 0.048 | 0.036 | 0.075 |
| `region_skew` | [176, 175, 175, 175, 175] | 0.0023 | 0.2684% (1.29x) | 0.240 | 0.397 | 0.281 |
| `combined_non_iid` | [60, 100, 150, 230, 336] | 0.5617 | 0.6906% (2.2x) | 0.309 | 0.431 | 0.295 |

---

## 3. Detailed Per-Scenario Distribution & Validation Results

### A: IID (`dataset/clients/iid/`)
- **Validation Status:** `PASS` (`total=876`, zero leakage=`True`)
- **Cross-Client Heterogeneity:** size ratio `1.01x` (CV `0.0023`), mean burden range `0.0272%` (ratio `1.03x`), max subregion share range `(0.011, 0.020, 0.018)` for `(L1, L2, L4)`.

| Client | Patients | Mean Burden | Median Burden | Burden Range | Mean L1 Voxels | Mean L2 Voxels | Mean L4 Voxels | Mean Rel. Share (L1 / L2 / L4) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `C1` | 176 (20.09%) | 1.0715% | 0.9914% | [0.042%, 2.714%] | 14,725 | 58,698 | 22,237 | 0.137 / 0.617 / 0.246 |
| `C2` | 175 (19.98%) | 1.0715% | 0.9879% | [0.077%, 3.339%] | 13,918 | 59,885 | 21,863 | 0.142 / 0.621 / 0.237 |
| `C3` | 175 (19.98%) | 1.0595% | 1.0164% | [0.066%, 2.928%] | 13,721 | 59,200 | 21,672 | 0.141 / 0.615 / 0.244 |
| `C4` | 175 (19.98%) | 1.0734% | 0.9888% | [0.032%, 3.189%] | 13,210 | 60,778 | 21,844 | 0.131 / 0.621 / 0.249 |
| `C5` | 175 (19.98%) | 1.0867% | 0.9832% | [0.073%, 2.857%] | 14,586 | 60,705 | 21,730 | 0.135 / 0.635 / 0.231 |

### B: Quantity Skew (`dataset/clients/quantity_skew/`)
- **Validation Status:** `PASS` (`total=876`, zero leakage=`True`)
- **Cross-Client Heterogeneity:** size ratio `6.92x` (CV `0.6425`), mean burden range `0.1945%` (ratio `1.2x`), max subregion share range `(0.029, 0.035, 0.033)` for `(L1, L2, L4)`.

| Client | Patients | Mean Burden | Median Burden | Burden Range | Mean L1 Voxels | Mean L2 Voxels | Mean L4 Voxels | Mean Rel. Share (L1 / L2 / L4) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `C1` | 53 (6.05%) | 1.0744% | 1.1034% | [0.068%, 2.374%] | 15,056 | 58,027 | 22,841 | 0.145 / 0.614 / 0.242 |
| `C2` | 88 (10.05%) | 1.1502% | 1.0414% | [0.114%, 2.857%] | 14,073 | 65,479 | 23,135 | 0.141 / 0.645 / 0.214 |
| `C3` | 140 (15.98%) | 0.9557% | 0.9348% | [0.032%, 2.592%] | 11,460 | 54,755 | 19,107 | 0.117 / 0.644 / 0.239 |
| `C4` | 228 (26.03%) | 1.1339% | 1.0994% | [0.042%, 2.877%] | 14,387 | 62,654 | 24,189 | 0.132 / 0.620 / 0.247 |
| `C5` | 367 (41.89%) | 1.0601% | 0.9724% | [0.032%, 3.339%] | 14,637 | 58,970 | 21,038 | 0.146 / 0.610 / 0.245 |

### C: Tumour-Burden Skew (`dataset/clients/tumour_burden_skew/`)
- **Validation Status:** `PASS` (`total=876`, zero leakage=`True`)
- **Cross-Client Heterogeneity:** size ratio `1.01x` (CV `0.0023`), mean burden range `1.6960%` (ratio `6.75x`), max subregion share range `(0.048, 0.036, 0.075)` for `(L1, L2, L4)`.

| Client | Patients | Mean Burden | Median Burden | Burden Range | Mean L1 Voxels | Mean L2 Voxels | Mean L4 Voxels | Mean Rel. Share (L1 / L2 / L4) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `C1` | 176 (20.09%) | 0.2950% | 0.2816% | [0.032%, 0.765%] | 3,062 | 16,229 | 7,050 | 0.102 / 0.618 / 0.281 |
| `C2` | 175 (19.98%) | 0.6548% | 0.6636% | [0.263%, 1.093%] | 8,498 | 35,904 | 14,062 | 0.140 / 0.619 / 0.242 |
| `C3` | 175 (19.98%) | 1.0020% | 0.9885% | [0.633%, 1.428%] | 13,484 | 54,480 | 21,496 | 0.148 / 0.614 / 0.238 |
| `C4` | 175 (19.98%) | 1.4241% | 1.4106% | [1.020%, 2.096%] | 18,932 | 77,598 | 30,615 | 0.150 / 0.611 / 0.239 |
| `C5` | 175 (19.98%) | 1.9910% | 1.9157% | [1.089%, 3.339%] | 26,250 | 115,299 | 36,208 | 0.147 / 0.647 / 0.206 |

### D: Region Skew (`dataset/clients/region_skew/`)
- **Validation Status:** `PASS` (`total=876`, zero leakage=`True`)
- **Cross-Client Heterogeneity:** size ratio `1.01x` (CV `0.0023`), mean burden range `0.2684%` (ratio `1.29x`), max subregion share range `(0.240, 0.397, 0.281)` for `(L1, L2, L4)`.

| Client | Patients | Mean Burden | Median Burden | Burden Range | Mean L1 Voxels | Mean L2 Voxels | Mean L4 Voxels | Mean Rel. Share (L1 / L2 / L4) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `C1` | 176 (20.09%) | 1.0321% | 0.8778% | [0.062%, 2.928%] | 3,426 | 78,284 | 10,432 | 0.031 / 0.864 / 0.105 |
| `C2` | 175 (19.98%) | 0.9416% | 0.9326% | [0.032%, 2.592%] | 7,903 | 45,983 | 30,184 | 0.084 / 0.530 / 0.386 |
| `C3` | 175 (19.98%) | 1.2100% | 1.1711% | [0.186%, 3.339%] | 29,917 | 61,649 | 16,458 | 0.272 / 0.578 / 0.151 |
| `C4` | 175 (19.98%) | 1.1353% | 1.0459% | [0.042%, 2.877%] | 11,219 | 67,035 | 23,103 | 0.103 / 0.668 / 0.228 |
| `C5` | 175 (19.98%) | 1.0439% | 0.9272% | [0.073%, 2.692%] | 17,760 | 46,203 | 29,236 | 0.197 / 0.467 / 0.336 |

### E: Combined Non-IID (`dataset/clients/combined_non_iid/`)
- **Validation Status:** `PASS` (`total=876`, zero leakage=`True`)
- **Cross-Client Heterogeneity:** size ratio `5.6x` (CV `0.5617`), mean burden range `0.6906%` (ratio `2.2x`), max subregion share range `(0.309, 0.431, 0.295)` for `(L1, L2, L4)`.

| Client | Patients | Mean Burden | Median Burden | Burden Range | Mean L1 Voxels | Mean L2 Voxels | Mean L4 Voxels | Mean Rel. Share (L1 / L2 / L4) |
|---|---:|---:|---:|---|---:|---:|---:|---|
| `C1` | 60 (6.85%) | 0.5768% | 0.5249% | [0.120%, 1.280%] | 10,531 | 18,950 | 22,017 | 0.176 / 0.390 / 0.434 |
| `C2` | 100 (11.42%) | 0.6417% | 0.5693% | [0.085%, 2.119%] | 2,296 | 47,896 | 7,100 | 0.040 / 0.821 / 0.139 |
| `C3` | 150 (17.12%) | 1.0395% | 1.0127% | [0.073%, 2.780%] | 34,576 | 39,774 | 18,456 | 0.349 / 0.432 / 0.219 |
| `C4` | 230 (26.26%) | 1.2674% | 1.2172% | [0.032%, 3.339%] | 15,592 | 60,882 | 36,683 | 0.130 / 0.516 / 0.354 |
| `C5` | 336 (38.36%) | 1.1706% | 1.1282% | [0.032%, 3.189%] | 7,912 | 78,972 | 17,622 | 0.069 / 0.761 / 0.170 |


---

## 4. Visualization Artifacts (`results/figures/client_partitions/`)

- `client_patient_counts.png`
- `mean_tumour_burden_per_client.png`
- `tumour_region_distribution_per_client.png`
- `iid_vs_non_iid_comparison.png`

---

## 5. Limitations & Potential Biases

1. **Simulated Non-IID Axes:** Partitioning uses ground-truth mask voxel statistics (`tumor_voxels`, `count_label_1/2/4`) from `train_patients.csv`; real-world scanner/intensity domain shift (bias field, contrast, resolution) is not yet injected at the manifest level and will be handled in Phase 2/robustness pipelines if simulated.
2. **Stochastic Affinity Overlap:** Soft Gumbel-perturbed affinity intentionally leaves partial distribution overlap across Non-IID clients (rather than artificial hard disjoint cuts) so federated generalization and personalization remain well-posed.
3. **Minimum Client Size (`53` / `60` patients):** `C1` in `quantity_skew` (`53`) and `combined_non_iid` (`60`) is smaller than other sites, which increases local variance—an intentional stress test for `DDPF-Neuro`.
