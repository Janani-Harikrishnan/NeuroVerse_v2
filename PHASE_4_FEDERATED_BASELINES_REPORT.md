# Phase 4: Federated Learning Baselines Report

## 1. Objective

Phase 4 implements, validates, and experimentally evaluates four standard federated learning (FL) baseline algorithms—**FedAvg**, **FedProx**, **SCAFFOLD**, and **FedBN**—for multimodal 3D brain tumor segmentation on BraTS 2021 using a common **3D U-Net** backbone within the **Flower `1.30.0`** simulation framework. The primary goals are:

1. Build a clean, modular, reproducible FL codebase reusing the verified Phase 2C preprocessed dataset (`1,251` BraTS 2021 patients) and Phase 3 3D U-Net, `DiceCELoss`, and BraTS region evaluation pipeline.
2. Enforce strict train/validation/test isolation so that clients only access their assigned Phase 1C training partitions (`876` patients), validation (`187` patients) governs model/round selection, and the held-out test set (`188` patients) is evaluated strictly once on the frozen selected checkpoint.
3. Quantify segmentation performance (Whole Tumor `WT`, Tumor Core `TC`, Enhancing Tumor `ET`, Mean Dice, IoU, Precision, Recall, `HD95`), cross-client fairness (`Mean-client`, `Worst-client`, `Client Std`), runtime, peak VRAM, and communication overhead across IID and heterogeneous non-IID client partitions prior to developing the proposed **DDPF-Neuro** framework.

---

## 2. Dataset and Client Setup

### 2.1 Preprocessed BraTS 2021 Splits
All experiments operate on the Phase 2C preprocessed `.npz` volumes (`[4, 240, 240, 155]` `float32` MRI ordered `[FLAIR, T1, T1ce, T2]`, `[240, 240, 155]` `uint8` masks remapped `{0: Background, 1: NCR/NET, 2: Edema, 4 -> 3: Enhancing Tumor}`):

| Split | Patients | Role in Phase 4 |
|---|---:|---|
| Training (`train_patients.csv`) | 876 | Partitioned across 5 simulated clients (`C1`–`C5`) per scenario |
| Validation (`val_patients.csv`) | 187 | Global (or client-personalized for FedBN) round selection only |
| Held-out Test (`test_patients.csv`) | 188 | Frozen final checkpoint evaluation only (never used for selection/tuning) |
| **Total** | **1,251** | Zero overlap; zero patient duplication |

### 2.2 Phase 1C Simulated Client Scenarios (`C1`–`C5`)
Each scenario partitions the exact same `876` training patients across `5` clients with zero leakage from validation or test sets:

| Scenario | `C1` | `C2` | `C3` | `C4` | `C5` | Total | Heterogeneity Type |
|---|---:|---:|---:|---:|---:|---:|---|
| `iid` | 176 | 175 | 175 | 175 | 175 | 876 | Balanced uniform split |
| `quantity_skew` | 53 | 88 | 140 | 228 | 367 | 876 | Sample count imbalance (`53` to `367` patients) |
| `tumour_burden_skew` | 176 | 175 | 175 | 175 | 175 | 876 | Skewed tumor voxel burden across clients |
| `region_skew` | 176 | 175 | 175 | 175 | 175 | 876 | Skewed relative prevalence of labels `1`, `2`, `3` |
| `combined_non_iid` | 60 | 100 | 150 | 230 | 336 | 876 | Simultaneous quantity, burden, and region skew |

---

## 3. Flower Implementation and Version

- **Installed Framework:** `flwr==1.30.0` with Ray `2.51.1` simulation backend (`flwr.simulation.run_simulation`).
- **Modern API Usage:** Implemented using Flower `1.30.0` `ServerApp`, `ClientApp`, `Message`, `RecordDict`, `ArrayRecord`, `MetricRecord`, and `ConfigRecord` (`federated/clients/brats_client.py`, `federated/server/brats_server.py`, `federated/strategies/algorithms.py`, `federated/simulation/runner.py`).

### API Migration & Compatibility Notes Observed in Flower `1.30.0`
1. **Lazy `torch` import inside Ray actors:** `ArrayRecord.to_torch_state_dict()` inspects `sys.modules.get("torch")` rather than importing `torch` on demand. Inside isolated Ray `ClientAppActor` worker processes, calling `import torch` inside `@client_app.train` and `@client_app.evaluate` is required before deserializing `ArrayRecord`.
2. **Multi-`ArrayRecord` reply validation in `FedAvg._check_and_log_replies`:** Flower `1.30.0`'s base `FedAvg` enforces `validate_message_reply_consistency`, which expects a single `ArrayRecord` per reply. Because SCAFFOLD transmits both updated weights (`arrays`) and control-variate updates (`delta_c`), `NeuroverseScaffold.aggregate_train` extracts and pops `"delta_c"` from reply `RecordDict`s prior to calling `_check_and_log_replies`.
3. **Ray single-GPU allocation:** To prevent multiple clients from exhausting the `7.53 GB` VRAM, Ray is configured with `init_args={"num_gpus": 1, "ignore_reinit_error": True}` and `client_resources={"num_cpus": 4, "num_gpus": 1.0}`, enforcing sequential single-GPU client execution without oversubscription.
4. **Simulation entrypoint note:** `flwr.simulation.run_simulation` remains supported in `1.30.0` (with a deprecation notice favoring the `flwr run` CLI) and was used so scripted sweeps and checkpoint/resume control remain reproducible from `experiments/federated/run_federated.py`.

---

## 4. Algorithm Descriptions

All algorithms share the MONAI `UNet` 3D backbone (`in_channels=4`, `out_channels=4`, `channels=[32, 64, 128, 256, 320]`, `strides=[2, 2, 2, 2]`, `num_res_units=2`, `dropout=0.0`) and `DiceCELoss` (`lambda_dice=1.0`, `lambda_ce=1.0`).

1. **FedAvg (`NeuroverseFedAvg`):**
   - Server broadcasts global parameters $w^t$; each client runs `local_epochs=1` of AdamW (`lr=5e-4`, `weight_decay=1e-5`) and returns $w_k^{t+1}$.
   - Server computes sample-weighted average $w^{t+1} = \sum_k \frac{n_k}{N} w_k^{t+1}$ (`12,872,425` trainable parameters with `InstanceNorm3d`, matching the centralized 3D U-Net).

2. **FedProx (`NeuroverseFedProx`):**
   - Adds a proximal regularization penalty $\frac{\mu}{2} \| w - w^t \|_2^2$ (`proximal_mu=0.01`, computed in `float32`) to the local `DiceCELoss` (`compute_proximal_term` in `federated/training/local_trainer.py`) to constrain client drift from the received global weights $w^t$.
   - Server aggregates client models with sample-count weighting.

3. **SCAFFOLD (`NeuroverseScaffold`):**
   - Maintains server control variate $c$ and persistent per-client control variates $c_k$ (`12,872,425` entries each, persisted on disk under `client_states/`).
   - During local SGD/AdamW steps, client gradients are corrected via $g \leftarrow g + (c - c_k)$. After local training, Option I mean-gradient estimation computes $c_k^{\text{new}}$ and $\Delta c_k = c_k^{\text{new}} - c_k$; the server updates $w^{t+1} = \sum_k \frac{n_k}{N} w_k^{t+1}$ and $c^{t+1} = c^t + \frac{1}{K}\sum_k \Delta c_k$.
   - Doubles per-round communication payload (`982.301 MB/round` vs `491.15 MB/round`) because control variates are exchanged alongside weights.

4. **FedBN (`NeuroverseFedBN`):**
   - Because the centralized 3D U-Net (`norm="INSTANCE"`) uses `InstanceNorm3d(affine=False, track_running_stats=False)` with `0` normalization parameters or buffers, FedBN uses `UNet(..., norm=("batch", {"affine": True, "track_running_stats": True}))` (`12,876,529` total parameters across `17` `BatchNorm3d` modules).
   - Exactly **`85` BatchNorm state keys** (`weight`, `bias`, `running_mean`, `running_var`, `num_batches_tracked`) remain strictly local per client (`client_states/`), while only the **`63` non-BatchNorm keys** are transmitted and aggregated on the server.
   - Validation and held-out test evaluation for FedBN evaluate each client's personalized model (aggregated non-BN weights + that client's local BN state) on the global split, reporting both per-client metrics and their cross-client mean (`global_val_metrics` / `per_client_test_summary`). Server-averaged non-BN + averaged BN metrics are also recorded separately in `federated_baselines_detailed.csv`.

---

## 5. Experimental Configuration

From `configs/federated/fl_base.yaml`:

| Parameter | Value |
|---|---|
| Random Seed | `42` |
| Clients (`K`) & Participation | `5` (`C1`–`C5`), `fraction_train = 1.0` |
| Communication Rounds | `10` |
| Local Epochs per Round | `1` |
| Input Patch Size | `[96, 96, 96]`, `patches_per_load = 2`, `tumor_bias_prob = 0.70` |
| Batch Size | `1` patient (`2` patches/step), `num_workers = 4` |
| Optimizer | `AdamW(lr=5e-4, weight_decay=1e-5)` |
| Loss | `DiceCELoss(lambda_dice=1.0, lambda_ce=1.0)` computed in `float32` |
| Mixed Precision & Clipping | Native `torch.amp.autocast("cuda", dtype=torch.bfloat16)`, `grad_clip_norm = 1.0` |
| FedProx Coefficient ($\mu$) | `0.01` |
| Validation Interval | Every `2` rounds (`2, 4, 6, 8, 10`) for FedAvg/FedProx/SCAFFOLD; every `5` rounds (`5, 10`) for FedBN (personalized 5-client eval cost optimization) |
| Sliding-Window Evaluation | `roi_size=[96, 96, 96]`, `sw_batch_size=4`, `overlap=0.25` |

---

## 6. Hardware and Software Environment

Directly observed in the active `fast_gpu` Conda environment:
- **GPU:** `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.53 GB` VRAM)
- **OS & RAM:** Ubuntu Linux, `32 GB` system RAM
- **Python:** `3.10.19`
- **PyTorch / CUDA:** `2.10.0+cu128` (`CUDA available: True`, `CUDA 12.8`)
- **MONAI:** `1.6.0`
- **Flower / Ray:** `flwr==1.30.0`, `ray==2.51.1`
- **NumPy:** `2.2.6`

All 12 FL simulations executed on GPU (`peak_client_vram_gb` = `0.659 GB` for FedAvg/FedBN and `0.756 GB` for FedProx/SCAFFOLD, reflecting the extra reference/control-variate state tensor).

---

## 7. Training and Validation Results

### 7.1 Validation-Selected Rounds & Global Validation Scores (`187` Val Patients)

| Algorithm | Scenario | Val Interval | Best Round | Val Mean Dice | Initial Round Train Loss (`R1`) | Final Round Train Loss (`R10`) |
|---|---|---:|---:|---:|---:|---:|
| FedAvg | IID | 2 | 10 | `0.7892` | `1.4493` | `0.4627` |
| FedAvg | Quantity Skew | 2 | 10 | `0.8064` | `1.3734` | `0.4228` |
| FedAvg | Tumour-Burden Skew | 2 | 10 | `0.7518` | `1.4006` | `0.4311` |
| FedAvg | Region Skew | 2 | 8 | `0.7827` | `1.3994` | `0.4335` (`0.4617` at R8) |
| FedAvg | Combined Non-IID | 2 | 10 | `0.8164` | `1.3159` | `0.4020` |
| FedProx | IID | 2 | 10 | `0.7773` | `1.4757` | `0.4941` |
| FedProx | Combined Non-IID | 2 | 10 | `0.8012` | `1.3580` | `0.4420` |
| SCAFFOLD | IID | 2 | 4 | `0.6988` | `1.4493` | `0.5613` (`0.6139` at R4) |
| SCAFFOLD | Combined Non-IID | 2 | 2 | `0.7148` | `1.3159` | `0.5653` (`0.6794` at R2) |
| FedBN | IID | 5 | 10 | `0.7860` | `1.4417` | `0.4423` |
| FedBN | Region Skew | 5 | 10 | `0.7639` | `1.3797` | `0.4305` |
| FedBN | Combined Non-IID | 5 | 10 | `0.7753` | `1.3012` | `0.4022` |

### 7.2 Convergence Dynamics
- **FedAvg & FedProx:** Smooth monotonic training-loss reduction and steady validation Dice growth across rounds `2 -> 10` (e.g., FedAvg IID `0.6182 -> 0.7892`; FedAvg Combined Non-IID `0.6992 -> 0.8164`). Under `tumour_burden_skew`, FedAvg exhibited noticeable validation oscillation (`0.7276` at R6, dropping to `0.7026` at R8 before recovering to `0.7518` at R10).
- **FedBN:** Improved smoothly from R5 to R10 across all three evaluated scenarios (`IID`: `0.7433 -> 0.7860`; `Region Skew`: `0.7310 -> 0.7639`; `Combined Non-IID`: `0.7627 -> 0.7753`).
- **SCAFFOLD:** Converged cleanly in rounds `1–2`/`4`, then plateaued/degraded (`IID` peaked at R4 `0.6988` then dropped to `0.6109`–`0.6555`; `Combined Non-IID` peaked at R2 `0.7148` then fell to `0.5216` at R10). Resetting per-round `AdamW` adaptive second-moment estimates while applying static Option I gradient drift corrections `(c - c_k)` caused step-size instability in later rounds.

---

## 8. Held-Out Test Results (`188` Test Patients)

**Data-isolation note:** Validation (`187` patients) exclusively selected the best round checkpoint (`best_round`). The `188` test patients were evaluated strictly once on each frozen checkpoint.

### 8.1 Primary Baseline Comparison Table
*(For FedAvg, FedProx, and SCAFFOLD, global model metrics on `188` test patients are reported alongside 5-client post-local-update statistics. For FedBN, the primary Test Mean / WT / TC / ET / Worst-client / Mean-client Dice metrics reflect the 5 personalized client models—which retain client-local BatchNorm states—evaluated on the `188` test patients, matching `results/tables/federated/federated_baselines_comparison.csv`.)*

| Algorithm | Scenario | Val Mean Dice | Test Mean Dice | WT Dice | TC Dice | ET Dice | Worst-client Dice | Mean-client Dice | Client Std | Training Time (s) | Comm Cost (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FedAvg | IID | 0.7892 | 0.7918 | 0.8331 | 0.7963 | 0.7459 | 0.7420 | 0.7648 | 0.0165 | 1377.20 | 4911.50 |
| FedAvg | Quantity Skew | 0.8064 | 0.8044 | 0.8582 | 0.8040 | 0.7510 | 0.7426 | 0.7841 | 0.0275 | 772.27 | 4911.50 |
| FedAvg | Tumour-Burden Skew | 0.7518 | 0.7551 | 0.7888 | 0.7540 | 0.7226 | 0.6151 | 0.6993 | 0.0721 | 857.53 | 4911.50 |
| FedAvg | Region Skew | 0.7827 | 0.7834 | 0.8399 | 0.7774 | 0.7330 | 0.7273 | 0.7454 | 0.0148 | 770.72 | 4911.50 |
| FedAvg | Combined Non-IID | 0.8164 | 0.8171 | 0.8648 | 0.8163 | 0.7702 | 0.7435 | 0.7726 | 0.0250 | 759.94 | 4911.50 |
| FedProx | IID | 0.7773 | 0.7841 | 0.8340 | 0.7757 | 0.7426 | 0.6989 | 0.7534 | 0.0309 | 780.49 | 4911.50 |
| FedProx | Combined Non-IID | 0.8012 | 0.8009 | 0.8514 | 0.7959 | 0.7554 | 0.7131 | 0.7511 | 0.0259 | 773.19 | 4911.50 |
| SCAFFOLD | IID | 0.6988 | 0.7066 | 0.7706 | 0.6706 | 0.6787 | 0.6102 | 0.6793 | 0.0469 | 840.23 | 9823.01 |
| SCAFFOLD | Combined Non-IID | 0.7148 | 0.7246 | 0.7758 | 0.7053 | 0.6929 | 0.6515 | 0.6832 | 0.0293 | 818.50 | 9823.01 |
| FedBN | IID | 0.7860 | 0.7886 | 0.8460 | 0.7733 | 0.7465 | **0.7729** | **0.7886** | **0.0104** | 869.79 | 4911.50 |
| FedBN | Region Skew | 0.7639 | 0.7676 | 0.8384 | 0.7240 | 0.7405 | **0.7546** | **0.7676** | **0.0140** | 874.56 | 4911.50 |
| FedBN | Combined Non-IID | 0.7753 | 0.7790 | 0.8275 | 0.7633 | 0.7462 | 0.7430 | **0.7790** | 0.0253 | 875.06 | 4911.50 |

*(Note: In `federated_baselines_detailed.csv`, FedBN's BN-averaged global aggregate test Mean Dice was `0.7920` on IID, `0.7737` on Region Skew, and `0.7883` on Combined Non-IID.)*

### 8.2 Extended Test Metrics (IoU, Precision, Recall, Boundary HD95)
From `results/tables/federated/federated_baselines_detailed.csv` (with `HD95` empty-mismatch handling matching Phase 3: valid cases where both GT and prediction are non-empty, reporting empty-mismatch count separately):

| Algorithm | Scenario | Mean IoU | Mean Precision | Mean Recall | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) | Mean HD95 (mm) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FedAvg | IID | 0.6958 | 0.7995 | 0.8332 | 36.9516 | 26.1432 | 21.5258 | 28.4733 |
| FedAvg | Quantity Skew | 0.7148 | 0.7867 | 0.8750 | 28.3920 | 27.3725 | 22.0972 | 26.2959 |
| FedAvg | Tumour-Burden Skew | 0.6528 | 0.7458 | 0.8374 | 47.6794 | 39.6004 | 32.5602 | 40.2012 |
| FedAvg | Region Skew | 0.6875 | 0.7896 | 0.8367 | 28.8060 | 30.3440 | 24.5899 | 28.1756 |
| FedAvg | Combined Non-IID | 0.7285 | 0.8321 | 0.8440 | 29.9169 | 21.6572 | 16.8320 | 23.1654 |
| FedProx | IID | 0.6853 | 0.7925 | 0.8266 | 37.6676 | 34.9661 | 23.3999 | 32.3329 |
| FedProx | Combined Non-IID | 0.7083 | 0.8223 | 0.8270 | 30.5556 | 24.9214 | 20.2334 | 25.4900 |
| SCAFFOLD | IID | 0.5903 | 0.7152 | 0.7703 | 47.5841 | 50.0865 | 44.0415 | 47.3755 |
| SCAFFOLD | Combined Non-IID | 0.6080 | 0.7373 | 0.7826 | 44.4710 | 35.8663 | 30.6783 | 37.2154 |
| FedBN | IID | 0.7038 | 0.8579 | 0.7862 | **13.2078** | **12.3909** | **11.1815** | **12.7531** |
| FedBN | Region Skew | 0.6830 | 0.8645 | 0.7492 | **12.7649** | **14.0274** | **11.9221** | **13.2332** |
| FedBN | Combined Non-IID | 0.7033 | 0.8726 | 0.7713 | **14.0127** | **11.2260** | **9.8283** | **12.2407** |

**Key boundary finding:** Switching from `InstanceNorm3d` (`FedAvg`/`FedProx`/`SCAFFOLD`, Mean HD95 `23.17–47.38 mm`) to client-personalized `BatchNorm3d` (`FedBN`, Mean HD95 **`12.24–13.23 mm`**) reduced boundary Hausdorff errors by roughly half and approached centralized `HD95` (`11.64 mm`), while simultaneously boosting Precision (`0.8579–0.8726` vs `0.7152–0.8321`).

---

## 9. Per-Client Analysis

From `results/tables/federated/federated_per_client_results.csv` (all `C1`–`C5` models evaluated on the `188` test patients):

| Algorithm | Scenario | `C1` Dice | `C2` Dice | `C3` Dice | `C4` Dice | `C5` Dice | Worst Client | Spread (Max - Min) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| FedAvg | IID | 0.7538 | 0.7708 | 0.7823 | 0.7420 | 0.7753 | `C4` (0.7420) | 0.0403 |
| FedAvg | Quantity Skew | 0.7426 | 0.8172 | 0.7963 | 0.7869 | 0.7774 | `C1` (0.7426) | 0.0746 |
| FedAvg | Tumour-Burden Skew | 0.6689 | 0.7729 | 0.7768 | 0.6151 | 0.6628 | `C4` (0.6151) | **0.1617** |
| FedAvg | Region Skew | 0.7383 | 0.7627 | 0.7585 | 0.7403 | 0.7273 | `C5` (0.7273) | 0.0354 |
| FedAvg | Combined Non-IID | 0.7586 | 0.7724 | 0.7435 | 0.7781 | 0.8104 | `C3` (0.7435) | 0.0669 |
| FedProx | IID | 0.7637 | 0.7698 | 0.7611 | 0.6989 | 0.7735 | `C4` (0.6989) | 0.0746 |
| FedProx | Combined Non-IID | 0.7453 | 0.7462 | 0.7131 | 0.7736 | 0.7772 | `C3` (0.7131) | 0.0641 |
| SCAFFOLD | IID | 0.7057 | 0.7328 | 0.6102 | 0.6880 | 0.6596 | `C3` (0.6102) | 0.1226 |
| SCAFFOLD | Combined Non-IID | 0.6685 | 0.6682 | 0.6515 | 0.7211 | 0.7069 | `C3` (0.6515) | 0.0696 |
| FedBN | IID | 0.7894 | 0.7994 | 0.7851 | 0.7962 | 0.7729 | `C5` (0.7729) | **0.0265** |
| FedBN | Region Skew | 0.7546 | 0.7564 | 0.7623 | 0.7855 | 0.7793 | `C1` (0.7546) | **0.0309** |
| FedBN | Combined Non-IID | 0.7621 | 0.7924 | 0.7960 | 0.7430 | 0.8014 | `C4` (0.7430) | 0.0584 |

### Client Heterogeneity Observations
1. **Tumour-Burden Skew causes severe local divergence under FedAvg:** `C4` (`0.6151`), `C5` (`0.6628`), and `C1` (`0.6689`) lag far behind `C2` (`0.7729`) and `C3` (`0.7768`), producing a `0.1617` Dice spread and `Client Std = 0.0721`.
2. **Small clients under-perform under Quantity Skew & Combined Non-IID:** Under `quantity_skew`, the smallest client (`C1`, `53` patients) has the worst local Dice (`0.7426`), whereas larger/mid-sized clients achieve `0.7774–0.8172`. Under `combined_non_iid`, FedAvg's largest client `C5` (`336` patients) reaches `0.8104` while smaller clients `C3` (`0.7435`) and `C1` (`0.7586`) lag—confirming why difficulty-aware and diversity-preserving aggregation is needed.
3. **FedBN improves client-level consistency:** Across IID and Region Skew, FedBN delivers both the highest mean-client Dice (`0.7886` and `0.7676`) and the tightest cross-client variance (`Std = 0.0104` and `0.0140`).

---

## 10. Runtime, VRAM, and Communication Analysis

- **Payload per Round (5 clients download + upload):**
  - **FedAvg / FedProx / FedBN:** `257,504,225` bytes downstream + `257,504,225` bytes upstream = **`491.15 MB/round`** (`4,911.50 MB` over 10 rounds; non-BN parameter payload is virtually identical for FedBN vs full InstanceNorm3d).
  - **SCAFFOLD:** `515,008,450` bytes downstream + `515,008,450` bytes upstream = **`982.301 MB/round`** (`9,823.01 MB` over 10 rounds, `2.0x` overhead for control variates).
- **Wall-Clock Runtime:**
  - FedAvg (`quantity_skew`, `region_skew`, `combined_non_iid`, `tumour_burden_skew`): `759.94–857.53 s` (~12.7–14.3 min). *(The initial `FedAvg IID` pilot took `1377.20 s` due to cold OS page-cache `.npz` I/O on rounds 1–8 before dropping to `~62 s/round` in rounds 9–10.)*
  - FedProx: `773.19–780.49 s` (~13 min).
  - SCAFFOLD: `818.50–840.23 s` (~14 min).
  - FedBN: `869.79–875.06 s` (~14.5 min, including 5-client personalized validation at rounds 5 & 10 and 5-client personalized test evaluation).
- **Peak Client GPU VRAM:** `0.659 GB` (FedAvg, FedBN) and `0.756 GB` (FedProx, SCAFFOLD) — comfortably within the `7.53 GB` RTX 5060 Laptop GPU budget.

---

## 11. Comparison with Centralized Baselines

| Setting | Norm | Total Train Budget | Val Mean Dice | Test Mean Dice | WT Dice | TC Dice | ET Dice | Mean HD95 (mm) | Wall Time (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Centralized 3D U-Net (Phase 3, seed 42) | InstanceNorm | 15 global epochs | 0.8764 | 0.8660 | 0.9062 | 0.8755 | 0.8163 | 11.6359 | 864.49 |
| FedAvg — Combined Non-IID (Best Global FL) | InstanceNorm | 10 rounds × 1 local epoch | 0.8164 | 0.8171 | 0.8648 | 0.8163 | 0.7702 | 23.1654 | 759.94 |
| FedAvg — IID | InstanceNorm | 10 rounds × 1 local epoch | 0.7892 | 0.7918 | 0.8331 | 0.7963 | 0.7459 | 28.4733 | 1377.20 |
| FedBN — IID (Personalized Client Avg) | BatchNorm (local) | 10 rounds × 1 local epoch | 0.7860 | 0.7886 | 0.8460 | 0.7733 | 0.7465 | **12.7531** | 869.79 |
| FedAvg — Tumour-Burden Skew | InstanceNorm | 10 rounds × 1 local epoch | 0.7518 | 0.7551 | 0.7888 | 0.7540 | 0.7226 | 40.2012 | 857.53 |

Centralized training outperforms 10-round federated baselines (`0.8660` vs `0.7551–0.8171` Test Mean Dice), reflecting three structural differences: (1) centralized training runs `15` epochs with a continuous `CosineAnnealingLR` schedule and persistent `AdamW` moments, whereas FL runs `10` communication rounds (`1` local epoch/round) with per-round optimizer state resets and non-IID client drift; (2) client splits fragment effective gradient alignment; and (3) `FedAvg` combined non-IID actually out-scores `FedAvg` IID (`0.8171` vs `0.7918`) at round 10 because sample-count weighting (`n_k / 876`) implicitly focuses updates on larger clients (`C5=336, C4=230`), yet leaves smaller clients behind (`Worst-client = 0.7435`).

---

## 12. Limitations

1. **Single Seed (`42`):** All Phase 4 runs use `seed=42` with `10` communication rounds and `1` local epoch due to single-GPU simulation budget; multi-seed variance is not yet measured.
2. **Global Validation / Test Proxy:** Client partitions come from a single BraTS patient-level split, so validation (`187` patients) and test (`188` patients) are global cohorts rather than 5 separate client-held clinical test sets.
3. **SCAFFOLD Optimizer Interaction:** Per-round fresh `AdamW` instantiation combined with Option I static `(c - c_k)` drift correction destabilized later rounds (`R5–R10`). Testing plain SGD or persistent local AdamW states with SCAFFOLD is deferred as follow-up analysis.
4. **FedBN Validation Frequency:** FedBN validated at `val_interval=5` (`R5`, `R10`) rather than every `2` rounds to keep 5-client sliding-window validation runtime tractable.
5. **Per-Client HD95 Scope:** To reduce runtime, per-client test `HD95` (`federated_per_client_results.csv`) was skipped for global-model algorithms (`FedAvg`, `FedProx`, `SCAFFOLD`, where global `HD95` is computed directly) and explicitly computed for `FedBN` (where per-client models are the primary outputs).

---

## 13. Unexecuted Experiments

Out of the `4 algorithms × 5 scenarios = 20` full matrix cells, **`12` prioritized experiments completed** and **`8` cells remain intentionally unexecuted** to stay within single-GPU time constraints (`~13–15 min` per run):

| Algorithm | Executed Scenarios | Unexecuted Scenarios (Do Not Claim Executed) |
|---|---|---|
| **FedAvg** | `iid`, `quantity_skew`, `tumour_burden_skew`, `region_skew`, `combined_non_iid` (`5/5`) | *None* |
| **FedProx** | `iid`, `combined_non_iid` (`2/5`) | `quantity_skew`, `tumour_burden_skew`, `region_skew` |
| **SCAFFOLD** | `iid`, `combined_non_iid` (`2/5`) | `quantity_skew`, `tumour_burden_skew`, `region_skew` |
| **FedBN** | `iid`, `region_skew`, `combined_non_iid` (`3/5`) | `quantity_skew`, `tumour_burden_skew` |

---

## 14. Reproducibility Instructions

Activate the `fast_gpu` Conda environment and execute from `/home/janani/Projects/Neuroverse`:

```bash
conda activate fast_gpu

# 1. Run full unit & integration test suite
python -m unittest discover -s /home/janani/Projects/Neuroverse/tests -v

# 2. Run FedAvg across all 5 scenarios (10 rounds, val every 2 rounds)
python experiments/federated/run_federated.py \
  --algorithms fedavg \
  --scenarios iid quantity_skew tumour_burden_skew region_skew combined_non_iid \
  --rounds 10 --val-interval 2

# 3. Run FedProx and SCAFFOLD on IID and Combined Non-IID
python experiments/federated/run_federated.py \
  --algorithms fedprox scaffold \
  --scenarios iid combined_non_iid \
  --rounds 10 --val-interval 2

# 4. Run FedBN on IID, Region Skew, and Combined Non-IID (val every 5 rounds)
python experiments/federated/run_federated.py \
  --algorithms fedbn \
  --scenarios iid region_skew combined_non_iid \
  --rounds 10 --val-interval 5

# 5. Regenerate all tables and figures from existing run logs
python experiments/federated/run_federated.py --aggregate-only
```

### Generated Artifacts
- **Code & Config:** `configs/federated/fl_base.yaml`, `experiments/federated/run_federated.py`, `federated/{utils/state.py, models/unet_fl.py, training/local_trainer.py, evaluation/fl_evaluator.py, evaluation/fl_plots.py, strategies/algorithms.py, clients/brats_client.py, server/brats_server.py, simulation/runner.py}`, `tests/test_federated_algorithms.py`
- **Tables & Summary:** `results/tables/federated/{federated_baselines_comparison.csv, federated_baselines_detailed.csv, federated_per_round_results.csv, federated_per_client_results.csv}`, `results/logs/federated/federated_experiments_summary.json`
- **Figures:** `results/figures/federated/{fl_training_loss_curves.png, fl_val_dice_curves.png, fl_region_dice_comparison.png, fl_algorithm_scenario_heatmap.png, fl_mean_vs_worst_client.png, fl_per_client_performance.png, fl_comm_and_runtime.png}`
- **Checkpoints & Run Logs:** `results/checkpoints/federated/<algo>_<scenario>_seed42/` and `results/logs/federated/<algo>_<scenario>_seed42/` for all 12 executed runs.
