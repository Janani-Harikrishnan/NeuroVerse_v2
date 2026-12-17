# Phase 4 Audit and Corrections

**Audit Date:** `2026-12-15`  
**Scope:** Read-only code, data, checkpoint, log, and report audit of Phase 4 (`FedAvg`, `FedProx`, `SCAFFOLD`, `FedBN`) prior to formalizing and implementing **DDPF-Neuro**.  
**Policy:** Historical Phase 4 checkpoints, CSVs, and JSON logs are preserved unmodified; discrepancies and confounds are documented here and corrected in future experimental protocols.

---

## Executive Summary of Audit Findings

| # | Audit Topic | Severity | Verdict / Status | Summary |
|---|---|---|---|---|
| 1 | `BatchNorm` vs `InstanceNorm` architectural confound | **High (Experimental Confound)** | Confirmed Confound | `FedBN` switches from `InstanceNorm3d` (`0` norm params) to `BatchNorm3d` (`+4,104` affine params, `85` state keys), confounding normalization type with local personalization. Controlled comparison (`FedAvg-BN` vs `FedBN`, or matching norm across ablations) is feasible and cheap (`~13–15 min/run`). |
| 2 | Preprocessed tensor dimensions in `PHASE_4_FEDERATED_BASELINES_REPORT.md` | **Medium (Doc Error)** | Confirmed Inaccuracy | `PHASE_4_FEDERATED_BASELINES_REPORT.md` line 16 erroneously states `[4, 240, 240, 155]` and `[240, 240, 155]`. Actual `.npz` volumes are foreground-cropped per patient (`D ∈ [106,155]`, `H ∈ [142,216]`, `W ∈ [125,185]`, mean volume fraction `0.4195`), padded dynamically only if `< 96³`. |
| 3 | SCAFFOLD control-variate & `AdamW` interaction | **High (Algorithmic Mismatch)** | Confirmed Divergence Mechanism | `local_trainer.py` averages minibatch trajectory gradients (not full-batch $\nabla F_i(w^t)$ Option I or parameter-delta Option II), injects `c - c_k` **before** `grad_clip_norm=1.0`, and feeds the corrected gradient into a **per-round reset `AdamW`** optimizer, breaking linear drift-correction guarantees and causing `R2/R4` peak followed by degradation. |
| 4 | Global-model vs personalized/per-client metrics separation | **High (Reporting Mixing)** | Confirmed Mixing | `federated_baselines_comparison.csv` mixes `global` test metrics (for `FedAvg`/`FedProx`/`SCAFFOLD`) with `mean_client` personalized metrics (for `FedBN`), while `PHASE_4_FEDERATED_BASELINES_REPORT.md` Table 8.2 reports `FedBN`'s BN-averaged `global_test_mean_hd95` (`12.24–13.23 mm`) next to Table 8.1's personalized `Test Mean Dice`. |
| 5 | Communication-cost unit (`MB` vs `MiB`) & serialization overhead | **Low (Unit Labeling Error)** | Confirmed Unit Mismatch | `brats_server.py` divides raw `ArrayRecord` bytes by `1024²` (**MiB**, mebibytes) while labeling columns `total_comm_mb` / `Communication Cost (MB)`. Exact bytes are `5,150,084,500 B` (`4,911.503 MiB` vs `5,150.084 MB`) for FedAvg/FedProx/FedBN and `10,300,169,000 B` (`9,823.007 MiB` vs `10,300.169 MB`) for SCAFFOLD. |
| 6 | Cross-verification of summaries against CSVs & JSON logs | **Info (Verified Consistent)** | **PASS (`0` Mismatches)** | All `12` completed run rows in `federated_baselines_detailed.csv`, `federated_baselines_comparison.csv`, `federated_experiments_summary.json`, `federated_per_round_results.csv`, and `federated_per_client_results.csv` match source `run_summary.json`, `round_history.csv`, and `per_client_test_metrics.csv` exactly (`0` numerical mismatches). |

---

## 1. Architectural Confound: FedBN (`BatchNorm3d`) vs. FedAvg / FedProx / SCAFFOLD (`InstanceNorm3d`)

### Code Verification
In `federated/models/unet_fl.py`:
- **`FedAvg`, `FedProx`, `SCAFFOLD`** call `centralized.models.architectures.build_model` with `norm="INSTANCE"`:
  - PyTorch/MONAI `InstanceNorm3d(affine=False, track_running_stats=False)` contains **`0` learnable affine parameters and `0` running buffers**.
  - Total `state_dict` entries: **`63` keys**, **`12,872,425` trainable parameters**, **`51,489,700` raw tensor bytes**, **`0` BN keys**.
- **`FedBN`** explicitly constructs `UNet(..., norm=("batch", {"affine": True, "track_running_stats": True}))`:
  - Total `state_dict` entries: **`148` keys**, **`12,876,529` trainable parameters** (`+4,104` BN affine weights/biases across `17` `BatchNorm3d` layers), **`51,522,668` total bytes**.
  - `get_bn_parameter_keys()` splits this into **`85` local BN keys** (not aggregated) and **`63` shared non-BN keys** (`51,489,700` bytes).

### Why Comparisons Are Confounded
In Phase 4, `FedBN` achieved dramatically better boundary precision and HD95 (`12.24–13.23 mm` global BN-averaged; `13.03–14.48 mm` personalized client average) than `FedAvg` (`23.17–40.20 mm`). However, two effects changed simultaneously:
1. **Batch-level feature normalization (`BatchNorm3d` with running statistics and learnable $\gamma, \beta$) vs. per-patch `InstanceNorm3d` (no affine scale/shift, no running statistics).**
2. **Client-local retention of normalization states (`FedBN`) vs. full global parameter averaging (`FedAvg`).**

### Feasibility of a Controlled Normalization Comparison & Plan
A controlled comparison is **feasible** (~`13–14 min` for a 10-round single-GPU run) without modifying Phase 4 records:
- **Future Ablation Option A:** Compare `FedAvg-BN` (`UNet` with `BatchNorm3d`, aggregating all `148` keys globally) directly against `FedBN` (`85` local BN keys) so normalization family is held fixed.
- **Future Protocol for DDPF-Neuro:** Keep the verified centralized `InstanceNorm3d` 3D U-Net (`12,872,425` params) as the **primary common backbone** so `DDPF-Neuro` is compared apples-to-apples against `FedAvg`, `FedProx`, and `FedAvg`'s exact normalization architecture. Any personalization mechanism in `DDPF-Neuro` will be evaluated cleanly on that fixed backbone (and optionally ablated separately).

---

## 2. Preprocessed Tensor Dimensions Correction

### Discrepancy Identified
- `PHASE_4_FEDERATED_BASELINES_REPORT.md` (Section 2.1, line 16) erroneously wrote:
  > *"All experiments operate on the Phase 2C preprocessed `.npz` volumes (`[4, 240, 240, 155]` `float32` MRI ... `[240, 240, 155]` `uint8` masks)"*
- Actual inspection of `dataset/preprocessed/full_preprocessing_metadata.csv`, `PHASE_2C_FULL_PREPROCESSING_REPORT.md`, and `.npz` files across `train`, `val`, and `test` confirms that Phase 2C performed **per-patient union-nonzero foreground cropping (`margin=[4,4,4]`)**:
  - Verified shape ranges across all **`1,251` patients**:
    - `D`: `106 .. 155` (mean `144.3`)
    - `H`: `142 .. 216` (mean `179.1`)
    - `W`: `125 .. 185` (mean `144.8`)
    - Mean cropped volume fraction relative to `240 × 240 × 155`: **`0.4195`**
  - Observed sample `.npz` shapes: `BraTS2021_00000` `(4, 154, 179, 144)`, `BraTS2021_00003` `(4, 144, 186, 149)`, `BraTS2021_00009` `(4, 136, 175, 143)`.
  - `BraTSNPZDataset` (`centralized/training/dataset.py`) dynamically zero-pads only if any spatial axis is smaller than `patch_size` (`96³`) during training (`_pad_if_needed`), and loads the full cropped `[4, D', H', W']` volume during `sliding_window_inference` evaluation.
- **Correction Rule:** All future documentation (including `DDPF-Neuro` reports) must state variable per-patient foreground-cropped shapes `[4, D', H', W']` (`D' ∈ [106,155], H' ∈ [142,216], W' ∈ [125,185]`) extracted from original `240 × 240 × 155` volumes.

---

## 3. Audit of SCAFFOLD Control Variates and AdamW Interaction

### Implementation Audit (`federated/training/local_trainer.py` & `federated/strategies/algorithms.py`)
Inspecting lines `78`, `155–165`, and `201–209` of `local_trainer.py` and `154–169` of `algorithms.py` reveals why SCAFFOLD peaked early (`R4: 0.6988` IID, `R2: 0.7148` Combined Non-IID) and subsequently degraded (`0.6555` and `0.5216` at R10):

1. **Non-standard Option I approximation along a moving trajectory:**
   - Standard SCAFFOLD (Karimireddy et al., ICML 2020) defines either **Option I**: $c_i^+ = \nabla F_i(x)$ evaluated at the **round start global point $x = w^t$** over the local dataset (extra forward/backward pass at $w^t$), or **Option II**: $c_i^+ = c_i - c + \frac{1}{K\eta_l}(w^t - y_i)$.
   - `local_trainer.py` instead computes $c_i^+ = \frac{1}{K}\sum_{s=1}^K g_{i,s}$ where $g_{i,s}$ are stochastic minibatch gradients along the **moving local trajectory** $y_i^{(s)}$. Because local `train_loader` covers $1$ epoch (`K = 60..336` steps under non-IID), gradients from early vs. late trajectory points average across changing curvature.
2. **Pre-clipping vs. Post-clipping Asymmetry + `AdamW` Non-linearity (Primary Cause of Instability):**
   - `local_trainer.py` records raw unclipped `param.grad` into `grad_sum_cpu`, adds `(c_server - c_local)` (`line 159`), **then** applies global gradient norm clipping (`max_norm=1.0`, `line 164`), and passes the clipped corrected gradient to a **freshly instantiated `AdamW` optimizer each round (`line 78`)**.
   - In `AdamW`, parameter updates divide $m_t / (1-\beta_1^t)$ by $\sqrt{v_t / (1-\beta_2^t)} + \epsilon$, where $v_t$ resets to `0` at the start of every round. Consequently:
     - Adding a linear SGD drift vector $(c - c_i)$ inside `AdamW` does **not** preserve the telescoping cancellation $\mathbb{E}[\Delta w] = -\eta \nabla F(w)$ assumed by SCAFFOLD's convergence proof, because adaptive per-coordinate preconditioning rescales $g$ and $(c - c_i)$ non-linearly!
     - As rounds progress and gradients shrink while $\|c - c_i\|$ remains on the scale of early-round gradients, $(c - c_i)$ dominates `clip_grad_norm_` and distorts `AdamW`'s second-moment estimate $v_t$.
3. **Server Update:** `algorithms.py` line `162` uses `scale = 1.0 / num_total_clients` (`1/5`), which is exact for full participation ($|S| = N = 5$).

### Implication for Comparisons
Phase 4 SCAFFOLD results reflect **SCAFFOLD control-variate drift injection coupled with per-round-reset `AdamW`**, NOT SGD-SCAFFOLD at converged Option I/II behavior. Any future fair comparison with SCAFFOLD should test SGD-based local updates (or Option II adapted to local optimizer states); we **do not** rerun SCAFFOLD now to keep Phase 4 historical logs intact and avoid unnecessary GPU time, and we explicitly caveat SCAFFOLD comparisons in future reports.

---

## 4. Separation of Global vs. Personalized / Per-Client Metrics

### Audit Finding
In `experiments/federated/run_federated.py` (`lines 84–92`) and `federated_baselines_comparison.csv`:
- For **`FedAvg`, `FedProx`, `SCAFFOLD`**:
  - `Validation Mean Dice` and `Test Mean Dice` / `WT` / `TC` / `ET Dice` report the **single aggregated global server model** evaluated on `val` (`187`) and `test` (`188`), while `Mean-client Dice` / `Worst-client Dice` evaluate the `5` clients' pre-aggregation local models from `best_client_states/`.
  - Note also an important subtle detail in `runner.py`: for global algorithms (`FedAvg`, `FedProx`, `SCAFFOLD`), `best_client_states/` snapshots `client_states/{cid}_latest.pt` at `best_round`, i.e., **after 1 local training epoch on top of `w^{best_round - 1}`** (before `best_round` server aggregation). Wait—that means `Mean-client Dice` (`0.7648` for FedAvg IID) measures pre-aggregation local models at `best_round`, whereas `Global Test Mean Dice` (`0.7918`) is the post-aggregation server model!
- For **`FedBN`**:
  - `federated_baselines_comparison.csv` reports **personalized cross-client average** (`mean_client_dice`: `0.7886`, `0.7676`, `0.7790`) in the `Test Mean Dice` column, whereas `federated_baselines_detailed.csv` reports the **uniform BN-averaged global model** (`global_test_mean_dice`: `0.7920`, `0.7737`, `0.7883`; `global_test_mean_hd95`: `12.7531`, `13.2332`, `12.2407 mm`).
  - Meanwhile, the **personalized per-client average HD95** computed across `C1..C5` in `federated_per_client_results.csv` is:
    - `FedBN IID`: **`13.0339 mm`** (`mean` of `12.1078, 14.2778, 13.8422, 14.5044, 10.4371`) vs BN-Avg global `12.7531 mm`
    - `FedBN Region Skew`: **`14.4845 mm`** (`mean` of `12.7799, 10.9081, 14.1290, 15.0756, 19.5298`) vs BN-Avg global `13.2332 mm`
    - `FedBN Combined Non-IID`: **`14.2677 mm`** (`mean` of `12.9708, 17.2550, 18.3123, 9.7520, 13.0483`) vs BN-Avg global `12.2407 mm`

### Future Reporting Standard (Enforced in DDPF-Neuro)
All DDPF-Neuro tables and reports **must strictly separate**:
1. **Global Model Evaluation:** Server aggregated model $w^{\text{global}}$ evaluated on `val` (`187`) and `test` (`188`).
2. **Personalized Client Evaluation:** Each client $k$'s personalized model $\tilde{w}_k$ evaluated individually (`C1..C5`), reported separately as `Mean-Client Personalized Dice`, `Worst-Client Personalized Dice`, `Std`, and `Personalized Mean HD95`—never mixed into the `Global Test Mean Dice` column.

---

## 5. Communication Cost Units: Bytes vs. `MiB` vs. `MB`

### Exact Verification
- `federated/server/brats_server.py` (line 237, 316) computes:
  $$\text{total\_comm\_mb} = \text{round}\left(\frac{\text{down\_bytes} + \text{up\_bytes}}{1024^2}, 3\right)$$
- Dividing by $1024^2 = 1,048,576$ produces **binary mebibytes (`MiB`)**, NOT decimal megabytes (`MB`, $10^6 = 1,000,000$ bytes). Additionally, `round_history.csv` rounded each round to 3 decimal places (`491.150`), and `runner.py` summed rounded values (`491.150 * 10 = 4911.500` vs exact `4911.503 MiB`).
- Exact audited figures across `10` rounds (`5` clients):

| Algorithm Group | Raw Tensor Bytes (`1` model × `10` dirs × `10` rnds) | Measured `ArrayRecord` Bytes (`10` rounds) | Exact **`MiB`** ($\div 1024^2$) | Exact **`MB`** ($\div 10^6$) | Previously Reported (`total_comm_mb`) |
|---|---:|---:|---:|---:|---:|
| **FedAvg / FedProx / FedBN** | `5,148,970,000 B` | `5,150,084,500 B` | `4,911.503 MiB` | `5,150.085 MB` | `4,911.5` (actually MiB) |
| **SCAFFOLD** | `10,297,940,000 B` | `10,300,169,000 B` | `9,823.007 MiB` | `10,300.169 MB` | `9,823.01` (actually MiB) |

- Note on `ArrayRecord` overhead: Flower `ArrayRecord.count_bytes()` adds `+55,725 B/round` (`~11.1 KB/client/message`) metadata framing overhead over raw tensor payloads.
- **Correction Rule:** DDPF-Neuro will log both exact raw `comm_bytes` and explicitly labeled **`comm_mib`** ($\div 1024^2$) and **`comm_mb`** ($\div 10^6$).

---

## 6. CSV and JSON Experiment Summary Audit

Cross-checking all `12` completed Phase 4 runs (`federated_baselines_comparison.csv`, `federated_baselines_detailed.csv`, `federated_per_round_results.csv`, `federated_per_client_results.csv`, `federated_experiments_summary.json`, and every `<run>/run_summary.json`, `round_history.csv`, `per_client_test_metrics.csv`):
- **Row counts verified:** `12` runs in summary CSVs, `120` per-round rows (`12 × 10`), `60` per-client rows (`12 × 5`).
- **Numerical consistency:** **`0` mismatches** found between source `run_summary.json` / `round_history.csv` and the aggregated CSV/JSON tables.
- **Historical Preservation:** No historical Phase 4 files were altered. All Phase 4 empirical baselines remain valid subject to the documentation/interpretation corrections established in Sections 1–5 above.
