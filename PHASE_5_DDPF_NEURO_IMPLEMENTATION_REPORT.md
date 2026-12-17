# Phase 5: DDPF-Neuro Formalization, Implementation, Verification, and Pilot Report

**Date:** `2026-12-15`  
**Framework:** **DDPF-Neuro** (*Difficulty-Aware and Diversity-Preserving Personalized Federated Learning for Brain Tumor Segmentation*)  
**Status:** **`PILOT VALIDATED — STOP BEFORE FULL ABLATION / ROBUSTNESS MATRIX`**

---

## 1. Phase 4 Audit Findings Summary

Prior to designing or implementing **DDPF-Neuro**, a full read-only audit of Phase 4 was completed and recorded in [PHASE_4_AUDIT_AND_CORRECTIONS.md](file:///home/janani/Projects/Neuroverse/PHASE_4_AUDIT_AND_CORRECTIONS.md) without altering historical Phase 4 outputs:

1. **`BatchNorm3d` vs. `InstanceNorm3d` Architectural Confound:** `FedAvg`, `FedProx`, and `SCAFFOLD` use `InstanceNorm3d` (`12,872,425` trainable params, `63` state keys, `0` normalization params/buffers), whereas `FedBN` switches to `BatchNorm3d` (`12,876,529` params, `148` keys, `85` local BN keys), confounding normalization type with personalization. DDPF-Neuro holds the backbone constant (`InstanceNorm3d`, `12,872,425` params).
2. **Preprocessed Volume Dimensions Correction:** `PHASE_4_FEDERATED_BASELINES_REPORT.md` line 16 erroneously listed `[4, 240, 240, 155]`. Verified Phase 2C `.npz` files are union-nonzero foreground-cropped per patient (`D' ∈ [106,155]`, `H' ∈ [142,216]`, `W' ∈ [125,185]`, mean cropped fraction `0.4195`).
3. **SCAFFOLD + `AdamW` Mismatch:** `local_trainer.py` averages trajectory minibatch gradients, adds `(c - c_k)` prior to `clip_grad_norm_(1.0)`, and resets `AdamW` moments each round—violating SCAFFOLD's linear SGD cancellation assumptions and explaining its `R2/R4` peak and subsequent decay.
4. **Global vs. Personalized Metric Separation:** Phase 4's `federated_baselines_comparison.csv` mixed global server test scores (`FedAvg`/`FedProx`/`SCAFFOLD`) with personalized `mean_client_dice` (`FedBN`). DDPF-Neuro logs and tables strictly separate **Global Consensus Model ($\theta$)** metrics from **Personalized Client Models ($\{\phi_k\}$)** metrics.
5. **Communication Unit Precision (`MiB` vs. `MB`):** Phase 4 divided bytes by $1024^2$ (**`MiB`**) while labeling columns `MB`. DDPF-Neuro reports exact `comm_bytes`, `comm_mib` ($\div 1024^2$), and `comm_mb` ($\div 10^6$).
6. **CSV/JSON Audit:** All `12` completed Phase 4 runs matched source JSON/CSV logs with `0` numerical mismatches.

---

## 2. Research Motivation

Phase 4 established two concrete failure modes of standard FL on BraTS 2021 heterogeneous splits:
- **Worst-client collapse under clinical skew:** Under `tumour_burden_skew`, `FedAvg` dropped to **`0.6151`** Worst-client Dice (`Client Std = 0.0721`); under `quantity_skew`, smallest client `C1` (`53` patients) trailed at **`0.7426`** vs. `C2` (`0.8172`); under `combined_non_iid`, small difficult clients `C3` (`0.7435`) and `C1` (`0.7586`) lagged behind majority client `C5` (`0.8104`).
- **Why naïve weighting fails:** Pure sample-count weighting ($n_k / N$) starves smaller, hard-lesion hospitals, whereas naïve uncertainty weighting penalizes uncertain/difficult clients—confusing genuine clinical difficulty (`NCR/NET` + `ET` complexity) with corrupted or divergent updates.

**DDPF-Neuro** resolves this tension by explicitly decoupling **Intrinsic Client Difficulty** (valued when reliable), **Update Reliability** (strict numerical/geometric safety gate), **Distributional Diversity** (anti-redundancy complementarity), and **Controlled Local Personalization** (zero communication overhead, constant `InstanceNorm3d` backbone).

---

## 3. Proposed Method and Mathematical Formulation

At round $t \in \{1,\dots,T\}$, the server holds global parameters $\theta^t \in \mathbb{R}^d$ and broadcasts $\theta^t$ to $K$ participating clients. Each client $k$ performs local training from $\theta^t$ to $\theta_k^{t+1}$ on its private dataset $\mathcal{D}_k$ ($n_k = |\mathcal{D}_k|$), yielding parameter update $\Delta_k^t = \theta_k^{t+1} - \theta^t$, local training uncertainty/loss/complexity scalars, and optional privacy-safe `320`-dim bottleneck moment summaries $(\mu_k^t, \sigma_k^t)$ (`2.56 KB`). **The server never accesses raw MRI volumes, segmentation masks, Phase 1C partition labels, or held-out test data.**

---

## 4. Definitions of All Four Components

### Component A — Intrinsic Client Difficulty ($D_k^t \in [0, 1]$) (`federated/ddpf/difficulty.py`)
Computed strictly from client-local training observations at round $t$:
1. **Region-Weighted MC Dropout Uncertainty ($u_k^t$):** Using $M$ MC passes on deterministic local training patches, compute normalized predictive entropy $\tilde{H}(v) = \frac{-\sum_{c=1}^4 \bar{p}_c(v)\log \bar{p}_c(v)}{\log 4} \in [0,1]$ per clinical subregion (`WT`, `TC`, `ET`) and combine as:
   $$u_k^t = 0.25\,\tilde{H}_{\text{WT}} + 0.35\,\tilde{H}_{\text{TC}} + 0.40\,\tilde{H}_{\text{ET}}.$$
2. **Local Training Task Loss ($\ell_k^t$):** Mean local `DiceCELoss` across round-$t$ batches.
3. **Hard-Subregion Morphological Ratio ($r_k^t$):** Local empirical proportion of tumour voxels belonging to `NCR/NET` (label `1`) or `ET` (label `3`) relative to total foreground tumour (`labels {1,2,3}`).
4. **Cohort Normalization:** Each valid signal vector is robustly min-max normalized across valid participating clients ($\hat{u}_k^t, \hat{\ell}_k^t, \hat{r}_k^t \in [0,1]$; neutral `0.5` fallback if degenerate), combined as $\tilde{d}_k^t = w_u \hat{u}_k^t + w_\ell \hat{\ell}_k^t + w_r \hat{r}_k^t$ ($w_u=0.50, w_\ell=0.30, w_r=0.20$), and min-max normalized to $D_k^t \in [0,1]$.

**Separation Principle:** High $D_k^t$ signals **valuable hard-boundary gradient information**, never low quality.

### Component B — Client Update Reliability ($R_k^t \in [0, 1]$) (`federated/ddpf/reliability.py`)
Computed server-side solely from $\Delta_k^t$ and previous round vectors $\Delta_k^{t-1}$:
1. **Numerical Validity Gate ($v_k^t \in \{0,1\}$):** Rejects ($v_k^t=0$) if $n_k \le 0$, any non-finite (`NaN`/`Inf`) entry exists, or $\|\Delta_k^t\|_2 = 0$.
2. **Consensus Directional Alignment ($s_{\text{align}, k}^t$):** Let $\bar{\Delta}_{\text{med}}^t$ be the coordinate-wise median across numerically valid updates; $s_{\text{align}, k}^t = \frac{\cos(\Delta_k^t, \bar{\Delta}_{\text{med}}^t) + 1}{2} \in [0,1]$. Contradictory updates with $\cos < \cos_{\min}$ (`-0.15`) are flagged invalid (`R_k^t = 0`).
3. **Norm Stability ($s_{\text{norm}, k}^t$):** With $m_\Delta^t = \text{median}_j \|\Delta_j^t\|_2$ and $\rho_k^t = \|\Delta_k^t\|_2 / (m_\Delta^t + \varepsilon)$:
   $$s_{\text{norm}, k}^t = \exp\!\left(-\frac{(\max(0, \rho_k^t - \tau_{\text{norm}}))^2}{2\sigma_{\text{norm}}^2}\right), \qquad \tau_{\text{norm}}=1.8,\; \sigma_{\text{norm}}=1.2.$$
   Clients within $1.8\times$ median norm receive zero norm penalty (`1.0`).
4. **Temporal Consistency ($s_{\text{temp}, k}^t$):** $\frac{\cos(\Delta_k^t, \Delta_k^{t-1}) + 1}{2}$ for $t \ge 2$ (`1.0` at $t=1$).
5. **Combined Score:** $R_k^t = v_k^t \cdot \big(0.50\,s_{\text{align}, k}^t + 0.30\,s_{\text{norm}, k}^t + 0.20\,s_{\text{temp}, k}^t\big) \cdot \mathbb{I}[\cos \ge \cos_{\min}]$.

### Component C — Distributional Diversity ($\Psi_k^t \in [0, 1]$) (`federated/ddpf/diversity.py`)
1. **Decoder/Head Update Complementarity ($\psi_{\text{upd}, k}^t$):** Using normalized decoder/head delta vectors $\hat{\delta}_k^t$:
   $$\psi_{\text{upd}, k}^t = 1 - \frac{\sum_{j \neq k} n_j \max(0, \cos(\hat{\delta}_k^t, \hat{\delta}_j^t))}{\sum_{j \neq k} n_j + \varepsilon}.$$
2. **Bottleneck Feature Moment $W_2$ Distance ($\psi_{\text{feat}, k}^t$):** Sample-weighted squared 2-Wasserstein distance across client `320`-dim bottleneck channel means/stds $(\mu_k^t, \sigma_k^t)$.
3. **Composite Score:** Min-max blend $0.70\,\hat{\psi}_{\text{upd},k}^t + 0.30\,\hat{\psi}_{\text{feat},k}^t \rightarrow \Psi_k^t \in [0,1]$.

### Component D — Reliability-Gated Additive Aggregation (`federated/ddpf/aggregation.py`)
Instead of multiplying $D_k \cdot R_k \cdot \Psi_k$ (which collapses weights if any single score is small), DDPF-Neuro computes an **additive convex mixture** gated *only* by reliability $g(R_k^t) = \text{clip}\!\left(\frac{R_k^t - \tau_{\text{rel}}}{1 - \tau_{\text{rel}}}, 0, 1\right)$ ($\tau_{\text{rel}} = 0.25$):
$$m_k^t = g(R_k^t) \cdot \Big[(1 - \alpha_D - \alpha_\Psi)\,p_k + \alpha_D\,\hat{d}_k^t + \alpha_\Psi\,\hat{\psi}_k^t\Big]$$
where $p_k = \frac{n_k}{\sum_{j \in \mathcal{V}^t} n_j}$, $\hat{d}_k^t = \frac{D_k^t + \epsilon_0}{\sum_j (D_j^t + \epsilon_0)}$, $\hat{\psi}_k^t = \frac{\Psi_k^t + \epsilon_0}{\sum_j (\Psi_j^t + \epsilon_0)}$ ($\alpha_D=0.25, \alpha_\Psi=0.20, \epsilon_0=0.05$). Weights are normalized via **exact bounded simplex projection** (`project_bounded_simplex`, $w_{\min}=0.08, w_{\max}=0.40$):
$$\theta^{t+1} = \theta^t + \eta_g \sum_{k \in \mathcal{V}^t} w_k^t \Delta_k^t \qquad (\eta_g = 1.0).$$

---

## 5. Architecture and Implementation

All modules were created cleanly under `federated/ddpf/`, keeping Phase 1–4 code untouched and making every component independently toggleable via `configs/ddpf/ddpf_pilot.yaml`:
- [state.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/state.py): update delta computation, decoder key extraction, bounded simplex bisection projection, atomic saves, RAM/disk/VRAM telemetry.
- [uncertainty.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/uncertainty.py): `mc_dropout_context`, sliding-window full-volume & patch-batch MC Dropout, validation error-correlation audit.
- [difficulty.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/difficulty.py), [reliability.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/reliability.py), [diversity.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/diversity.py), [aggregation.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/aggregation.py), [personalization.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/personalization.py).
- [strategy.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/strategy.py), [client_app.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/client_app.py), [server_app.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/server_app.py), [runner.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/runner.py), [plots.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/plots.py).
- [ddpf_pilot.yaml](file:///home/janani/Projects/Neuroverse/configs/ddpf/ddpf_pilot.yaml), [run_ddpf.py](file:///home/janani/Projects/Neuroverse/experiments/ddpf/run_ddpf.py), [test_ddpf_neuro.py](file:///home/janani/Projects/Neuroverse/tests/test_ddpf_neuro.py).

---

## 6. Uncertainty Estimation & Validation Calibration Audit

1. **Architecture Verification:** MONAI 3D `UNet(dropout=0.1)` natively instantiates **`17` `nn.Dropout(p=0.1)` modules** across encoder residual, bottleneck, and decoder blocks with identical parameter count (**`12,872,425`**) and state keys (`63`) as `dropout=0.0`.
2. **Safe Inference Context:** `mc_dropout_context` saves all module training flags, sets `model.eval()` (protecting any norm layers), activates only `nn.Dropout*` layers, and restores exact module states on exit.
3. **Empirical Calibration on Full Validation Split (`187` Patients, `mc_samples=5`, `dropout_p=0.1`):**
   From [val_mc_uncertainty_summary.json](file:///home/janani/Projects/Neuroverse/results/tables/ddpf/val_mc_uncertainty_summary.json) evaluated on the trained DDPF-Neuro pilot global checkpoint (`ddpf_mc_uncertainty_calibration.png`):

| Metric | Measured Value (`187` Val Patients) |
|---|---:|
| Runtime & Throughput | `126.08 s` total (`0.674 s/patient`) |
| Peak GPU VRAM | `0.8403 GB` (RTX 5060 `7.53 GB`) |
| Mean Entropy: Incorrect vs. Correct Voxels (Tumor Support) | **`0.3593` vs. `0.1445`** (`2.49×` higher on errors) |
| Mean Voxel Error-Detection AUROC (Entropy / Epistemic MI) | **`0.7825`** / **`0.7580`** |
| **WT:** Entropy vs. `(1 - Dice)` Spearman / Pearson | **`0.8306`** / `0.7560` (MI Spearman: `0.7432`) |
| **TC:** Entropy vs. `(1 - Dice)` Spearman / Pearson | **`0.8560`** / `0.7907` (MI Spearman: `0.6430`) |
| **ET:** Entropy vs. `(1 - Dice)` Spearman / Pearson | **`0.8887`** / `0.8396` (MI Spearman: `0.7246`) |
| **Overall:** Foreground Entropy vs. Mean Error Spearman / Pearson | **`0.7456`** / `0.7610` |

This confirms empirically on unseen validation scans that MC Dropout predictive entropy strongly tracks segmentation error across all three BraTS subregions before test-set evaluation.

---

## 7. Aggregation Mechanism Summary

Every round logs client-level difficulty, reliability, diversity, simplex prior, gate, and final weight into `client_round_diagnostics.csv`. Across the 5-round pilot on `combined_non_iid`:
- Smallest/hardest core-enhancing client `C1` (`60` patients, `sample_prior=0.0685`, `hard_region_complexity=0.584–0.598`) received **`0.090–0.128`** aggregation weight (`+31%` to `+86%` relative boost over FedAvg).
- Difficult/diverse medium client `C3` (`150` patients, `sample_prior=0.1712`, `difficulty_score=1.0` in all 5 rounds) received **`0.212–0.277`**.
- Dominant majority client `C5` (`336` patients, `sample_prior=0.3836`, lowest `hard_region_complexity=0.161–0.188`) was prevented from dominating (`0.256–0.292`).
- All 5 clients passed numerical/alignment reliability (`is_valid=True`, `reliability_score ∈ [0.750, 0.888]`).

---

## 8. Personalization

- **Single Mechanism Chosen:** Controlled Ditto-style proximal local fine-tuning (`federated/ddpf/personalization.py`), keeping the **`InstanceNorm3d` 3D U-Net (`12,872,425` params)** identical across global and personalized branches.
- **Parameter Ownership:** All `63` state keys (`12,872,425` params) of $\theta^t$ are shared and aggregated globally; each client $k$ stores a local copy $\phi_k^t$ (`12,872,425` params in `client_states/{cid}_personalized.pt`) updated via warm blend $\phi_k \leftarrow 0.5\,\phi_k + 0.5\,\theta^t$ followed by `15` proximal fine-tuning steps ($\mu_{\text{pers}}=0.05$, `lr=2.5e-4`) minimizing $\mathcal{L}_k(\phi_k) + \frac{\mu_{\text{pers}}}{2}\|\phi_k - \theta^t\|_2^2$.
- **Communication Cost of Personalization:** **`0` bytes** ($\phi_k$ never leaves the client).

---

## 9. Pilot Experimental Configuration

From `configs/ddpf/ddpf_pilot.yaml`:
- **Scenario:** `combined_non_iid` (`C1=60, C2=100, C3=150, C4=230, C5=336`, `876` train / `187` val / `188` held-out test)
- **Protocol:** `5` clients, `5` rounds, `local_epochs=1`, `val_interval=1`, `seed=42`, `3D U-Net` (`InstanceNorm`, `dropout=0.1`), `patch_size=[96,96,96]`, `AdamW(lr=5e-4)`, native `bfloat16` AMP + `float32` `DiceCELoss`, `grad_clip_norm=1.0`, sliding-window inference (`96³`, `overlap=0.25`).
- **MC Diagnostics:** `mc_samples=5`, `dropout_p=0.1`, `diag_max_batches=10` local training batches.

---

## 10. Pilot Results

### 10.1 Round-by-Round Progression (`round_history.csv`)

| Round | Train Task Loss | Pers Loss | Global Val WT Dice | Global Val TC Dice | Global Val ET Dice | Global Val Mean Dice | Train Sec |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.3175 | 2.4001 | 0.6037 | 0.4353 | 0.4542 | `0.4977` | 122.44 |
| 2 | 0.6877 | 1.4376 | 0.7465 | 0.6469 | 0.6634 | `0.6856` | 113.30 |
| 3 | 0.5864 | 0.9515 | 0.8034 | 0.6792 | 0.7025 | `0.7284` | 143.19 |
| 4 | 0.5361 | 0.7827 | 0.8186 | 0.6987 | 0.7121 | `0.7431` | 101.67 |
| 5 | 0.4999 | 0.7201 | 0.8135 | 0.7253 | 0.7212 | **`0.7533`** | 90.12 |

*(For reference at comparable early rounds on `combined_non_iid` without dropout, Phase 4 `FedAvg` achieved `Val Mean Dice = 0.6992` at R2 and `0.7507` at R4; `FedAvg` then reached `0.8164` at R10.)*

### 10.2 Separated Global vs. Personalized Held-Out Test Performance (`188` Test Patients)

| Evaluation Target | Val Mean Dice | Test Mean Dice | Test WT Dice | Test TC Dice | Test ET Dice | Test Mean IoU | Test Mean HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DDPF-Neuro Global ($\theta_5$, 5 rounds)** | **`0.7533`** | **`0.7604`** | `0.8172` | `0.7444` | `0.7197` | `0.6566` | **`32.7927`** |
| **DDPF-Neuro Personalized Avg ($\{\phi_k\}$, 5 rounds)** | `0.7062` | `0.7144` | `0.7778` | `0.6699` | `0.6956` | `0.6000` (mean across C1..C5) | `40.2098` (mean of C1..C5) |
| *FedAvg Reference (10 rounds, Phase 4, no dropout)* | *0.8164* | *0.8171* | *0.8648* | *0.8163* | *0.7702* | *0.7285* | *23.1654* |

*(Personalized client summary: `Pers Mean-Client Test Dice = 0.7144`, `Worst-Client = C3 (0.6946)`, `Client Std = 0.0240`.)*

### 10.3 Personalized Per-Client Breakdown on Held-Out Test (`188` Patients)

| Client | Train `n_k` | Avg Pilot Weight `w_k` | Pers WT Dice | Pers TC Dice | Pers ET Dice | Pers Mean Dice | Pers Mean HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C1` | 60 | 0.1049 | **0.8145** | **0.7303** | **0.7210** | **0.7553** | **25.3320** |
| `C2` | 100 | 0.1620 | 0.7747 | 0.6416 | 0.6885 | 0.7016 | 42.9621 |
| `C3` | 150 | 0.2501 | 0.7850 | 0.6170 | 0.6818 | 0.6946 | 45.8821 |
| `C4` | 230 | 0.2113 | 0.7857 | 0.6596 | 0.6985 | 0.7146 | 41.0360 |
| `C5` | 336 | 0.2718 | 0.7290 | 0.7008 | 0.6884 | 0.7061 | 45.8367 |

### 10.4 Honest Pilot Diagnosis
1. **Global branch stability:** Smooth monotonic validation progression (`0.4977 -> 0.7533`) with `0` NaN/anomalous failures and clear gradient redistribution toward `C1` (`+53%` weight vs FedAvg prior) and `C3`.
2. **Why Personalized Client Models (`0.7144`) trailed Global (`0.7604`) at Round 5:**
   - **Synchronization lag (`blend_gamma=0.5` to $\theta^{t-1}$):** Each client updated $\phi_k$ toward `incoming_global_sd` ($\theta^{t-1}$) blended `50/50` with earlier under-converged rounds (`R1–R4`), then only took `15` steps—so at round 5, $\phi_k$ contained stale early weights whereas $\theta^5$ incorporated full-epoch Round-5 consensus.
   - **Evaluation distribution:** Evaluating skewed local models `C2..C5` on the *global* diverse `188`-patient test cohort penalizes client-specific specialization relative to the global model; notably, `C1` (hardest/rarest tumor core distribution) actually achieved **`25.33 mm`** HD95 (beating Global's `32.79 mm`).
   - **Remediation for Full Runs:** Anchor personalization directly to post-aggregation $\theta_{\text{best}}^{\text{global}}$ (or set `blend_gamma=1.0` during early rounds / fine-tune from frozen $\theta_{\text{best}}^{\text{global}}$) so $\phi_k$ starts strictly from converged global weights rather than lagging behind early-round transients.

---

## 11. Unit and Integration Test Results

Executed full `unittest` suite across all Phase 1–5 modules after implementation (`conda run -n fast_gpu python -m unittest discover -s /home/janani/Projects/Neuroverse/tests -v`):
- **Total:** **`53` tests in `8.269 s` — `OK`** (`0` failures, `0` errors, `0` skipped).
- Includes all `12` Stage 6 tests in [test_ddpf_neuro.py](file:///home/janani/Projects/Neuroverse/tests/test_ddpf_neuro.py): difficulty estimation, reliability estimation, diversity calculation, MC Dropout eval-mode preservation, bounded weight normalization, difficult-client contribution preservation, NaN/contradictory update rejection, personalization state isolation, atomic checkpointing, deterministic execution, zero val/test leakage, and Flower `ClientApp`/`ServerApp`/`DDPFNeuroStrategy` roundtrip integration.

---

## 12. Computational Overhead

- **Hardware:** `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.53 GB` VRAM, CUDA `12.8`), `32 GB` RAM (`18.26–20.25 GB` available during run), `19.17–21.68 GB` disk free.
- **Pilot Wall-Clock Time:** `711.15 s` (~`11.9 min`) for `5` rounds + `5` global validation sweeps (`val_interval=1`) + `126.08 s` for the `187`-patient full-volume MC Dropout audit.
- **Per-Client Overhead per Round:**
  - MC patch uncertainty (`10` batches × `5` passes): **`1.46–2.62 s/client`** (`~9 s/round` across 5 clients).
  - Controlled personalization (`15` steps): **`1.53–3.22 s/client`** (`~10 s/round` across 5 clients).
- **Peak Client GPU VRAM:** **`0.701 GB`** (only `+0.042 GB` above FedAvg `0.659 GB`).
- **Communication Overhead (`5` rounds, `5` clients):**
  - Exact bytes: **`2,575,112,775 B`** (`2,455.819 MiB` / `2,575.113 MB`), i.e., `515,022,555 B/round` (`491.164 MiB/round` / `515.023 MB/round`).
  - Overhead vs. raw FedAvg (`515,008,450 B/round`): **`+14,105 B/round`** (`+0.0027%`) for the `320`-dim bottleneck moment vectors.

---

## 13. Limitations

1. **5-Round Horizon vs. 10-Round Baselines:** The Stage 7 pilot ran `5` rounds (`seed=42`) to validate stability and behavior first; direct final accuracy comparisons against `10`-round baselines require running `10`-round `DDPF-Neuro` with matched `dropout=0.1` controls.
2. **Feature-Space $W_2$ Magnitude Growth:** Unnormalized bottleneck $W_2^2$ (`raw_feature_diversity`) grew across rounds (`~7e-5` at R1 to `~3,465` at R5) as encoder activations grew in norm; although min-max cohort normalization kept $\Psi_k^t \in [0,1]$ stable, normalizing channel moments by $L_2$ feature norm before computing $W_2^2$ is cleaner for longer runs.
3. **Personalization Lag at Round 5:** Anchoring $\phi_k$ to $\theta^{t-1}$ with `blend_gamma=0.5` during training lagged behind fast global convergence (`0.7144` vs `0.7604`).
4. **Global Test Proxy:** Evaluating personalized models on a global `188`-patient test set measures cross-domain generalization rather than per-hospital local test improvement.

---

## 14. Potential Novelty and Overlap with Existing Research

To avoid over-claiming novelty, **DDPF-Neuro** is positioned honestly against closely related literature:

| Existing Research Family | Overlap with DDPF-Neuro | Key Distinction / Gap Addressed |
|---|---|---|
| **Uncertainty-Aware FL** (MC Dropout client/ensemble weighting in medical imaging) | Uses MC Dropout predictive entropy and mutual information per region (`WT`, `TC`, `ET`). | Prior uncertainty-weighting typically **downweights** uncertain clients assuming noisy labels/calibration; DDPF-Neuro treats calibrated uncertainty as **Difficulty ($D_k^t$)** and separates it from **Reliability ($R_k^t$)** so difficult clinical cohorts are preserved rather than starved. |
| **Fairness-Aware FL** ($q$-FFL, TERM, FedFV) | Aims to elevate worst-client Dice and reduce cross-client disparity. | $q$-FFL reweights purely by scalar empirical loss (vulnerable to noisy/corrupted high-loss clients) without explicitly modeling update geometry or representational diversity. |
| **Diversity / Gradient-Complementarity FL** (Gradient diversity, FedDWA) | Measures directional dissimilarity across client parameter updates. | DDPF-Neuro combines decoder update complementarity with compact latent bottleneck moment $W_2$ summaries (`+2.8 KB/client`) and injects it **additively** inside a reliability-gated bounded simplex rather than multiplicatively. |
| **Personalized FL** (**Ditto** Li et al., ICML 2021; **FedBN** Li et al., ICLR 2021) | Personalization branch explicitly reuses **Ditto's** L2-proximal fine-tuning formulation $\mathcal{L}_k(\phi_k) + \frac{\mu}{2}\|\phi_k - \theta\|_2^2$. | Zero claimed novelty in the Ditto regularizer itself; its role here is providing an **architecture-matched (`InstanceNorm3d`) personalization control** free of the `FedBN` `BatchNorm3d` confound identified in Phase 4. |

**Honest Assessment:** Individual building blocks (MC Dropout entropy, median/cosine update filtering, cosine gradient diversity, Ditto proximal personalization) exist in prior literature. Any defensible contribution of DDPF-Neuro lies in **systematically decoupling Difficulty from Reliability under an additive, bounded, reliability-gated simplex formulation** tailored to skewed 3D tumor subregions (`WT`, `TC`, `ET`)—which must be rigorously validated via **component ablations** (`-Difficulty`, `-Diversity`, `-Reliability`, `-Personalization`, vs. multiplicative baselines) before making empirical superiority claims.

---

## 15. Remaining Experiments Required (Awaiting Approval)

Before claiming empirical gains or moving to manuscript tables, the following controlled Phase 5B/6 experiments remain:
1. **Personalization Anchor Fix & Normalized Latent Diversity:** Update `blend_gamma=1.0` (or post-aggregation fine-tuning from $\theta_{\text{best}}^{\text{global}}$) and $L_2$-normalize bottleneck feature vectors before $W_2^2$.
2. **Matched-Horizon Baseline Comparisons (`10` rounds, `dropout=0.1` control):** Compare `DDPF-Neuro`, `FedAvg`, `FedProx`, and `FedAvg-BN` vs `FedBN` across `iid`, `quantity_skew`, `tumour_burden_skew`, `region_skew`, and `combined_non_iid`.
3. **Component Ablation Study (on `combined_non_iid` and `tumour_burden_skew`):** Full DDPF-Neuro vs. `w/o Difficulty`, `w/o Diversity`, `w/o Reliability`, `w/o Personalization`, and multiplicative vs. additive aggregation.
4. **Robustness / Corruption Stress Tests:** Inject synthetic corrupted/noisy/label-flipped client updates to test Reliability gate ($R_k^t$) rejection under stress.
5. **Multi-Seed Reproducibility:** Run `3` seeds (`42, 43, 44`) on primary comparisons to report `mean ± std`.
