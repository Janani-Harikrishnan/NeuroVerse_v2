# Phase 8 Pre-Flight Audit — Task 4: Federated Learning Implementation Readiness

**Audit Timestamp:** `2026-12-16T19:28:52+05:30`  
**Inspected Modules:** [federated/strategies/algorithms.py](file:///home/janani/Projects/Neuroverse/federated/strategies/algorithms.py), [federated/phase6/baselines.py](file:///home/janani/Projects/Neuroverse/federated/phase6/baselines.py), [federated/ddpf/reliability.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/reliability.py), [federated/ddpf/aggregation.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/aggregation.py), [federated/ddpf/personalization.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/personalization.py), [federated/ddpf/strategy.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/strategy.py), [federated/phase6/ddpf_runner.py](file:///home/janani/Projects/Neuroverse/federated/phase6/ddpf_runner.py), [federated/simulation/runner.py](file:///home/janani/Projects/Neuroverse/federated/simulation/runner.py)

---

## 1. Component-by-Component Implementation Audit

| Component / Algorithm | Verified Code Location & Behavior | Status | Exact Missing Functionality / Bugs Found |
|---|---|---|---|
| **FedAvg** | `NeuroverseFedAvg` (`algorithms.py:51–72`) + `baselines.py` + `run_local_training` (`local_trainer.py`) | **PASS (for `5` single-dir BraTS clients)** / **FAIL (multi-domain `6`-client)** | Hardcodes `num_clients = 5` check in `verify_preflight_safety` (`runner.py:48, 58`) and `preproc_dir / "train"` in `baselines.py`. Needs `6`-client + multi-directory `manifest_csv` support. |
| **FedProx** | `NeuroverseFedProx` (`algorithms.py:75–96`) + `compute_proximal_term` (`local_trainer.py:26–35`, `mu=0.01`) | **PASS (core math)** / **FAIL (multi-domain `6`-client)** | Same hardcoded `5`-client / `train` directory coupling in Phase 6 runner. |
| **Corrected SCAFFOLD** | `NeuroverseScaffold` (`algorithms.py:99–212`) + `run_corrected_scaffold_local_training` (`baselines.py:100–239`: update-space linear drift `-lr * clip(c - c_k, -2, 2)` + Karimireddy Option II `c_k^+`) | **PASS (core math)** / **FAIL (multi-domain `6`-client)** | Same `5`-client / `train` directory coupling. Also verify `num_total_clients = 6` propagates cleanly into `NeuroverseScaffold(num_total_clients=...)`. |
| **Reliability Gate** | `compute_client_reliability` (`reliability.py:35–178`) + `g(R_k^t)` (`aggregation.py:79–93`) | **PASS (implemented & tested)** | Only active inside `DDPFNeuroStrategy`; **not** wired into `NeuroverseFedAvg` if run via `baselines.py`. Also `min_cosine_threshold = -0.15` must be audited on `1.5T` `BraTS-Africa` gradients. |
| **Ditto Personalization** | `run_personalized_finetuning` (`personalization.py:50–150`) + post-`theta_best` execution in `ddpf_runner.py:610–661` | **PASS (core math)** / **WARNING (`blend_gamma` default & client-matched eval missing)** | `ddpf_runner.py:629` correctly sets `prev_personalized_sd=None` (`blend_gamma=1.0`), though `personalization.py:69` still defaults to `0.5`. Crucially, `ddpf_runner.py:647–653` evaluates every $\phi_k$ ONLY on global `test_patients.csv`, **lacking client-matched test evaluation**. |
| **`DDPF-Lite` (`FedAvg + Reliability Gate + Ditto`)** | Partial toggle via `DDPFNeuroStrategy` (`use_difficulty=False, use_diversity=False, use_reliability=True`) | **FAIL (Simplex-Clamping Bug + Unnecessary MC Overhead)** | **Bug 1 (`aggregation.py:117–119`):** `apply_bounds = use_diff or use_rel or use_div` forces `project_bounded_simplex` onto `[w_min=0.08, w_max=0.40]` whenever `use_rel=True`! Thus `DDPF-Lite` with `phase6_base.yaml` bounds would STILL cap majority clients at `0.40` instead of pure `FedAvg * g(R_k^t)`. **Bug 2 (`ddpf_runner.py:199–205`):** Even if MC Dropout is disabled, `_extract_l2_normalized_diagnostic_stats` still runs extra forward passes on `diag_loader` unless gated off. |
| **`Refined DDPF-Neuro v2` (`R1`: Mean-Centered Residual Uplift)** | Not present anywhere in `federated/ddpf/aggregation.py` | **FAIL (Not Implemented)** | Need new aggregation mode `residual_uplift` implementing $m_k^t = g(R_k^t)\,p_k\,\max(\epsilon_{\min}, 1 + \beta_D(D_k^t - \bar{D}) + \beta_\Psi(\Psi_k^t - \bar{\Psi}))$ with relaxed simplex bounds (`[0.02, 0.70]`) and unit tests. |

---

## 2. Reliability Diagnostic Logging Verification (`federated/ddpf/strategy.py`)

Verified directly against `DDPFNeuroStrategy.aggregate_train` (`strategy.py:160–198`) written every round to `client_round_diagnostics.csv` (`ddpf_runner.py:401–409`):

| Required Diagnostic Field | Exact Logged Column in `strategy.py` | Status |
|---|---|---|
| Client reliability score ($R_k^t$) | `"reliability_score": float(r_in.get("reliability_score", 0.0))` (`line 177`) | **PASS** |
| Cosine similarity to median update ($\cos(\Delta_k^t, \bar{\Delta}_{\text{med}}^t)$) | `"cos_to_median": float(r_in.get("cos_to_median", 0.0))` (`line 185`) | **PASS** |
| Update norm ratio ($\|\Delta_k^t\|_2 / m_\Delta^t$) | `"norm_ratio": float(r_in.get("norm_ratio", 0.0))` (`line 187`) | **PASS** |
| Final aggregation weight ($w_k^t$) | `"aggregation_weight": float(w_in.get("weight", 0.0))` (`line 173`) | **PASS** |
| Reliability gate ($g(R_k^t)$) & validity | `"reliability_gate"` (`line 175`), `"is_valid"` (`line 172`), `"sample_prior"` (`line 174`) | **PASS** |

*Caveat:* All `4` required fields are logged **only** when running via `DDPFNeuroStrategy` (`ddpf_runner.py`). Standard `FedAvg` (`baselines.py`) does not log reliability diagnostics.

---

## 3. Summary of Federated Implementation Readiness

**Verdict:** **`FAIL` (Targeted Phase 8 Code Additions & Bug Fixes Required)**
- Do **not** modify Phase 6 behavior or configs in place. Create a clean, unit-tested `federated/phase8/` extension (or explicitly versioned flags) fixing:
  1. `aggregation.py`: add explicit `mode: "reliability_fedavg"` (skipping `[w_min, w_max]` clamping so `DDPF-Lite` uses exact `p_k * g(R_k)`) and `mode: "residual_uplift"` (`Refined DDPF-Neuro v2` with `[0.02, 0.70]` bounds).
  2. `ddpf_runner` / `baselines`: support `num_clients = 6` (`C1..C6`), manifest-driven `npz_path` resolution, custom Phase 8 validation manifests (`val_patients.csv` + `val_africa.csv`), and client-matched test sweeps (`test_africa.csv` + client-matched `test_188` subsets) while leaving `federated/simulation/runner.py` (`5`-client Phase 4 checks) untouched.
  3. Skip `_extract_l2_normalized_diagnostic_stats` bottleneck hook when `use_diversity=False` and `use_difficulty=False` so `DDPF-Lite` achieves near-`FedAvg` speed.
