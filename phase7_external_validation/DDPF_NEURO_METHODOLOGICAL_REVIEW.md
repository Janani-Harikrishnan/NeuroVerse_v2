# Critical Methodological Review and Refinement of DDPF-Neuro (Stage C)

**Review Date:** `2026-12-16`  
**Evidence Base:** Exact code audit of [difficulty.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/difficulty.py), [reliability.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/reliability.py), [diversity.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/diversity.py), [aggregation.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/aggregation.py), [ddpf_runner.py](file:///home/janani/Projects/Neuroverse/federated/phase6/ddpf_runner.py), [phase6_base.yaml](file:///home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml), and measured Phase 6 outputs ([matched_multiseed_summary.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/matched_multiseed_summary.csv), [component_ablations.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/component_ablations.csv), [robustness_results.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/robustness_results.csv)).

---

## Executive Methodological Diagnosis

Phase 6 established that **DDPF-Neuro does NOT consistently beat `FedAvg` in clean global test Dice**:
- On clean `combined_non_iid` (`3` seeds), `FedAvg` leads globally (`0.8199 ± 0.0060` vs `DDPF-Neuro 0.8161 ± 0.0118`), and on `quantity_skew` (`seed=42`) `FedAvg` beats `DDPF-Neuro` (`0.8098` vs `0.7977`, Holm $p = 7.18 \times 10^{-14}$).
- Even more tellingly, in the Phase 6 component ablation ([component_ablations.csv](file:///home/janani/Projects/Neuroverse/results/phase6/tables/component_ablations.csv)), disabling adaptive aggregation (`w/o Adaptive Agg = FedAvg + Ditto`) achieved **`0.8180` Global Test Dice** and **`0.7873` Personalized Mean Dice**, outperforming **`Full DDPF-Neuro` (`0.8064` Global, `0.7797` Pers)**.

Rather than defending unnecessary algorithmic complexity, this review identifies *exactly why* the current formulation loses clean global accuracy under quantity skew, fixes the evaluation blind spot around personalization, scrutinizes the reliability gate under realistic non-malicious domain shifts, and identifies the simplest defensible candidate architecture (`DDPF-Lite` vs. `Refined DDPF-Neuro v2`).

---

## C1. Quantity-Skew Weakness: Root Cause & Minimal Fixes

### Root Cause in Current Implementation (`aggregation.py` & `phase6_base.yaml`)
In [aggregation.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/aggregation.py) (lines `54–65, 112, 119`), server weights are computed as:
$$m_k^t = g(R_k^t)\,\Big[(1 - \alpha_D - \alpha_\Psi)\,p_k + \alpha_D\,\hat{d}_k^t + \alpha_\Psi\,\hat{\psi}_k^t\Big], \qquad w^t = \Pi_{[w_{\min}, w_{\max}]}\!\left(\frac{m^t}{\sum_j m_j^t}\right)$$
with static [phase6_base.yaml](file:///home/janani/Projects/Neuroverse/configs/phase6/phase6_base.yaml) hyperparameters `alpha_difficulty = 0.25`, `alpha_diversity = 0.20`, `min_client_weight = 0.08`, and `max_client_weight = 0.40`.

Two concrete biases arise when client counts are skewed (e.g., `quantity_skew`: `[53, 88, 140, 228, 367]`, `CV = 0.6425`; `combined_non_iid`: `[60, 100, 150, 230, 336]`, `CV = 0.5617`):
1. **Static `45%` Uniform Redirection:** Because $\hat{d}_k^t$ and $\hat{\psi}_k^t$ are normalized over `[0.05, 1.05]` across clients *regardless of $n_k$*, `45%` of total aggregation mass is redistributed roughly toward $1/K$ (`20%` per client) and **further distorted by hard simplex capping** (`w_max = 0.40`, `w_min = 0.08`). In `combined_non_iid`, `C4+C5` contribute `64.6%` of all clean training scans (`566/876`), yet static DDPF caps `C5` below its `0.3836` sample share (`0.256–0.292` observed in Phase 5) while elevating noisy gradient estimates from small `C1` (`n_1 = 60`).
2. **Double Counting of Update Variance:** Under `quantity_skew` with balanced data distribution, small clients naturally have noisier 1-epoch updates $\Delta_k^t$ (higher cosine distance from the majority), which inflates `raw_update_diversity` $\psi_{\text{upd}, k}^t$ in [diversity.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/diversity.py) (`lines 70–79`) even when the client has no unique clinical distribution! Thus Component C can inadvertently upweight stochastic finite-sample variance.

### Alternative Formulations Investigated
| Candidate Refinement | Mathematical Mechanism | Expected Behavior | Verdict |
|---|---|---|---|
| **R1. Sample-Prior Centered Additive Bounded Shift** | Replace `(1 - alpha_eff)*p_k + alpha_eff*u_hat` with reliability-gated sample prior boosted *multiplicatively around `1`* in a tight residual band: $m_k^t = g(R_k^t)\,p_k\,(1 + \beta_D(D_k^t - \bar{D}) + \beta_\Psi(\Psi_k^t - \bar{\Psi}))$ with small $\beta_D = \beta_\Psi \approx 0.15$ and relax `[w_min, w_max]` to `[0.02, 0.70]`. | Preserves $n_k/N$ scaling law (`C5` is not artificially starved by `0.40` cap) while still giving difficult/diverse rare-domain clients bounded relative uplift (`±30%` max, never stealing `45%` flat mass). | **Strongest theoretical fix for `v2`** (zero extra hyperparameters on client side) |
| **R2. Cohort-Imbalance Attenuated `alpha_eff`** | Scale $\alpha_D^{\text{eff}} = \alpha_{D,0}\exp(-\lambda_{\text{cv}}\,\text{CV}(n))$, and/or drop min-max normalization amplification on `diversity` when variance across clients is small. | Collapses smoothly toward `FedAvg + R_k` when `n_k` skew is severe; risks losing rare-client boost in `combined_non_iid` (`C1` is both small AND clinically distinct). | Inferior to **R1** on genuine small hospitals (e.g. `BraTS-Africa` vs `BraTS-2021`) |
| **R3. Variance-Aware Diversity Normalization** | Compute $\psi_{\text{upd},k}^t$ using **epoch-averaged** or **sample-weighted normalized** representations and set `alpha_diversity = 0` when update variance explains divergence rather than latent bottleneck distance. | Reduces finite-sample noise inflation on small `C1`, though requires tuning noise floor. | Useful companion check for **R1** |
| **R4. `FedAvg + Reliability Gate (+ Ditto)` (`DDPF-Lite`)** | Keep exact FedAvg weighting $p_k = n_k / \sum_j n_j$ inside $g(R_k^t)$ (`alpha_D = alpha_Psi = 0`, `w_min = 0, w_max = 1`), retaining only Component B (Reliability) + Ditto Personalization. | Removes Components A & C entirely; reproduces Phase 6's top clean ablation (`0.8180` Global / `0.7873` Pers) while retaining Byzantine/noise resistance (`~+0.04` Dice under C4 noise/sign-flip). | **Mandatory parsimonious benchmark** |

**Key Recommendation:** Do **not** blindly patch DDPF-Neuro with complex meta-learners. In Phase 8, pit **Parimonious `FedAvg + Reliability Gate + Ditto`** directly against **`Refined DDPF-Neuro v2` (R1: mean-centered residual uplift around $p_k$ + relaxed `[0.02, 0.70]` simplex)**. Keep Components A & C **only if** **R1** beats `FedAvg + Reliability Gate + Ditto` on real cross-domain (`BraTS 2021 + BraTS-Africa`) worst-client / rare-subregion generalization without degrading clean global Dice!

---

## C2. Personalization Evaluation Protocol Fix (Eliminating Shared-Test Bias)

### Why Phase 6 Underestimated Personalization
Phase 6 evaluated every local client model $\{\phi_1, \dots, \phi_5\}$ on the same globally mixed `188`-patient BraTS test set. Because `C1` (`combined_non_iid`) specializes on small ET/NCR-rich tumours (`mean burden = 0.577%`) while `C5` sees edema-heavy large tumours (`1.171%`), testing `C1` on `C5`-like cases measures **out-of-domain drop**, not local clinical benefit—explaining why `Pers Mean (0.7797)` appeared lower than `Global (0.8064)` on `combined_non_iid`.

### Rigorous Client-Matched Evaluation Protocol for Phase 8
1. **Strict Separation of Cohorts:**
   - **Shared Out-of-Domain Test (`BraTS-Africa` test & BraTS `188`-test):** Evaluates the **Global Consensus Model $\theta^*$** alone (and optionally cross-domain generalization of local models as a negative transfer check).
   - **Client-Matched Local Test Cohorts $\{\mathcal{D}^{\text{test}}_k\}$:**
     - *Natural Domain Setting (BraTS 2021 + BraTS-Africa):* Split `BraTS-Africa` at patient level (seed `42`, stratified by center/diagnosis, e.g., `60%` local FL train+val / `40%` strictly held-out local hospital test $\mathcal{D}^{\text{test}}_{\text{Africa}}$), and pair with BraTS 2021's held-out `test_patients.csv` (`188` patients) for North American/European clients!
     - *Matched Heterogeneous Synthetic Setting (`combined_non_iid`, `tumour_burden_skew`, `region_skew`):* Partition `test_patients.csv` (`188` patients — **frozen after training, never touched during round/checkpoint selection**) deterministically into 5 domain-matched held-out test subsets $\{\mathcal{D}^{\text{test}}_1, \dots, \mathcal{D}^{\text{test}}_5\}$ using each training client's training-only `(burden, p1, p2, p4)` centroid rules from [design_client_partitions.py](file:///home/janani/Projects/Neuroverse/scripts/design_client_partitions.py).
2. **Required Reported Metrics (Zero Leakage):**
   - **Global Test:** `Global Model (theta*)` on global BraTS test & external `BraTS-Africa` test (`WT, TC, ET, Mean Dice, IoU, HD95`).
   - **Client-Matched Local Test:** Evaluate **three** models on each client's own $\mathcal{D}^{\text{test}}_k$: `(i) Pure Local-Only Baseline`, `(ii) Global Consensus Model theta*`, and `(iii) Ditto Personalized Model phi_k`.
   - **Fairness & Personalization Gain:** `Client-Matched Mean Dice`, `Worst-Client Matched Dice`, `Client Std`, and **Client-Level Personalization Gain** $\Delta^{\text{pers}}_k = \text{Dice}(\phi_k, \mathcal{D}^{\text{test}}_k) - \text{Dice}(\theta^*, \mathcal{D}^{\text{test}}_k)$ (count of clients improved out of $K$).

---

## C3. Audit of the Reliability Gate (`federated/ddpf/reliability.py`)

Inspected line-by-line in [reliability.py](file:///home/janani/Projects/Neuroverse/federated/ddpf/reliability.py) (`lines 46–178`):

| Audit Dimension | Verified Behavior in Code | Realistic FL Assessment & Vulnerability |
|---|---|---|
| **Information Used** | Uses only client state-dict deltas $\Delta_k^t$, previous delta $\Delta_k^{t-1}$, and `num_examples` $n_k$. Does **not** trust client loss or uncertainty scalars for $R_k^t$. | Available natively in synchronous/round-based FL without sharing raw MRI or intermediate activations. |
| **Communication Overhead** | **`0` extra bytes** (server already receives $\Delta_k^t$ for aggregation). | Zero communication penalty; negligible server CPU RAM/compute (~0.1 s for 5×12.87M floats). |
| **Susceptibility to Client Manipulation** | **Robust against scalar lying;** bounded against single-client `sign_flip` / `gaussian_noise` (`Phase 6 Stage 4`: `+0.0509` & `+0.0471` recovery over `w/o Reliability`). **Vulnerable to ≥50% coordinated Sybil collusion** (coordinate-wise median shifts if ≥3 of 5 collude) and **adaptive stealth attacks** constrained inside `cos_med >= -0.15` and `norm_ratio <= 1.8`. | Explicitly state `< 50%` honest-majority threat model assumption; do not claim Byzantine immunity against colluding majorities. |
| **Risk Under Real Multi-Center Domain Shift** | **CRITICAL RISK IDENTIFIED:** Thresholds `min_cosine_threshold = -0.15` and `norm_ratio_tolerance = 1.8` were tuned on **same-domain BraTS 2021 clients**. When an authentic 1.5T hospital (`BraTS-Africa`) participates alongside `3T` BraTS 2021 clients, genuine scanner/domain-shift gradients can exhibit lower `cos_to_median` (`s_align`) and **get misclassified as unreliable or suppressed by `g(R_k)`**, starving the very underrepresented hospital FL aims to help! | **Mandatory Phase 8 Check:** Log raw `cos_to_median`, `norm_ratio`, and `R_k` for `BraTS-Africa` client across all rounds, and verify `R_Africa` is NOT suppressed under genuine non-malicious shift! |
| **Scope of Empirical Benefit So Far** | Outside simulated Stage 4 faults, `w/o Reliability` matched `Full DDPF-Neuro` on clean `combined_non_iid` (`0.8067` vs `0.8064` Global). | Therefore, Reliability Gate is a **low-cost safety insurance layer (`0` comm, negligible compute)** rather than a clean-data accuracy booster—must be claimed strictly as such unless multi-site outliers occur naturally. |

---

## C4. Scientific Comparison of Five Competing Variants

| Variant | Components Enabled | Extra Comm vs FedAvg | Extra Runtime (10 rnds) | Clean `combined_non_iid` Evidence (Global / Client Mean) | Corruption Resistance (`Noise` / `Sign-Flip`) | Scientific Verdict |
|---|---|---|---|---|---|---|
| **1. `FedAvg`** | $p_k = n_k/N$ | `0` | `0 s` | **`0.8199`** (3-seed) / `0.7819` | Weak (`0.7605` / `0.7804`) | Strong clean global baseline; vulnerable to outliers & lower worst-client fairness (`0.7504`). |
| **2. `FedAvg + Reliability Gate`** | $p_k$ gated by $g(R_k^t)$ | `0 B` | `< 2 s` | Expected `~0.818–0.820` *(test directly in Phase 8)* | High *(from $g(R_k^t)$)* | **Simplest clean+robust global aggregator.** |
| **3. `FedAvg + Reliability Gate + Ditto`** (`DDPF-Lite`) | $p_k \cdot g(R_k^t)$ + Ditto $\phi_k$ | `0 B` | `~9–10 s` *(Ditto only; **no MC overhead**)* | **`0.8180` / `0.7873`** *(observed in Phase 6 ablation, `seed=42`)* | High *(from $g(R_k^t)$)* | **Strongest evidence-backed parsimonious method** (eliminates `~80 s` MC dropout overhead & quantity-skew penalty). |
| **4. `Full DDPF-Neuro` (Phase 6)** | Static `A(0.25) + B + C(0.20) + D[0.08,0.40] + Ditto` | `+141 KB` (`+0.0027%`) | `+150–170 s` | `0.8161` (3-seed) / **`0.7949`** | **Highest measured** (`0.7988` / `0.7939`) | **Too complex for clean quantity-skewed regimes** (`w/o Adaptive Agg` beat it cleanly). |
| **5. `Refined DDPF-Neuro v2` (`R1`)** | Mean-centered residual uplift around $p_k$ ($\beta_D=\beta_\Psi=0.15$) + $g(R_k^t)$ + Ditto | `+141 KB` *(or `0 B` if update-only $\Psi$)* | `+90–160 s` *(test w/ and w/o MC)* | Unexecuted — hypothesized to match `FedAvg+R+Ditto` cleanly while elevating true minority domains (`BraTS-Africa`) | High | **Only justified to retain Components A+C if it significantly beats Variant 3 (`DDPF-Lite`) in Phase 8!** |

### Clear Principle Going Forward
We **recommend promoting Variant 3 (`FedAvg + Reliability Gate + Ditto` / `DDPF-Lite`) as the new primary evidence-backed candidate** alongside testing **`Refined DDPF-Neuro v2 (R1)`** on real cross-domain (`BraTS 2021 + BraTS-Africa`) benchmarks. If `DDPF-Neuro v2` does not demonstrably outperform `FedAvg + Reliability Gate + Ditto` on real heterogeneous data, we drop Components A & C in favor of the simpler, faster, equally robust `DDPF-Lite`.
