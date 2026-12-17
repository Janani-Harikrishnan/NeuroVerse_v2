# Phase 3 Centralized Baselines Report

**Generated (UTC):** `2026-12-08T19:16:00Z`  
**Status:** **`PASS`** (Complete single-seed reference runs `seed = 42` for both `3D U-Net` and `SegResNet`; multi-seed runs `43, 44` deferred due to GPU runtime budget—see Section 6)  
**Hardware Device:** `NVIDIA GeForce RTX 5060 Laptop GPU` (`7.53 GB` VRAM, `PyTorch 2.10.0+cu128`, `MONAI 1.6.0`)

---

## 1. Completed vs. Planned Experiments

- **Completed (Executed & Verified):**
  - `unet3d_seed42` (`15` epochs, `876` train / `187` val / `188` held-out test)
  - `segresnet_seed42` (`15` epochs, `876` train / `187` val / `188` held-out test)
- **Planned / Deferred (Not Executed Yet):**
  - Additional random seeds `43` and `44` configured in `configs/centralized/*.yaml` were not executed because `segresnet_seed42` required `4,549.45 s` (`75.8 min`, `~281.2 s/epoch`) on the 50W laptop GPU; executing 3 seeds of both models would require `~4.5 hours`. No multi-seed results are extrapolated or fabricated.

---

## 2. Shared Experimental Protocol & Loss Formulation

Both architectures used the exact same dataset splits, preprocessing, dataloader, loss, optimizer, and evaluation pipeline (`configs/centralized/unet3d.yaml`, `configs/centralized/segresnet.yaml`):

- **Input Layout:** `[B, 4, D, H, W]` (`["flair", "t1", "t1ce", "t2"]`), `96 × 96 × 96` patches, `patches_per_load = 2`, `batch_size = 1` patient (`2` patches/step), `tumor_bias_prob = 0.70`, 3D axis flips + foreground intensity jitter.
- **Output Classes:** `[B, 4, D, H, W]` logits for remapped classes `{0: Background, 1: NCR/NET, 2: Edema, 3: Enhancing Tumour}`.
- **Loss Formulation (`centralized/training/losses.py`):**
  $$\mathcal{L} = \lambda_{\text{Dice}} \mathcal{L}_{\text{Dice}}(\text{softmax}(z_{\text{fp32}}), y_{\text{onehot}}, \text{include\_bg}=\text{False}) + \lambda_{\text{CE}} \mathcal{L}_{\text{CE}}(z_{\text{fp32}}, y)$$
  with $\lambda_{\text{Dice}} = 1.0$, $\lambda_{\text{CE}} = 1.0$, evaluated in `float32` outside autocast.
- **Mixed Precision & Numerical Stability Note:** An initial `float16` autocast run (`unet3d_seed42`, `task-245`) triggered a `NaN` loss at step `710/876` of Epoch 1 due to `float16` softmax/exp overflow; switching to native **`bfloat16` autocast** (`torch.cuda.is_bf16_supported() == True` on RTX 5060) with `float32` loss computation and gradient clipping (`max_norm = 1.0`) resolved overflow completely across all 30 model-epochs.
- **Optimization & Selection:** `AdamW` (`lr = 5e-4`, `weight_decay = 1e-5`), `CosineAnnealingLR` (`min_lr = 1e-6`), `val_interval = 5`, best checkpoint selected strictly by **`val_mean_dice` (`187` patients)**; held-out **`test` (`188` patients)** evaluated once on the selected best checkpoint using sliding-window inference (`roi_size = 96³`, `sw_batch_size = 4`, `overlap = 0.25`, `mode = "gaussian"`).
- **Empty-Region Convention:** Both GT & Pred empty $\rightarrow$ `Dice=1, IoU=1, Precision=1, Recall=1, HD95=0.0`; exactly one empty $\rightarrow$ `0.0` overlap and `HD95=NaN` (excluded from finite mean HD95, mismatch count reported explicitly).

---

## 3. Quantitative Results (Seed = 42)

### 3.1 Held-Out Test Set Performance (`188` Patients)

| Model | Params | Best Ep | WT Dice | TC Dice | ET Dice | **Mean Dice** | WT IoU | TC IoU | ET IoU | WT HD95 (mm) | TC HD95 (mm) | ET HD95 (mm) | **Mean HD95** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **3D U-Net** | 12,872,425 | 15 | 0.9062 | 0.8755 | 0.8163 | **0.8660** | 0.8404 | 0.8086 | 0.7353 | 16.8805 | 9.8350 | 7.8625 | **11.6359** |
| **SegResNet** | 18,791,940 | 15 | **0.9208** | **0.8902** | **0.8383** | **0.8831** | **0.8603** | **0.8317** | **0.7630** | **11.1092** | **7.7013** | **7.2401** | **8.6973** |

#### Test Precision, Recall & Empty-Mismatch Counts (`188` Patients)

| Model | WT Prec / Rec | TC Prec / Rec | ET Prec / Rec | Mean Prec / Rec | HD95 Valid Cases (WT / TC / ET) | Empty Mismatches (WT / TC / ET) |
|---|---|---|---|---|---|---|
| **3D U-Net** | 0.9265 / 0.9006 | 0.8927 / 0.8857 | 0.8156 / 0.8537 | 0.8783 / 0.8800 | 188 / 187 / 182 | 0 / 1 / 6 |
| **SegResNet** | 0.9316 / 0.9194 | 0.9198 / 0.8896 | 0.8551 / 0.8519 | 0.9022 / 0.8870 | 188 / 187 / 183 | 0 / 1 / 5 |

### 3.2 Validation Set Performance (`187` Patients, Best Epoch = 15)

| Model | Val WT Dice | Val TC Dice | Val ET Dice | **Val Mean Dice** | Val Mean IoU | Val Mean HD95 (mm) |
|---|---:|---:|---:|---:|---:|---:|
| **3D U-Net** | 0.9101 | 0.8842 | 0.8350 | **0.8764** | 0.8111 | 10.4979 |
| **SegResNet** | **0.9222** | **0.8987** | **0.8528** | **0.8912** | **0.8314** | **7.3680** |

---

## 4. Runtime & Hardware Utilization

| Model | Total Train Time | Time / Epoch | Peak GPU VRAM | Hardware Capacity |
|---|---:|---:|---:|---|
| **3D U-Net (`unet3d_seed42`)** | `864.49 s` (`14.4 min`) | `~52.4 s` | **`0.929 GB`** | `7.53 GB` (`12.3%` used) |
| **SegResNet (`segresnet_seed42`)** | `4,549.45 s` (`75.8 min`) | `~281.2 s` | **`2.918 GB`** | `7.53 GB` (`38.8%` used) |

- **Key Architectural Trade-off:** `SegResNet` outperforms `3D U-Net` across all segmentation accuracy and boundary metrics (`+0.0171` Mean Dice, `-2.94 mm` Mean HD95 on held-out Test), while `3D U-Net` trains **`5.26×` faster** at **`0.929 GB` VRAM**. This provides a clear empirical baseline for choosing or benchmarking `3D U-Net` vs `SegResNet` in multi-round Federated Learning (Phase 4/5).

---

## 5. Saved Artifacts & Verification

- **Checkpoints:**
  - `results/checkpoints/centralized/unet3d_seed42/{best_model.pt,last_model.pt}`
  - `results/checkpoints/centralized/segresnet_seed42/{best_model.pt,last_model.pt}`
- **Logs & Per-Patient Metrics:**
  - `results/logs/centralized/unet3d_seed42/{training_history.csv,run_summary.json,val_per_patient_metrics.csv,test_per_patient_metrics.csv,val_predictions/,test_predictions/}`
  - `results/logs/centralized/segresnet_seed42/{training_history.csv,run_summary.json,val_per_patient_metrics.csv,test_per_patient_metrics.csv}`
  - `results/logs/centralized/centralized_experiments_summary.json`
- **Tables & Figures:**
  - `results/tables/centralized_baselines_runs.csv`
  - `results/tables/centralized_baselines_comparison.csv`
  - `results/figures/centralized_training_curves.png`
  - `results/figures/centralized_qualitative_comparison.png`

---

## 6. Limitations

1. **Single Seed (`seed = 42`):** Only one complete seed per architecture was executed due to `SegResNet` requiring `75.8 min` per 15-epoch run on the laptop GPU; multi-seed variance (`43, 44`) remains deferred.
2. **15-Epoch Horizon:** Both models were still improving monotonically at Epoch 15 (`CosineAnnealingLR` reached `1e-6`), so longer schedules (e.g., 30–50 epochs) could yield slightly higher upper-bound Dice, though the `0.8660` / `0.8831` held-out test Mean Dice already provides a strong centralized upper bound for FL comparison.
3. **Qualitative False Positives on Small/Diffuse Lesions:** Visual inspection (`centralized_qualitative_comparison.png`) highlights occasional false-positive edema islands (`BraTS2021_01341`) and boundary ambiguity on large diffuse non-enhancing tumours (`BraTS2021_01533`), motivating uncertainty- and difficulty-aware modeling in **DDPF-Neuro**.
