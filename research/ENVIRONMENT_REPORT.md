# Environment Report

**Inspection Date:** 2026-12-07  
**Operating System:** Ubuntu Linux  
**Target Conda Environment:** `fast_gpu` (`/home/janani/miniconda3/envs/fast_gpu/bin/python`)  
**Execution Policy:** GPU-only (`cuda:0`). No packages were upgraded, installed, or modified during this inspection.

---

## 1. Hardware & CUDA Status

| Component | Observed Value |
|---|---|
| GPU Model | NVIDIA GeForce RTX 5060 Laptop GPU |
| NVIDIA Driver Version | `595.91.07` |
| Driver-Reported CUDA Version | `13.2` (`nvidia-smi`) |
| PyTorch CUDA Available | `True` |
| PyTorch CUDA Runtime Version | `12.8` (`torch 2.10.0+cu128`) |
| GPU Device Count | `1` |
| Total VRAM (PyTorch `get_device_properties`) | `7.53 GB` (`8151 MiB` reported by `nvidia-smi`) |
| Free VRAM at Inspection | `7.41 GB / 7.53 GB` (`15 MiB` used by Xorg) |

---

## 2. Software Stack (`conda activate fast_gpu`)

| Package | Required | Status | Installed Version |
|---|---|---|---|
| Python | Yes | Installed | `3.10.19` |
| PyTorch | Yes | Installed | `2.10.0+cu128` |
| MONAI | Yes | Installed | `1.6.0` |
| Flower (`flwr`) | Yes | Installed | `1.30.0` (`flwr-datasets 0.6.0` also present) |
| NumPy | Yes | Installed | `2.2.6` (active via `pip`; see note below) |
| SciPy | Yes | Installed | `1.15.3` |
| Pandas | Yes | Installed | `2.3.3` |
| Scikit-learn | Yes | Installed | `1.7.2` |
| Matplotlib | Yes | Installed | `3.10.8` |
| TensorBoard | Yes | **MISSING** | Not installed (`No module named 'tensorboard'`) |

### Additional Relevant Packages Observed in `fast_gpu`
- `nibabel`: `5.4.2` (supports direct reading of `.nii` / `.nii.gz` NIfTI volumes)
- `torchvision`: `0.25.0`, `torchaudio`: `2.11.0.dev20260223+cu128`
- `einops`: `0.8.2`, `PyYAML`: `6.0.3`, `tqdm`: `4.67.3`
- `SimpleITK`: Not installed (optional; `nibabel` + `monai` cover standard BraTS NIfTI loading)
- `quickstart-pytorch`: `1.1.6` (editable/linked to `/home/janani/Neuroverse/Federated/quickstart-pytorch` — will NOT be used in the new project)

### Environment Notes
1. **NumPy metadata discrepancy:** `python -c "import numpy; print(numpy.__version__)"` and `pip list` report `numpy 2.2.6`, while `conda list` shows an entry for `numpy 1.26.4`. This typically occurs when `pip` upgrades `numpy` inside a conda environment without removing conda's metadata. Runtime imports resolve to `2.2.6`.
2. **Legacy editable package:** `quickstart-pytorch` in `fast_gpu` points to the old `/home/janani/Neuroverse/Federated/quickstart-pytorch` directory; our new project `/home/janani/Projects/Neuroverse` will remain completely independent of it.

---

## 3. Disk Space Status

```text
Filesystem      Size  Used Avail Use% Mounted on
/dev/nvme0n1p6  151G  137G  6.4G  96% /
```

- **Available Disk Space:** **`6.4 GB`** (`96%` used).
- **Impact:** Extracting the `13 GB` `BraTS2021_Training_Data.tar` archive onto `/` cannot succeed without either freeing disk space, using external storage, or streaming preprocessing directly from the `.tar` archive.

---

## 4. Missing Dependencies & Recommendations

1. **Install `tensorboard`** inside `fast_gpu` (with user approval) to satisfy the requested logging stack.
2. **Verify `torch.amp` / 3D UNet memory footprint** in a standalone GPU smoke test once Phase 1 is approved, keeping peak VRAM well below `7.53 GB`.
3. **Resolve storage constraint** (`6.4 GB` free) prior to raw NIfTI extraction or preprocessing.
