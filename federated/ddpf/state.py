"""State utilities, update deltas, bounded simplex projection, and hardware telemetry for DDPF-Neuro."""

from __future__ import annotations

import shutil
from collections import OrderedDict
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from federated.utils.state import atomic_torch_save, bytes_of_state_dict, set_fl_seeds

__all__ = [
    "atomic_torch_save",
    "bytes_of_state_dict",
    "compute_model_delta",
    "extract_representation_vector",
    "flatten_delta_vector",
    "get_system_telemetry",
    "has_nonfinite_tensors",
    "project_bounded_simplex",
    "set_fl_seeds",
]


def has_nonfinite_tensors(sd: dict[str, torch.Tensor]) -> bool:
    """Return True if any floating-point tensor in sd contains NaN or Inf."""
    for v in sd.values():
        if v.is_floating_point() and not torch.all(torch.isfinite(v)):
            return True
    return False


def compute_model_delta(
    new_sd: dict[str, torch.Tensor],
    ref_sd: dict[str, torch.Tensor],
    keys: list[str] | None = None,
) -> OrderedDict[str, torch.Tensor]:
    """Compute parameter update delta_sd = new_sd - ref_sd in float32 on CPU."""
    target_keys = keys if keys is not None else list(ref_sd.keys())
    delta: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k in target_keys:
        if k not in new_sd or k not in ref_sd:
            raise KeyError(f"Missing key '{k}' when computing model delta.")
        v_new = new_sd[k].detach().cpu()
        v_ref = ref_sd[k].detach().cpu()
        if v_new.is_floating_point():
            delta[k] = v_new.float() - v_ref.float()
        else:
            delta[k] = v_new.clone()
    return delta


def flatten_delta_vector(
    delta_sd: dict[str, torch.Tensor],
    keys: list[str] | None = None,
) -> torch.Tensor:
    """Flatten floating-point delta tensors into a single 1D float32 CPU vector."""
    target_keys = keys if keys is not None else list(delta_sd.keys())
    parts = [
        delta_sd[k].detach().cpu().float().reshape(-1)
        for k in target_keys
        if k in delta_sd and delta_sd[k].is_floating_point()
    ]
    if not parts:
        return torch.zeros(0, dtype=torch.float32)
    return torch.cat(parts, dim=0)


def extract_representation_vector(
    delta_sd: dict[str, torch.Tensor],
    model_template: nn.Module | None = None,
    tail_frac: float = 0.25,
) -> torch.Tensor:
    """Extract decoder/output-head parameter delta vector for diversity estimation.

    Uses decoder/final-head tensors (e.g., MONAI UNet 'model.2.*' and 'model.1.submodule.2.*'
    or the trailing fraction of floating-point state keys) so diversity tracks task-level
    feature/boundary specialization rather than raw input-layer noise.
    """
    fp_keys = [k for k, v in delta_sd.items() if v.is_floating_point()]
    rep_keys = [
        k
        for k in fp_keys
        if (".2." in k or k.startswith("model.2."))
    ]
    if not rep_keys:
        n_tail = max(1, int(round(len(fp_keys) * tail_frac)))
        rep_keys = fp_keys[-n_tail:]
    return flatten_delta_vector(delta_sd, keys=rep_keys)


def project_bounded_simplex(
    weights: np.ndarray,
    w_min: float = 0.0,
    w_max: float = 1.0,
) -> np.ndarray:
    """Project nonnegative scores onto {w: sum(w)=1, w_min <= w_i <= w_max}.

    Uses exact bisection on the Lagrange multiplier nu such that
    sum_i clip(weights_i - nu, w_min, w_max) = 1. Assumes feasibility:
    n * w_min <= 1 <= n * w_max.
    """
    w = np.asarray(weights, dtype=np.float64)
    n = len(w)
    if n == 0:
        return w
    if not np.all(np.isfinite(w)) or np.sum(np.maximum(w, 0.0)) <= 0.0:
        w = np.ones(n, dtype=np.float64) / float(n)
    else:
        w = np.maximum(w, 0.0)
        w = w / np.sum(w)

    eff_min = min(float(w_min), 1.0 / float(n))
    eff_max = max(float(w_max), 1.0 / float(n))

    if eff_min <= 0.0 and eff_max >= 1.0:
        return w

    lo = float(np.min(w) - eff_max) - 1.0
    hi = float(np.max(w) - eff_min) + 1.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = float(np.sum(np.clip(w - mid, eff_min, eff_max)))
        if s > 1.0:
            lo = mid
        else:
            hi = mid
    proj = np.clip(w - 0.5 * (lo + hi), eff_min, eff_max)
    # Remove tiny 1e-12 floating-point drift on the interior entries
    diff = 1.0 - float(np.sum(proj))
    if abs(diff) > 1e-12:
        interior = (proj > eff_min + 1e-12) & (proj < eff_max - 1e-12)
        if np.any(interior):
            proj[interior] += diff / float(np.sum(interior))
        else:
            proj /= float(np.sum(proj))
    return np.clip(proj, eff_min, eff_max)


def get_system_telemetry(project_root: str = "/home/janani/Projects/Neuroverse") -> dict[str, Any]:
    """Return GPU VRAM, system RAM, and disk free space metrics."""
    disk = shutil.disk_usage(project_root)
    info: dict[str, Any] = {
        "disk_free_gb": round(disk.free / (1024**3), 2),
        "ram_available_gb": None,
        "vram_allocated_gb": 0.0,
        "vram_peak_gb": 0.0,
        "vram_total_gb": 0.0,
    }
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    kb = float(line.split()[1])
                    info["ram_available_gb"] = round(kb / (1024**2), 2)
                    break
    except OSError:
        pass

    if torch.cuda.is_available():
        free_b, total_b = torch.cuda.mem_get_info(0)
        info["vram_allocated_gb"] = round(torch.cuda.memory_allocated(0) / (1024**3), 4)
        info["vram_peak_gb"] = round(torch.cuda.max_memory_allocated(0) / (1024**3), 4)
        info["vram_free_gb"] = round(free_b / (1024**3), 2)
        info["vram_total_gb"] = round(total_b / (1024**3), 2)
    return info
