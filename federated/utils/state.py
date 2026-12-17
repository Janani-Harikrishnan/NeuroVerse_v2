"""State serialization, BatchNorm partitioning, communication byte counting, and seeding."""

from __future__ import annotations

import os
import random
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


def set_fl_seeds(seed: int) -> None:
    """Fix Python, NumPy, and PyTorch/CUDA seeds deterministically."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_bn_parameter_keys(model: nn.Module) -> list[str]:
    """Return sorted state_dict keys belonging to any BatchNorm layer."""
    bn_prefixes = [
        name
        for name, mod in model.named_modules()
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
    ]
    sd_keys = list(model.state_dict().keys())
    return [
        k for k in sd_keys if any(k == p or k.startswith(f"{p}.") for p in bn_prefixes)
    ]


def split_fedbn_state_dict(
    state_dict: dict[str, torch.Tensor], bn_keys: set[str] | list[str]
) -> tuple[OrderedDict[str, torch.Tensor], OrderedDict[str, torch.Tensor]]:
    """Split a full state_dict into (non_bn_state_dict, bn_state_dict)."""
    bn_set = set(bn_keys)
    non_bn: OrderedDict[str, torch.Tensor] = OrderedDict()
    bn: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in state_dict.items():
        if k in bn_set:
            bn[k] = v.detach().cpu().clone()
        else:
            non_bn[k] = v.detach().cpu().clone()
    return non_bn, bn


def merge_fedbn_state_dict(
    non_bn_sd: dict[str, torch.Tensor], bn_sd: dict[str, torch.Tensor]
) -> OrderedDict[str, torch.Tensor]:
    """Merge non-BatchNorm global parameters with client-local BatchNorm state."""
    merged: OrderedDict[str, torch.Tensor] = OrderedDict()
    for k, v in non_bn_sd.items():
        merged[k] = v.detach().cpu().clone()
    for k, v in bn_sd.items():
        merged[k] = v.detach().cpu().clone()
    return merged


def get_trainable_param_names(model: nn.Module) -> list[str]:
    """Return ordered list of trainable parameter names for FedProx / SCAFFOLD."""
    return [name for name, param in model.named_parameters() if param.requires_grad]


def bytes_of_state_dict(sd: dict[str, torch.Tensor]) -> int:
    """Compute exact payload bytes of a tensor dictionary."""
    return sum(int(v.numel()) * int(v.element_size()) for v in sd.values())


def atomic_torch_save(obj: Any, target_path: Path) -> None:
    """Atomically save a PyTorch checkpoint/state file via temporary file + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f".{target_path.name}.tmp")
    torch.save(obj, tmp_path)
    os.replace(tmp_path, target_path)
