"""Centralized 3D segmentation model builders (MONAI + PyTorch)."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from monai.networks.nets import SegResNet, UNet


def build_model(model_cfg: dict[str, Any]) -> nn.Module:
    """Instantiate a supported 3D medical segmentation architecture from config."""
    name = str(model_cfg["name"]).lower()
    in_channels = int(model_cfg.get("in_channels", 4))
    out_channels = int(model_cfg.get("out_channels", 4))
    dropout = float(model_cfg.get("dropout", 0.0))

    if name == "unet3d":
        channels = tuple(int(c) for c in model_cfg.get("channels", [32, 64, 128, 256, 320]))
        strides = tuple(int(s) for s in model_cfg.get("strides", [2, 2, 2, 2]))
        num_res_units = int(model_cfg.get("num_res_units", 2))
        norm = str(model_cfg.get("norm", "INSTANCE"))
        return UNet(
            spatial_dims=3,
            in_channels=in_channels,
            out_channels=out_channels,
            channels=channels,
            strides=strides,
            num_res_units=num_res_units,
            norm=norm,
            dropout=dropout,
        )

    if name == "segresnet":
        init_filters = int(model_cfg.get("init_filters", 32))
        blocks_down = tuple(int(b) for b in model_cfg.get("blocks_down", [1, 2, 2, 4]))
        blocks_up = tuple(int(b) for b in model_cfg.get("blocks_up", [1, 1, 1]))
        norm = str(model_cfg.get("norm", "INSTANCE"))
        return SegResNet(
            spatial_dims=3,
            init_filters=init_filters,
            in_channels=in_channels,
            out_channels=out_channels,
            blocks_down=blocks_down,
            blocks_up=blocks_up,
            norm=norm,
            dropout_prob=dropout if dropout > 0.0 else None,
        )

    raise ValueError(f"Unsupported architecture '{name}'. Expected 'unet3d' or 'segresnet'.")
