"""Federated 3D U-Net model builder reusing centralized architecture definitions."""

from __future__ import annotations

from typing import Any

import torch.nn as nn
from monai.networks.nets import UNet

from centralized.models.architectures import build_model as build_centralized_model


def build_fl_model(algorithm: str, model_cfg: dict[str, Any]) -> nn.Module:
    """Build 3D U-Net for federated baselines.

    - FedAvg, FedProx, SCAFFOLD: reuse the exact centralized UNet (InstanceNorm3d).
    - FedBN: builds the exact same 3D U-Net backbone with BatchNorm3d(affine=True,
      track_running_stats=True) so client-local BN parameters & running statistics
      exist and remain local per Li et al. (ICLR 2021).
    """
    algo = algorithm.lower()
    if algo == "fedbn":
        channels = tuple(int(c) for c in model_cfg.get("channels", [32, 64, 128, 256, 320]))
        strides = tuple(int(s) for s in model_cfg.get("strides", [2, 2, 2, 2]))
        return UNet(
            spatial_dims=3,
            in_channels=int(model_cfg.get("in_channels", 4)),
            out_channels=int(model_cfg.get("out_channels", 4)),
            channels=channels,
            strides=strides,
            num_res_units=int(model_cfg.get("num_res_units", 2)),
            norm=("batch", {"affine": True, "track_running_stats": True}),
            dropout=float(model_cfg.get("dropout", 0.0)),
        )

    cfg_copy = dict(model_cfg)
    cfg_copy["name"] = "unet3d"
    return build_centralized_model(cfg_copy)
