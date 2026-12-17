"""Federated validation and held-out test evaluation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from centralized.evaluation.evaluator import evaluate_dataset
from centralized.training.dataset import BraTSNPZDataset


def evaluate_model_on_split(
    model: nn.Module,
    manifest_csv: Path,
    data_dir: Path,
    cfg: dict[str, Any],
    device: torch.device,
    compute_hd: bool = True,
    desc: str = "FL Eval",
    save_pred_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Evaluate a 3D U-Net state on a validation or held-out test split."""
    eval_cfg = cfg["evaluation"]
    ds = BraTSNPZDataset(
        manifest_csv=manifest_csv,
        data_dir=data_dir,
        mode="eval",
        seed=int(cfg["seed"]),
    )
    loader = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=min(4, int(cfg["training"].get("num_workers", 4))),
        pin_memory=True,
        persistent_workers=False,
    )
    model = model.to(device)
    use_amp = bool(cfg["training"].get("use_amp", True)) and device.type == "cuda"
    return evaluate_dataset(
        model=model,
        loader=loader,
        device=device,
        roi_size=tuple(int(x) for x in eval_cfg["roi_size"]),
        sw_batch_size=int(eval_cfg["sw_batch_size"]),
        overlap=float(eval_cfg["overlap"]),
        use_amp=use_amp,
        compute_hd=compute_hd,
        desc=desc,
        save_pred_dir=save_pred_dir,
    )


def summarize_per_client_metrics(
    per_client_summaries: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Compute mean-client, worst-client, and cross-client std over C1..C5 evaluations."""
    cids = sorted(per_client_summaries.keys())
    mean_dices = [float(per_client_summaries[c]["mean_dice_mean"]) for c in cids]
    wt_dices = [float(per_client_summaries[c]["WT_dice_mean"]) for c in cids]
    tc_dices = [float(per_client_summaries[c]["TC_dice_mean"]) for c in cids]
    et_dices = [float(per_client_summaries[c]["ET_dice_mean"]) for c in cids]

    worst_idx = int(np.argmin(mean_dices))
    return {
        "clients_evaluated": cids,
        "mean_client_dice": round(float(np.mean(mean_dices)), 4),
        "worst_client_id": cids[worst_idx],
        "worst_client_dice": round(float(mean_dices[worst_idx]), 4),
        "std_client_dice": round(float(np.std(mean_dices, ddof=1)) if len(mean_dices) > 1 else 0.0, 4),
        "mean_client_WT_dice": round(float(np.mean(wt_dices)), 4),
        "mean_client_TC_dice": round(float(np.mean(tc_dices)), 4),
        "mean_client_ET_dice": round(float(np.mean(et_dices)), 4),
        "worst_client_WT_dice": round(float(np.min(wt_dices)), 4),
        "worst_client_TC_dice": round(float(np.min(tc_dices)), 4),
        "worst_client_ET_dice": round(float(np.min(et_dices)), 4),
    }
