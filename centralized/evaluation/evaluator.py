"""Sliding-window GPU evaluation and per-patient metrics aggregation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.evaluation.metrics import REGIONS, evaluate_patient_mask


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    roi_size: tuple[int, int, int] = (128, 128, 128),
    sw_batch_size: int = 2,
    overlap: float = 0.25,
    use_amp: bool = True,
    compute_hd: bool = True,
    desc: str = "Evaluating",
    save_pred_dir: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run sliding-window inference on GPU and compute per-patient BraTS metrics."""
    model.eval()
    if save_pred_dir is not None:
        save_pred_dir.mkdir(parents=True, exist_ok=True)

    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    rows: list[dict[str, Any]] = []
    pbar = tqdm(loader, desc=desc, unit="pt", dynamic_ncols=True)
    for batch in pbar:
        img = batch["image"].to(device, non_blocking=True)
        gt_np = batch["seg"].squeeze(0).cpu().numpy().astype(np.uint8)
        pid = str(batch["patient_id"][0])

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = sliding_window_inference(
                inputs=img,
                roi_size=roi_size,
                sw_batch_size=sw_batch_size,
                predictor=model,
                overlap=overlap,
                mode="gaussian",
            )
            pred_np = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy().astype(np.uint8)

        if save_pred_dir is not None:
            np.savez_compressed(save_pred_dir / f"{pid}_pred.npz", pred=pred_np)

        metrics = evaluate_patient_mask(pred_np, gt_np, compute_hd=compute_hd)
        metrics["patient_id"] = pid
        rows.append(metrics)
        pbar.set_postfix(
            pid=pid,
            wt=f"{metrics['WT_dice']:.3f}",
            tc=f"{metrics['TC_dice']:.3f}",
            et=f"{metrics['ET_dice']:.3f}",
            refresh=False,
        )

    df = pd.DataFrame(rows).sort_values("patient_id").reset_index(drop=True)
    summary: dict[str, Any] = {"num_patients": int(len(df))}
    for reg in REGIONS:
        for mname in ("dice", "iou", "precision", "recall", "hd95"):
            col = f"{reg}_{mname}"
            vals = df[col].dropna()
            summary[f"{col}_mean"] = round(float(vals.mean()), 4) if len(vals) > 0 else float("nan")
            summary[f"{col}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else float("nan")
        summary[f"{reg}_hd95_valid_cases"] = int(df[f"{reg}_hd95"].notna().sum())
        summary[f"{reg}_empty_mismatch_cases"] = int(df[f"{reg}_empty_mismatch"].sum())

    for overall_col in ("mean_dice", "mean_iou", "mean_precision", "mean_recall", "mean_hd95"):
        vals = df[overall_col].dropna()
        summary[f"{overall_col}_mean"] = round(float(vals.mean()), 4) if len(vals) > 0 else float("nan")
        summary[f"{overall_col}_std"] = round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else float("nan")

    return df, summary
