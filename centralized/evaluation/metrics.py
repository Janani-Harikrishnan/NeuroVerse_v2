"""BraTS 2021 clinical subregion metrics (WT, TC, ET).

Remapped label convention:
  0: Background
  1: NCR/NET
  2: Edema
  3: Enhancing Tumour (originally BraTS label 4)

Tumour region definitions:
  WT (Whole Tumour):     labels {1, 2, 3}
  TC (Tumour Core):      labels {1, 3}
  ET (Enhancing Tumour): label  {3}

Empty-region convention:
  - Both GT and Pred empty: Dice=1.0, IoU=1.0, Precision=1.0, Recall=1.0, HD95=0.0
  - Exactly one empty:      Dice=0.0, IoU=0.0, Precision=0.0, Recall=0.0, HD95=NaN
    (NaN HD95 values are excluded from finite mean HD95 and counted separately).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.metrics import compute_hausdorff_distance

REGIONS = ("WT", "TC", "ET")


def labels_to_brats_regions(mask: np.ndarray) -> dict[str, np.ndarray]:
    """Convert integer mask [D, H, W] in {0,1,2,3} to boolean WT, TC, ET masks."""
    return {
        "WT": (mask == 1) | (mask == 2) | (mask == 3),
        "TC": (mask == 1) | (mask == 3),
        "ET": mask == 3,
    }


def compute_binary_region_metrics(
    pred: np.ndarray, gt: np.ndarray, compute_hd: bool = True
) -> dict[str, float]:
    """Compute Dice, IoU, Precision, Recall, and optional HD95 (mm) for 1 binary region."""
    pred_b = pred.astype(bool, copy=False)
    gt_b = gt.astype(bool, copy=False)
    pred_sum = int(np.count_nonzero(pred_b))
    gt_sum = int(np.count_nonzero(gt_b))

    if pred_sum == 0 and gt_sum == 0:
        return {
            "dice": 1.0,
            "iou": 1.0,
            "precision": 1.0,
            "recall": 1.0,
            "hd95": 0.0 if compute_hd else float("nan"),
            "empty_mismatch": 0.0,
        }

    if pred_sum == 0 or gt_sum == 0:
        return {
            "dice": 0.0,
            "iou": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "hd95": float("nan"),
            "empty_mismatch": 1.0,
        }

    tp = int(np.count_nonzero(pred_b & gt_b))
    fp = pred_sum - tp
    fn = gt_sum - tp

    dice = (2.0 * tp) / float(2 * tp + fp + fn)
    iou = tp / float(tp + fp + fn)
    precision = tp / float(tp + fp)
    recall = tp / float(tp + fn)

    hd95 = float("nan")
    if compute_hd:
        p_t = torch.from_numpy(pred_b[None, None, ...].astype(np.uint8))
        g_t = torch.from_numpy(gt_b[None, None, ...].astype(np.uint8))
        hd_tensor = compute_hausdorff_distance(
            y_pred=p_t,
            y=g_t,
            include_background=True,
            percentile=95.0,
            spacing=(1.0, 1.0, 1.0),
        )
        hd95 = float(hd_tensor.item())

    return {
        "dice": float(dice),
        "iou": float(iou),
        "precision": float(precision),
        "recall": float(recall),
        "hd95": hd95,
        "empty_mismatch": 0.0,
    }


def evaluate_patient_mask(
    pred_labels: np.ndarray, gt_labels: np.ndarray, compute_hd: bool = True
) -> dict[str, Any]:
    """Compute per-region (WT, TC, ET) and mean metrics for one patient volume."""
    pred_regs = labels_to_brats_regions(pred_labels)
    gt_regs = labels_to_brats_regions(gt_labels)

    out: dict[str, Any] = {}
    dice_vals: list[float] = []
    iou_vals: list[float] = []
    prec_vals: list[float] = []
    rec_vals: list[float] = []
    hd_vals: list[float] = []

    for reg in REGIONS:
        m = compute_binary_region_metrics(pred_regs[reg], gt_regs[reg], compute_hd=compute_hd)
        for k, v in m.items():
            out[f"{reg}_{k}"] = v
        dice_vals.append(m["dice"])
        iou_vals.append(m["iou"])
        prec_vals.append(m["precision"])
        rec_vals.append(m["recall"])
        if np.isfinite(m["hd95"]):
            hd_vals.append(m["hd95"])

    out["mean_dice"] = float(np.mean(dice_vals))
    out["mean_iou"] = float(np.mean(iou_vals))
    out["mean_precision"] = float(np.mean(prec_vals))
    out["mean_recall"] = float(np.mean(rec_vals))
    out["mean_hd95"] = float(np.mean(hd_vals)) if hd_vals else float("nan")
    return out
