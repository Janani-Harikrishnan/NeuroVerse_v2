"""Stage 5 Reliability & Calibration Metrics: ECE, Brier Score, Error AUROC, Uncertainty Correlation."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.evaluation.metrics import REGIONS, evaluate_patient_mask
from federated.ddpf.uncertainty import mc_dropout_predict_volume


def compute_ece_and_brier(
    probs: np.ndarray,
    gt_labels: np.ndarray,
    support_mask: np.ndarray,
    n_bins: int = 15,
) -> tuple[float, float]:
    """Compute Expected Calibration Error (ECE) and Multi-Class Brier Score on tumour support.

    probs: [C, D, H, W] float32 probabilities summing to 1 along axis 0.
    gt_labels: [D, H, W] integer labels in {0, 1, 2, 3}.
    support_mask: [D, H, W] boolean mask (typically (gt > 0) | (pred > 0) to avoid background dominance).
    """
    if not np.any(support_mask):
        return 0.0, 0.0

    p_sup = probs[:, support_mask].T  # [N, C]
    y_sup = gt_labels[support_mask].astype(np.int64)  # [N]
    n_vox, num_c = p_sup.shape

    # Multi-class Brier score: mean_i sum_c (p_{i,c} - 1[y_i == c])^2
    onehot = np.zeros((n_vox, num_c), dtype=np.float32)
    onehot[np.arange(n_vox), y_sup] = 1.0
    brier = float(np.mean(np.sum((p_sup - onehot) ** 2, axis=1)))

    # Top-label confidence ECE across n_bins
    conf = np.max(p_sup, axis=1)
    pred = np.argmax(p_sup, axis=1)
    acc = (pred == y_sup).astype(np.float32)

    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        if b == 0:
            in_bin = (conf >= lo) & (conf <= hi)
        else:
            in_bin = (conf > lo) & (conf <= hi)
        cnt = int(np.count_nonzero(in_bin))
        if cnt > 0:
            bin_acc = float(np.mean(acc[in_bin]))
            bin_conf = float(np.mean(conf[in_bin]))
            ece += (cnt / float(n_vox)) * abs(bin_acc - bin_conf)
    return float(ece), brier


def evaluate_model_calibration_and_reliability(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mc_samples: int = 5,
    roi_size: tuple[int, int, int] = (96, 96, 96),
    sw_batch_size: int = 4,
    overlap: float = 0.25,
    dropout_p: float | None = 0.1,
    n_bins: int = 15,
    seed: int = 42,
    desc: str = "Calibration Eval",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Compute ECE, Brier, Voxel Error-AUROC, and WT/TC/ET Uncertainty-Error correlations."""
    rows: list[dict[str, Any]] = []
    ece_list: list[float] = []
    brier_list: list[float] = []
    auroc_ent_list: list[float] = []
    auroc_mi_list: list[float] = []

    t0 = time.time()
    pbar = tqdm(loader, total=len(loader), desc=desc, unit="pt", dynamic_ncols=True)
    for idx, batch in enumerate(pbar):
        pid = str(batch["patient_id"][0])
        gt_np = batch["seg"].squeeze(0).numpy().astype(np.uint8)
        mc_out = mc_dropout_predict_volume(
            model=model,
            image=batch["image"],
            device=device,
            mc_samples=mc_samples,
            roi_size=roi_size,
            sw_batch_size=sw_batch_size,
            overlap=overlap,
            dropout_p=dropout_p,
            seed=seed + idx,
        )
        pred_np = mc_out["pred_mask"]
        mean_probs = mc_out["mean_probs"]
        ent_np = mc_out["pred_entropy"]
        mi_np = mc_out["mutual_info"]
        seg_m = evaluate_patient_mask(pred_np, gt_np, compute_hd=False)

        support = (gt_np > 0) | (pred_np > 0)
        ece, brier = compute_ece_and_brier(mean_probs, gt_np, support, n_bins=n_bins)
        ece_list.append(ece)
        brier_list.append(brier)

        auroc_e = float("nan")
        auroc_m = float("nan")
        if np.any(support):
            err_vec = (pred_np[support] != gt_np[support]).astype(np.int32)
            if np.any(err_vec == 1) and np.any(err_vec == 0):
                auroc_e = float(roc_auc_score(err_vec, ent_np[support]))
                auroc_m = float(roc_auc_score(err_vec, mi_np[support]))
                auroc_ent_list.append(auroc_e)
                auroc_mi_list.append(auroc_m)

        rows.append(
            {
                "patient_id": pid,
                "ece": round(ece, 6),
                "brier_score": round(brier, 6),
                "voxel_auroc_entropy": round(auroc_e, 6) if math.isfinite(auroc_e) else float("nan"),
                "voxel_auroc_mi": round(auroc_m, 6) if math.isfinite(auroc_m) else float("nan"),
                "WT_error": round(1.0 - float(seg_m["WT_dice"]), 6),
                "TC_error": round(1.0 - float(seg_m["TC_dice"]), 6),
                "ET_error": round(1.0 - float(seg_m["ET_dice"]), 6),
                "mean_error": round(1.0 - float(seg_m["mean_dice"]), 6),
                "WT_entropy": round(float(mc_out["summary"]["WT_entropy"]), 6),
                "TC_entropy": round(float(mc_out["summary"]["TC_entropy"]), 6),
                "ET_entropy": round(float(mc_out["summary"]["ET_entropy"]), 6),
                "fg_mean_entropy": round(float(mc_out["summary"]["fg_mean_entropy"]), 6),
            }
        )

    elapsed = time.time() - t0
    summary: dict[str, Any] = {
        "num_patients": len(rows),
        "mc_samples": int(mc_samples),
        "ece_mean": round(float(np.mean(ece_list)), 4) if ece_list else float("nan"),
        "ece_std": round(float(np.std(ece_list, ddof=1)), 4) if len(ece_list) > 1 else float("nan"),
        "brier_mean": round(float(np.mean(brier_list)), 4) if brier_list else float("nan"),
        "brier_std": round(float(np.std(brier_list, ddof=1)), 4) if len(brier_list) > 1 else float("nan"),
        "voxel_error_auroc_entropy": round(float(np.mean(auroc_ent_list)), 4) if auroc_ent_list else float("nan"),
        "voxel_error_auroc_mi": round(float(np.mean(auroc_mi_list)), 4) if auroc_mi_list else float("nan"),
        "eval_seconds": round(elapsed, 2),
    }

    for reg in REGIONS:
        errs = np.array([r[f"{reg}_error"] for r in rows], dtype=np.float64)
        ents = np.array([r[f"{reg}_entropy"] for r in rows], dtype=np.float64)
        if len(errs) >= 3 and np.std(errs) > 1e-12 and np.std(ents) > 1e-12:
            summary[f"{reg}_spearman_entropy_vs_error"] = round(float(spearmanr(ents, errs).statistic), 4)
            summary[f"{reg}_pearson_entropy_vs_error"] = round(float(pearsonr(ents, errs).statistic), 4)
        else:
            summary[f"{reg}_spearman_entropy_vs_error"] = float("nan")
            summary[f"{reg}_pearson_entropy_vs_error"] = float("nan")

    m_errs = np.array([r["mean_error"] for r in rows], dtype=np.float64)
    m_ents = np.array([r["fg_mean_entropy"] for r in rows], dtype=np.float64)
    if len(rows) >= 3 and np.std(m_errs) > 1e-12 and np.std(m_ents) > 1e-12:
        summary["overall_spearman_entropy_vs_error"] = round(float(spearmanr(m_ents, m_errs).statistic), 4)
        summary["overall_pearson_entropy_vs_error"] = round(float(pearsonr(m_ents, m_errs).statistic), 4)

    return rows, summary
