"""MC Dropout predictive uncertainty estimation and validation error-correlation analysis."""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch
import torch.nn as nn
from monai.inferers import sliding_window_inference
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from centralized.evaluation.metrics import REGIONS, evaluate_patient_mask, labels_to_brats_regions
from federated.ddpf.state import set_fl_seeds

_EPS = 1e-7


def count_dropout_layers(model: nn.Module) -> tuple[int, list[float]]:
    """Return (number_of_dropout_layers, list_of_p_values) inside model."""
    ps: list[float] = []
    for mod in model.modules():
        if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
            ps.append(float(mod.p))
    return len(ps), ps


@contextmanager
def mc_dropout_context(
    model: nn.Module,
    dropout_p: float | None = None,
) -> Iterator[int]:
    """Enable stochastic Dropout layers during inference while preserving norm layers in eval.

    Restores exact module training flags and dropout probabilities upon exit so
    training configuration and BatchNorm/InstanceNorm behavior are untouched.
    """
    was_training = model.training
    saved_states: list[tuple[nn.Module, bool, float | None]] = []
    active_count = 0

    for mod in model.modules():
        saved_p = getattr(mod, "p", None) if isinstance(
            mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)
        ) else None
        saved_states.append((mod, mod.training, saved_p))

    try:
        model.eval()
        for mod in model.modules():
            if isinstance(mod, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout)):
                if dropout_p is not None and float(dropout_p) > 0.0:
                    mod.p = float(dropout_p)
                if float(mod.p) > 0.0:
                    mod.train(True)
                    active_count += 1
        if active_count == 0:
            raise ValueError(
                "Model has no active Dropout layers with p > 0. "
                "Initialize UNet with dropout > 0 or supply dropout_p > 0."
            )
        yield active_count
    finally:
        for mod, prev_train, prev_p in saved_states:
            mod.train(prev_train)
            if prev_p is not None:
                mod.p = prev_p
        model.train(was_training)


def compute_entropy_and_mi_from_prob_list(
    probs_list: list[np.ndarray] | np.ndarray,
    num_classes: int = 4,
) -> dict[str, np.ndarray]:
    """Compute normalized predictive entropy and epistemic MI from [M, C, ...] probabilities."""
    arr = np.asarray(probs_list, dtype=np.float32)
    if arr.ndim < 3:
        raise ValueError(f"Expected [M, C, ...] probabilities, got shape {arr.shape}")
    mean_probs = np.mean(arr, axis=0)  # [C, ...]
    log_c = math.log(float(num_classes))

    # Normalized predictive entropy H[E_p(y|x)] / log(C) in [0, 1]
    mean_clipped = np.clip(mean_probs, _EPS, 1.0)
    pred_entropy = -np.sum(mean_clipped * np.log(mean_clipped), axis=0) / log_c

    # Expected conditional entropy E_m[H(p_m)] / log(C)
    arr_clipped = np.clip(arr, _EPS, 1.0)
    per_pass_ent = -np.sum(arr_clipped * np.log(arr_clipped), axis=1) / log_c  # [M, ...]
    expected_entropy = np.mean(per_pass_ent, axis=0)

    mutual_info = np.maximum(0.0, pred_entropy - expected_entropy)
    return {
        "mean_probs": mean_probs,
        "pred_entropy": np.clip(pred_entropy, 0.0, 1.0),
        "mutual_info": np.clip(mutual_info, 0.0, 1.0),
    }


def _extract_region_uncertainty(
    pred_mask: np.ndarray,
    pred_entropy: np.ndarray,
    mutual_info: np.ndarray,
    mean_probs: np.ndarray,
    dilate_empty_fallback: bool = True,
) -> dict[str, float]:
    """Summarize predictive entropy and MI globally (foreground) and per BraTS region."""
    # Probability of each clinical region for boundary-band weighting:
    # WT prob = P(1)+P(2)+P(3), TC prob = P(1)+P(3), ET prob = P(3)
    p_wt = np.clip(mean_probs[1] + mean_probs[2] + mean_probs[3], 0.0, 1.0)
    p_tc = np.clip(mean_probs[1] + mean_probs[3], 0.0, 1.0)
    p_et = np.clip(mean_probs[3], 0.0, 1.0)
    reg_probs = {"WT": p_wt, "TC": p_tc, "ET": p_et}

    pred_regs = labels_to_brats_regions(pred_mask)
    fg_mask = pred_mask > 0
    fg_voxels = int(np.count_nonzero(fg_mask))

    out: dict[str, float] = {
        "global_mean_entropy": float(np.mean(pred_entropy)),
        "global_mean_mi": float(np.mean(mutual_info)),
        "fg_mean_entropy": float(np.mean(pred_entropy[fg_mask])) if fg_voxels > 0 else float(np.mean(pred_entropy)),
        "fg_mean_mi": float(np.mean(mutual_info[fg_mask])) if fg_voxels > 0 else float(np.mean(mutual_info)),
        "fg_voxels": float(fg_voxels),
    }

    for reg in REGIONS:
        rmask = pred_regs[reg]
        # Uncertain band: either predicted region OR uncertain region probability > 0.05
        band = rmask | (reg_probs[reg] > 0.05)
        cnt = int(np.count_nonzero(band))
        if cnt > 0:
            out[f"{reg}_entropy"] = float(np.mean(pred_entropy[band]))
            out[f"{reg}_mi"] = float(np.mean(mutual_info[band]))
        elif dilate_empty_fallback:
            out[f"{reg}_entropy"] = out["fg_mean_entropy"]
            out[f"{reg}_mi"] = out["fg_mean_mi"]
        else:
            out[f"{reg}_entropy"] = 0.0
            out[f"{reg}_mi"] = 0.0
    return out


@torch.no_grad()
def mc_dropout_predict_volume(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device,
    mc_samples: int = 5,
    roi_size: tuple[int, int, int] = (96, 96, 96),
    sw_batch_size: int = 4,
    overlap: float = 0.25,
    dropout_p: float | None = None,
    use_amp: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Run M memory-efficient MC Dropout sliding-window passes over one 3D volume [1, 4, D, H, W]."""
    if mc_samples < 2:
        raise ValueError(f"mc_samples must be >= 2 for uncertainty estimation, got {mc_samples}")

    model = model.to(device)
    img = image.to(device, non_blocking=True)
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp_enabled = use_amp and (device.type == "cuda")

    mean_probs: torch.Tensor | None = None
    mean_pass_ent: torch.Tensor | None = None
    log_c = math.log(4.0)

    t0 = time.time()
    set_fl_seeds(seed)
    with mc_dropout_context(model, dropout_p=dropout_p):
        for _ in range(mc_samples):
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                logits = sliding_window_inference(
                    inputs=img,
                    roi_size=roi_size,
                    sw_batch_size=sw_batch_size,
                    predictor=model,
                    overlap=overlap,
                    mode="gaussian",
                )
            probs = torch.softmax(logits.float(), dim=1).squeeze(0)  # [4, D, H, W]
            probs_clip = torch.clamp(probs, min=_EPS, max=1.0)
            ent = -torch.sum(probs_clip * torch.log(probs_clip), dim=0) / log_c  # [D, H, W]

            if mean_probs is None:
                mean_probs = probs / float(mc_samples)
                mean_pass_ent = ent / float(mc_samples)
            else:
                mean_probs.add_(probs, alpha=1.0 / float(mc_samples))
                mean_pass_ent.add_(ent, alpha=1.0 / float(mc_samples))

    elapsed = time.time() - t0
    assert mean_probs is not None and mean_pass_ent is not None

    mean_clipped = torch.clamp(mean_probs, min=_EPS, max=1.0)
    pred_entropy_t = torch.clamp(-torch.sum(mean_clipped * torch.log(mean_clipped), dim=0) / log_c, 0.0, 1.0)
    mi_t = torch.clamp(pred_entropy_t - mean_pass_ent, 0.0, 1.0)

    pred_np = torch.argmax(mean_probs, dim=0).cpu().numpy().astype(np.uint8)
    ent_np = pred_entropy_t.cpu().numpy().astype(np.float32)
    mi_np = mi_t.cpu().numpy().astype(np.float32)
    probs_np = mean_probs.cpu().numpy().astype(np.float32)

    region_stats = _extract_region_uncertainty(pred_np, ent_np, mi_np, probs_np)
    region_stats["mc_seconds"] = round(elapsed, 4)

    return {
        "pred_mask": pred_np,
        "mean_probs": probs_np,
        "pred_entropy": ent_np,
        "mutual_info": mi_np,
        "summary": region_stats,
    }


@torch.no_grad()
def estimate_patch_batch_mc_uncertainty(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    mc_samples: int = 5,
    max_batches: int = 12,
    dropout_p: float | None = 0.1,
    use_amp: bool = True,
    seed: int = 42,
    show_progress: bool = False,
    desc: str = "MC Uncertainty",
) -> dict[str, float]:
    """Fast MC Dropout uncertainty summary on deterministic client patch batches."""
    model = model.to(device)
    amp_dtype = torch.bfloat16 if (use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    amp_enabled = use_amp and (device.type == "cuda")
    log_c = math.log(4.0)

    fg_ents: list[float] = []
    fg_mis: list[float] = []
    wt_ents: list[float] = []
    tc_ents: list[float] = []
    et_ents: list[float] = []

    t0 = time.time()
    set_fl_seeds(seed)

    it = tqdm(loader, total=min(len(loader), max_batches), desc=desc, leave=False, dynamic_ncols=True) if show_progress else loader
    with mc_dropout_context(model, dropout_p=dropout_p):
        for b_idx, batch in enumerate(it):
            if b_idx >= max_batches:
                break
            imgs = batch["image"].to(device, non_blocking=True)
            mean_probs: torch.Tensor | None = None
            mean_pass_ent: torch.Tensor | None = None

            for _ in range(mc_samples):
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                    logits = model(imgs)
                probs = torch.softmax(logits.float(), dim=1)
                p_clip = torch.clamp(probs, min=_EPS, max=1.0)
                ent = -torch.sum(p_clip * torch.log(p_clip), dim=1) / log_c
                if mean_probs is None:
                    mean_probs = probs / float(mc_samples)
                    mean_pass_ent = ent / float(mc_samples)
                else:
                    mean_probs.add_(probs, alpha=1.0 / float(mc_samples))
                    mean_pass_ent.add_(ent, alpha=1.0 / float(mc_samples))

            assert mean_probs is not None and mean_pass_ent is not None
            m_clip = torch.clamp(mean_probs, min=_EPS, max=1.0)
            pred_ent = torch.clamp(-torch.sum(m_clip * torch.log(m_clip), dim=1) / log_c, 0.0, 1.0)
            mi = torch.clamp(pred_ent - mean_pass_ent, 0.0, 1.0)
            pred = torch.argmax(mean_probs, dim=1)

            for i in range(imgs.shape[0]):
                st = _extract_region_uncertainty(
                    pred[i].cpu().numpy().astype(np.uint8),
                    pred_ent[i].cpu().numpy().astype(np.float32),
                    mi[i].cpu().numpy().astype(np.float32),
                    mean_probs[i].cpu().numpy().astype(np.float32),
                )
                fg_ents.append(st["fg_mean_entropy"])
                fg_mis.append(st["fg_mean_mi"])
                wt_ents.append(st["WT_entropy"])
                tc_ents.append(st["TC_entropy"])
                et_ents.append(st["ET_entropy"])

    elapsed = time.time() - t0
    if not fg_ents:
        return {
            "fg_mean_entropy": 0.0,
            "fg_mean_mi": 0.0,
            "WT_entropy": 0.0,
            "TC_entropy": 0.0,
            "ET_entropy": 0.0,
            "mc_seconds": round(elapsed, 4),
        }
    return {
        "fg_mean_entropy": float(np.mean(fg_ents)),
        "fg_mean_mi": float(np.mean(fg_mis)),
        "WT_entropy": float(np.mean(wt_ents)),
        "TC_entropy": float(np.mean(tc_ents)),
        "ET_entropy": float(np.mean(et_ents)),
        "mc_seconds": round(elapsed, 4),
    }


def evaluate_uncertainty_vs_errors(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    mc_samples: int = 5,
    roi_size: tuple[int, int, int] = (96, 96, 96),
    sw_batch_size: int = 4,
    overlap: float = 0.25,
    dropout_p: float | None = 0.1,
    max_patients: int | None = None,
    seed: int = 42,
    desc: str = "Val MC Uncertainty Audit",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Quantify correlation between MC Dropout uncertainty and validation segmentation errors.

    Computes per-patient WT/TC/ET errors (1 - Dice), region uncertainties (Entropy & MI),
    and voxel-level error detection AUROC inside predicted+GT tumour bounding support.
    """
    rows: list[dict[str, Any]] = []
    voxel_auroc_ent: list[float] = []
    voxel_auroc_mi: list[float] = []
    ent_on_errors: list[float] = []
    ent_on_correct: list[float] = []

    total = len(val_loader) if max_patients is None else min(len(val_loader), max_patients)
    pbar = tqdm(val_loader, total=total, desc=desc, unit="pt", dynamic_ncols=True)
    t_start = time.time()

    for idx, batch in enumerate(pbar):
        if max_patients is not None and idx >= max_patients:
            break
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
        ent_np = mc_out["pred_entropy"]
        mi_np = mc_out["mutual_info"]
        seg_metrics = evaluate_patient_mask(pred_np, gt_np, compute_hd=False)

        # Voxelwise error vs uncertainty on union tumour support (GT > 0 | Pred > 0)
        support = (gt_np > 0) | (pred_np > 0)
        if np.any(support):
            err_vec = (pred_np[support] != gt_np[support]).astype(np.int32)
            ent_vec = ent_np[support]
            mi_vec = mi_np[support]
            if np.any(err_vec == 1):
                ent_on_errors.append(float(np.mean(ent_vec[err_vec == 1])))
            if np.any(err_vec == 0):
                ent_on_correct.append(float(np.mean(ent_vec[err_vec == 0])))
            if np.any(err_vec == 1) and np.any(err_vec == 0):
                voxel_auroc_ent.append(float(roc_auc_score(err_vec, ent_vec)))
                voxel_auroc_mi.append(float(roc_auc_score(err_vec, mi_vec)))

        row = {
            "patient_id": pid,
            "WT_error": 1.0 - float(seg_metrics["WT_dice"]),
            "TC_error": 1.0 - float(seg_metrics["TC_dice"]),
            "ET_error": 1.0 - float(seg_metrics["ET_dice"]),
            "mean_error": 1.0 - float(seg_metrics["mean_dice"]),
            "WT_dice": float(seg_metrics["WT_dice"]),
            "TC_dice": float(seg_metrics["TC_dice"]),
            "ET_dice": float(seg_metrics["ET_dice"]),
            "mean_dice": float(seg_metrics["mean_dice"]),
            **mc_out["summary"],
        }
        rows.append(row)
        pbar.set_postfix(
            pid=pid,
            err=f"{row['mean_error']:.3f}",
            ent=f"{row['fg_mean_entropy']:.3f}",
            refresh=False,
        )

    total_sec = time.time() - t_start
    summary: dict[str, Any] = {
        "num_patients": len(rows),
        "mc_samples": int(mc_samples),
        "dropout_p": dropout_p,
        "total_seconds": round(total_sec, 2),
        "seconds_per_patient": round(total_sec / max(1, len(rows)), 3),
        "mean_voxel_error_auroc_entropy": round(float(np.mean(voxel_auroc_ent)), 4) if voxel_auroc_ent else float("nan"),
        "mean_voxel_error_auroc_mi": round(float(np.mean(voxel_auroc_mi)), 4) if voxel_auroc_mi else float("nan"),
        "mean_entropy_incorrect_voxels": round(float(np.mean(ent_on_errors)), 4) if ent_on_errors else float("nan"),
        "mean_entropy_correct_voxels": round(float(np.mean(ent_on_correct)), 4) if ent_on_correct else float("nan"),
    }

    for reg in REGIONS:
        errs = np.array([r[f"{reg}_error"] for r in rows], dtype=np.float64)
        ents = np.array([r[f"{reg}_entropy"] for r in rows], dtype=np.float64)
        mis = np.array([r[f"{reg}_mi"] for r in rows], dtype=np.float64)
        summary[f"{reg}_mean_entropy"] = round(float(np.mean(ents)), 4) if len(ents) else float("nan")
        summary[f"{reg}_mean_mi"] = round(float(np.mean(mis)), 4) if len(mis) else float("nan")
        if len(errs) >= 3 and np.std(ents) > 1e-12 and np.std(errs) > 1e-12:
            sp_e = spearmanr(ents, errs)
            pe_e = pearsonr(ents, errs)
            summary[f"{reg}_spearman_entropy_vs_error"] = round(float(sp_e.statistic), 4)
            summary[f"{reg}_pearson_entropy_vs_error"] = round(float(pe_e.statistic), 4)
        else:
            summary[f"{reg}_spearman_entropy_vs_error"] = float("nan")
            summary[f"{reg}_pearson_entropy_vs_error"] = float("nan")
        if len(errs) >= 3 and np.std(mis) > 1e-12 and np.std(errs) > 1e-12:
            sp_m = spearmanr(mis, errs)
            summary[f"{reg}_spearman_mi_vs_error"] = round(float(sp_m.statistic), 4)
        else:
            summary[f"{reg}_spearman_mi_vs_error"] = float("nan")

    # Overall fg entropy vs mean error
    if len(rows) >= 3:
        m_errs = np.array([r["mean_error"] for r in rows], dtype=np.float64)
        m_ents = np.array([r["fg_mean_entropy"] for r in rows], dtype=np.float64)
        if np.std(m_ents) > 1e-12 and np.std(m_errs) > 1e-12:
            summary["overall_spearman_entropy_vs_error"] = round(float(spearmanr(m_ents, m_errs).statistic), 4)
            summary["overall_pearson_entropy_vs_error"] = round(float(pearsonr(m_ents, m_errs).statistic), 4)

    return rows, summary
