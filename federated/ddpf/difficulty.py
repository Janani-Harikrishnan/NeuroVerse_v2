"""Component A: Intrinsic Client Difficulty estimation for DDPF-Neuro.

Estimates how challenging a client's *local training distribution* is strictly from
in-round local training signals (MC Dropout uncertainty, normalized local loss, and
hard-subregion NCR/NET+ET scarcity/complexity) without server access to raw MRI
volumes, ground-truth masks, or Phase 1C partition-construction metadata.

Crucial principle: High difficulty D_k indicates valuable hard-case gradient signal,
never low client quality.
"""

from __future__ import annotations

from typing import Any

import numpy as np

_EPS = 1e-8


def compute_local_difficulty_raw_signals(
    avg_task_loss: float,
    mc_uncertainty_stats: dict[str, float] | None,
    hard_region_ratio: float,
) -> dict[str, float]:
    """Compute scalar client-side raw difficulty diagnostics during round t.

    Args:
        avg_task_loss: Mean local training Dice+CE loss on client k's batches.
        mc_uncertainty_stats: Output from estimate_patch_batch_mc_uncertainty (if enabled).
        hard_region_ratio: Empirical fraction of predicted/training foreground voxels in
            hard subregions (NCR/NET + ET vs total tumour) or 1 - confidence proxy.
    """
    if mc_uncertainty_stats is not None:
        # Weight clinical subregions explicitly (ET & TC carry higher clinical difficulty)
        u_raw = (
            0.25 * float(mc_uncertainty_stats.get("WT_entropy", 0.0))
            + 0.35 * float(mc_uncertainty_stats.get("TC_entropy", 0.0))
            + 0.40 * float(mc_uncertainty_stats.get("ET_entropy", 0.0))
        )
        mi_raw = float(mc_uncertainty_stats.get("fg_mean_mi", 0.0))
    else:
        u_raw = 0.0
        mi_raw = 0.0

    loss_val = float(avg_task_loss) if np.isfinite(avg_task_loss) and avg_task_loss >= 0.0 else 0.0
    hr_val = float(np.clip(hard_region_ratio, 0.0, 1.0)) if np.isfinite(hard_region_ratio) else 0.5
    return {
        "raw_mc_uncertainty": float(np.clip(u_raw, 0.0, 1.0)),
        "raw_mc_mi": float(np.clip(mi_raw, 0.0, 1.0)),
        "raw_task_loss": loss_val,
        "raw_hard_region_complexity": hr_val,
    }


def _minmax_norm(vals: np.ndarray) -> np.ndarray:
    """Robustly min-max normalize vector into [0, 1] with neutral 0.5 fallback."""
    if len(vals) == 0:
        return vals
    finite_mask = np.isfinite(vals)
    if not np.all(finite_mask):
        med = float(np.median(vals[finite_mask])) if np.any(finite_mask) else 0.5
        vals = np.where(finite_mask, vals, med)
    vmin = float(np.min(vals))
    vmax = float(np.max(vals))
    span = vmax - vmin
    if span < _EPS:
        return np.full_like(vals, 0.5, dtype=np.float64)
    return np.clip((vals - vmin) / span, 0.0, 1.0)


def normalize_cohort_difficulty(
    client_signals: dict[str, dict[str, float]],
    difficulty_cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, float]]:
    """Aggregate and normalize intrinsic difficulty D_k in [0, 1] across valid clients.

    D_k = clip(minmax(w_u * u_hat + w_l * l_hat + w_r * r_hat), 0, 1)
    Missing or disabled sub-signals are gracefully renormalized across active terms.
    """
    cfg = difficulty_cfg or {}
    enabled = bool(cfg.get("enabled", True))
    cids = sorted(client_signals.keys())
    if not cids:
        return {}
    if not enabled:
        return {
            cid: {"difficulty_score": 0.5, "u_norm": 0.5, "loss_norm": 0.5, "region_norm": 0.5}
            for cid in cids
        }

    w_u = float(cfg.get("weight_uncertainty", 0.50))
    w_l = float(cfg.get("weight_loss", 0.30))
    w_r = float(cfg.get("weight_region_complexity", 0.20))

    raw_u = np.array([float(client_signals[c].get("raw_mc_uncertainty", 0.0)) for c in cids], dtype=np.float64)
    raw_l = np.array([float(client_signals[c].get("raw_task_loss", 0.0)) for c in cids], dtype=np.float64)
    raw_r = np.array([float(client_signals[c].get("raw_hard_region_complexity", 0.5)) for c in cids], dtype=np.float64)

    # Zero out MC uncertainty weight automatically if MC estimator was disabled (all zeros)
    if np.all(raw_u <= _EPS):
        w_u = 0.0
    w_sum = w_u + w_l + w_r
    if w_sum <= _EPS:
        return {
            cid: {"difficulty_score": 0.5, "u_norm": 0.5, "loss_norm": 0.5, "region_norm": 0.5}
            for cid in cids
        }

    u_norm = _minmax_norm(raw_u)
    l_norm = _minmax_norm(raw_l)
    r_norm = _minmax_norm(raw_r)

    composite = (w_u * u_norm + w_l * l_norm + w_r * r_norm) / w_sum
    d_scores = _minmax_norm(composite)

    out: dict[str, dict[str, float]] = {}
    for i, cid in enumerate(cids):
        out[cid] = {
            "difficulty_score": round(float(d_scores[i]), 6),
            "u_norm": round(float(u_norm[i]), 6),
            "loss_norm": round(float(l_norm[i]), 6),
            "region_norm": round(float(r_norm[i]), 6),
        }
    return out
