"""Component B: Client Update Reliability estimation for DDPF-Neuro.

Evaluates update trustworthiness strictly from server-side observed update geometry:
  1. Finite & non-trivial numerical validity gate (NaN/Inf/zero-norm/invalid sample rejection).
  2. Directional alignment cos(Delta_k^t, median_consensus^t) against coordinate-wise robust median.
  3. Soft norm-ratio stability against median update L2 magnitude (tolerant up to tau_norm).
  4. Temporal consistency cos(Delta_k^t, Delta_k^{t-1}) across consecutive rounds.

Crucial guarantee: Reliability never penalizes genuine clinical data difficulty as long as
gradients remain finite and constructively aligned with the consensus descent direction.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from federated.ddpf.state import flatten_delta_vector, has_nonfinite_tensors

_EPS = 1e-12


def _cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    na = float(torch.linalg.vector_norm(a).item())
    nb = float(torch.linalg.vector_norm(b).item())
    if na <= _EPS or nb <= _EPS:
        return 0.0
    cos = float(torch.dot(a, b).item()) / (na * nb)
    return float(np.clip(cos, -1.0, 1.0))


def compute_client_reliability(
    client_deltas: dict[str, dict[str, torch.Tensor]],
    client_num_examples: dict[str, int],
    prev_delta_vecs: dict[str, torch.Tensor] | None = None,
    reliability_cfg: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, float | bool]], dict[str, torch.Tensor]]:
    """Compute server-side reliability R_k in [0, 1] and validity flags for each client.

    Returns:
        (per_client_reliability_info, current_flat_delta_vecs_for_temporal_memory)
    """
    cfg = reliability_cfg or {}
    enabled = bool(cfg.get("enabled", True))
    eta_align = float(cfg.get("weight_align", 0.50))
    eta_norm = float(cfg.get("weight_norm", 0.30))
    eta_temp = float(cfg.get("weight_temporal", 0.20))
    tau_norm = float(cfg.get("norm_ratio_tolerance", 1.8))
    sigma_norm = float(cfg.get("norm_ratio_sigma", 1.2))
    min_cosine = float(cfg.get("min_cosine_threshold", -0.15))

    cids = sorted(client_deltas.keys())
    flat_vecs: dict[str, torch.Tensor] = {}
    valid_flags: dict[str, bool] = {}
    norms: dict[str, float] = {}

    for cid in cids:
        sd = client_deltas[cid]
        n_ex = int(client_num_examples.get(cid, 0))
        if n_ex <= 0 or has_nonfinite_tensors(sd):
            valid_flags[cid] = False
            flat_vecs[cid] = torch.zeros(0, dtype=torch.float32)
            norms[cid] = 0.0
            continue
        vec = flatten_delta_vector(sd)
        nrm = float(torch.linalg.vector_norm(vec).item()) if vec.numel() > 0 else 0.0
        if not math.isfinite(nrm) or nrm <= _EPS:
            valid_flags[cid] = False
            flat_vecs[cid] = vec
            norms[cid] = 0.0
        else:
            valid_flags[cid] = True
            flat_vecs[cid] = vec
            norms[cid] = nrm

    valid_cids = [c for c in cids if valid_flags[c]]
    if not valid_cids:
        return (
            {
                cid: {
                    "is_valid": False,
                    "reliability_score": 0.0,
                    "align_score": 0.0,
                    "norm_score": 0.0,
                    "temporal_score": 0.0,
                    "cos_to_median": 0.0,
                    "norm_l2": norms[cid],
                    "norm_ratio": 0.0,
                }
                for cid in cids
            },
            {},
        )

    if not enabled:
        out_disabled: dict[str, dict[str, float | bool]] = {}
        kept_vecs: dict[str, torch.Tensor] = {}
        for cid in cids:
            ok = valid_flags[cid]
            if ok:
                kept_vecs[cid] = flat_vecs[cid]
            out_disabled[cid] = {
                "is_valid": ok,
                "reliability_score": 1.0 if ok else 0.0,
                "align_score": 1.0 if ok else 0.0,
                "norm_score": 1.0 if ok else 0.0,
                "temporal_score": 1.0 if ok else 0.0,
                "cos_to_median": 1.0 if ok else 0.0,
                "norm_l2": round(norms[cid], 6),
                "norm_ratio": 1.0 if ok else 0.0,
            }
        return out_disabled, kept_vecs

    # Coordinate-wise robust median reference update over valid clients
    stacked = torch.stack([flat_vecs[c] for c in valid_cids], dim=0)  # [K_valid, D]
    median_vec = torch.median(stacked, dim=0).values
    median_norm = float(np.median([norms[c] for c in valid_cids]))
    eta_sum = max(_EPS, eta_align + eta_norm + eta_temp)

    out: dict[str, dict[str, float | bool]] = {}
    kept_vecs = {}
    for cid in cids:
        if not valid_flags[cid]:
            out[cid] = {
                "is_valid": False,
                "reliability_score": 0.0,
                "align_score": 0.0,
                "norm_score": 0.0,
                "temporal_score": 0.0,
                "cos_to_median": 0.0,
                "norm_l2": 0.0,
                "norm_ratio": 0.0,
            }
            continue

        vec = flat_vecs[cid]
        kept_vecs[cid] = vec

        cos_med = _cosine_sim(vec, median_vec)
        s_align = float(np.clip(0.5 * (cos_med + 1.0), 0.0, 1.0))

        ratio = norms[cid] / max(_EPS, median_norm)
        excess = max(0.0, ratio - tau_norm)
        s_norm = float(math.exp(-0.5 * (excess / max(_EPS, sigma_norm)) ** 2))

        if prev_delta_vecs is not None and cid in prev_delta_vecs and prev_delta_vecs[cid].numel() == vec.numel():
            cos_prev = _cosine_sim(vec, prev_delta_vecs[cid])
            s_temp = float(np.clip(0.5 * (cos_prev + 1.0), 0.0, 1.0))
        else:
            s_temp = 1.0

        is_anomalous = (len(valid_cids) >= 3) and (cos_med < min_cosine)
        if is_anomalous:
            r_score = 0.0
        else:
            r_score = float(
                np.clip(
                    (eta_align * s_align + eta_norm * s_norm + eta_temp * s_temp) / eta_sum,
                    0.0,
                    1.0,
                )
            )

        out[cid] = {
            "is_valid": not is_anomalous,
            "reliability_score": round(r_score, 6),
            "align_score": round(s_align, 6),
            "norm_score": round(s_norm, 6),
            "temporal_score": round(s_temp, 6),
            "cos_to_median": round(cos_med, 6),
            "norm_l2": round(norms[cid], 6),
            "norm_ratio": round(ratio, 6),
        }

    return out, kept_vecs
